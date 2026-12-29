"""Occlusion-aware comparison of sparse depth layers at native scan resolution."""
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from scene_io import Mesh, affine, scan, transform
import time
from scipy.ndimage import gaussian_filter, map_coordinates

def gradient_evidence(path):
    # Decode at 1/4 resolution. Centre of sample i in the reduced image is
    # 4*i+1.5 in raw coordinates. Compare colour across each axial-depth edge.
    with Image.open(path) as im:
        im.draft('RGB',(480,360))
        data=np.asarray(im.convert('RGB'),np.float32)
    y,x=np.indices((192,256))
    xy=np.array([(7.5*y+.5)*len(data)/1440-.5,(7.5*x+.5)*data.shape[1]/1920-.5])
    image=np.stack([map_coordinates(channel,xy,order=1,mode='nearest')
                    for channel in data.transpose(2,0,1)],2)
    evidence=[]
    for axis in [1,0]:
        diff=np.linalg.norm(np.diff(image,axis=axis,append=np.take(image,[-1],axis)),axis=2)
        strength=diff**2/(diff**2+26**2)
        evidence.append(.75*gaussian_filter(strength,.85)+.25*gaussian_filter(strength,2.5))
    return np.stack(evidence,-1)

start=time.monotonic()
def stamp(*args):
    print(round(time.monotonic()-start,2),*args,flush=True)

def compile_renderer():
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / 'raster.so')
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-shared','-fPIC',
                        str(Path(__file__).with_name('raster.cpp')),str(Path(__file__).with_name('collision.cpp')), '-o', path], check=True)
        lib=ct.CDLL(path)
        lib.layers.argtypes=[ct.c_int,ct.c_void_p]*3+[ct.c_void_p]
        lib.layers.restype=None
        lib.score.argtypes=[ct.c_int,ct.c_void_p]*3+[ct.c_void_p]*7
        lib.score.restype=None
        lib.collisions.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]*2
        lib.collisions.restype=ct.c_int
    return lib

class Scan:
    def __init__(self, scene,folder=Path('.')):
        self.scene=scene
        self.lib=compile_renderer()
        self.ids,self.P,self.z,self.conf=scan(folder)
        self.imshape=self.z.shape
        if self.imshape[1:]!=(192,256) or self.conf.shape!=self.imshape:
            raise ValueError('Expected registered 256 by 192 landscape depth and confidence')
        if not np.isfinite(self.P).all():raise ValueError('Invalid camera projection')
        self.weight=np.array([.15,.58,1],np.float32)[self.conf]*(self.z>0)
        # Interleaved complete views, selected before any geometry is scored.
        ix=np.arange(len(self.ids))
        self.split=np.where(ix%7==6,2,np.where((ix%7==1)|(ix%7==4),1,0))
        self.edges=np.ascontiguousarray([gradient_evidence(folder/f'frame_{i:05d}.jpg')
                                         for i in self.ids],np.float32)
        self.plane=plane_factors(self)
        self.layers={}
        for name,m in scene.meshes.items():
            self.layers[name]=self.layer(m,np.eye(4))
        stamp('layers',sum(len(i) for i,d in self.layers.values()))
    def layer(self,m,T):
        p=np.ascontiguousarray(self.P @ T)
        z=np.full(self.imshape,np.inf,np.float32)
        self.lib.layers(len(m.v),m.v.ctypes.data,len(m.f),m.f.ctypes.data,len(p),p.ctypes.data,z.ctypes.data)
        idx=np.flatnonzero(np.isfinite(z)).astype(np.int32)
        return idx,z.ravel()[idx]
    def compose(self,exclude=(),labels=False):
        depth=np.full(self.z.size,np.inf,np.float32)
        obj=np.full(self.z.size,-1,np.int32) if labels else None
        for k,(name,(i,d)) in enumerate(self.layers.items()):
            if name in exclude: continue
            if labels: obj[i[d<depth[i]]]=k
            depth[i]=np.minimum(depth[i],d)
        if labels:return depth.reshape(self.imshape),obj.reshape(self.imshape)
        return depth.reshape(self.imshape)

def packed(scene,names,motions):
    verts,faces=[],[]
    n=0
    for name in names:
        mesh=scene.meshes[name]
        verts.append(transform(motions[name],mesh.v))
        faces.append(mesh.f+n)
        n+=len(mesh.v)
    return Mesh(np.vstack(verts),np.vstack(faces))

class Trial:
    def __init__(self,scan,names,motions,pivot,axes,limits,steps):
        self.a=scan
        self.names=names
        self.m=packed(scan.scene,names,motions)
        self.bounds=np.array([self.m.v.min(0),self.m.v.max(0)])
        self.bg=scan.compose(names)
        self.pivot=pivot
        self.axes=np.array(axes)
        self.rgb_weight=0.
        self.support_dz=0.
        self.custom=None
        self.prior=None
        self.limits=np.array(limits)
        self.steps=np.array(steps)
        self.zero=np.zeros(len(steps))
        self.train=np.flatnonzero(scan.split==0).astype(np.int32)
        self.val=np.flatnonzero(scan.split==1).astype(np.int32)
        self.base=self.measure(self.zero,self.train)
        self.scale=np.maximum(1.,np.sqrt(self.base[:,2]/3500))
        self.area=(self.base[:,2]/self.scale).sum()
        self.cache={}
        self.cache[tuple(self.zero)]=0.

    def delta(self,x):
        d=np.array(x) @ self.axes
        if np.any(x):d[2]+=self.support_dz
        return d
    def matrix(self,x):
        if self.custom:return self.custom(x)
        d=self.delta(x)
        r=Rotation.from_rotvec([0,0,d[3]]).as_matrix()
        return affine(r,self.pivot-r@self.pivot+d[:3])

    def measure(self,x,frames):
        m=self.m
        p=np.ascontiguousarray(self.a.P[frames] @ self.matrix(x))
        out=np.zeros((len(frames),7))
        self.a.lib.score(len(m.v),m.v.ctypes.data,len(m.f),m.f.ctypes.data,len(frames),
                         p.ctypes.data,self.bounds.ctypes.data,frames.ctypes.data,self.bg.ctypes.data,
                         self.a.z.ctypes.data,self.a.weight.ctypes.data,self.a.edges.ctypes.data,out.ctypes.data)
        return out
    def objective(self,x):
        if np.any(abs(x)>self.limits+1e-8):return -np.inf
        key=tuple(np.round(x,7))
        if key not in self.cache:
            q=self.measure(x,self.train)
            gain=(q-self.base)/self.scale[:,None]
            # Prevent exploiting AR depth completion on thin / dark objects:
            # penalize losing well explained surfaces and large arbitrary motion.
            d=self.delta(x)
            cost=.006*(d[:3]@d[:3]/.05**2+(d[3]/.16)**2)
            if self.prior:cost+=self.prior(x)
            if self.rgb_weight:
                def contour(r):
                    return r[:,5].sum()/max(r[:,6].sum(),1)
                cost-=self.rgb_weight*(contour(q)-contour(self.base))
            self.cache[key]=(gain[:,0]+.08*gain[:,3]+.5*gain[:,4]).sum()/max(self.area,1)-cost
        return self.cache[key]
    def optimize(self,allowed=lambda T:True,dimensions=None):
        x=self.zero
        grid=(np.eye(len(x))*self.steps)[:dimensions]
        for level in range(4):
            for _ in range(4):
                directions=list(grid)
                if len(grid)>=2 and self.custom is None:
                    # Diagonal directions matter near a wall or a contact
                    # that blocks both coordinate directions separately.
                    directions.extend([grid[0]+grid[1],grid[0]-grid[1]])
                choices=[x]+[x+sign*step for step in directions for sign in [-1,1]]
                # Render first, then run the more costly contact tests only on
                # proposals that could beat the current feasible incumbent.
                for y in sorted(choices,key=self.objective,reverse=True):
                    if y is x or allowed(self.matrix(y)):break
                if y is x:break
                x=y
            grid*=.5
        return x

def stats(z,p):
    e=abs(p-z)[z>0]
    if not len(e):
        return dict(pixels=0,missed=0,within_5cm=0,coverage5=0.,median_mm=None,clipped_mae_mm=None)
    def med(a):
        v=float(np.median(a))
        return round(v*1000,3) if np.isfinite(v) else None
    return dict(pixels=int(len(e)),missed=int(np.isinf(e).sum()),within_5cm=int((e<=.05).sum()),
                coverage5=round(float(np.mean(e<=.05)),7),median_mm=med(e),
                clipped_mae_mm=round(float(np.minimum(e,.3).mean(dtype=np.float64)*1000),3))

def change(prev,post):
    gain=post-prev
    total=max(prev[:,2].sum(),1)
    delta=gain.sum(0)
    return dict(rgb_edge_before=round(float(prev[:,5].sum()/max(1,prev[:,6].sum())),5),
                rgb_edge_after=round(float(post[:,5].sum()/max(1,post[:,6].sum())),5),
                weight=round(float(total),1), gain5=round(float(delta[1]/total),6),
                score=round(float(delta[0]/total),6),own5_before=round(float(prev[:,3].sum()/total),5),
                own5_after=round(float(post[:,3].sum()/max(post[:,2].sum(),1)),5),
                mae_reduction_mm=round(float(delta[4]/total*1000),3),
                wins=int((gain[:,0]>.5).sum()),losses=int((gain[:,0]<-.5).sum()))

def compare_layers(a,old,new,bg):
    """Dense paired comparison over the union of the two visible masks.
    Include revealed background, including pixels with no model hit."""
    d0,d1=bg.copy().ravel(),bg.copy().ravel()
    for state,d in ((old,d0),(new,d1)):
        for i,z in state.values():
            d[i]=np.minimum(d[i],z)
    ix=np.flatnonzero((d0<bg.ravel())|(d1<bg.ravel()))
    out={}
    split=a.split[ix//(256*192)]
    for k,key in enumerate(['fit','validation']):
        j=ix[split==k]
        out[key]={p:stats(a.z.ravel()[j],d[j]) for p,d in [('before',d0),('after',d1)]}
    return out

def protected_components(a, layers, bg, components, split):
    """Compute separate high-reliability statistics on visible subassemblies.
    A large, biased plane should not justify a bad shift of its fixtures."""
    z=bg.ravel().copy()
    for i,d in layers.values():
        z[i]=np.minimum(z[i],d)
    result={}
    for label,names in components.items():
        pieces=[]
        for name in names:
            if name not in layers:continue
            i,d=layers[name]
            use=(d<=z[i])&(a.split[i//49152]==split)&(a.conf.ravel()[i]>=1)
            pieces.append(i[use])
        if pieces:
            j=np.concatenate(pieces)
            if len(j)>=150:
                result[label]=stats(a.z.ravel()[j],z[j])
    return result

def guard_loss(before,after):
    violations=[]
    for k,b in before.items():
        if b['coverage5']<.7:continue
        p=after.get(k)
        if (not p or p['pixels']<.8*b['pixels'] or p['coverage5']<b['coverage5']-.035
                or p['median_mm']>b['median_mm']+5):
            violations.append(k)
    return violations

def plane_factors(a):
    """Absolute dot product of each axial ray and the local scan normal.
    Estimate normals only across short, confident surface neighbourhoods.
    This diagnostic is independent of all candidate model normals."""
    y,x=np.indices(a.imshape[1:],dtype=np.float64)
    uv=np.stack([x,y,np.ones_like(x)],axis=2)
    factors=np.zeros_like(a.z)
    for j,P in enumerate(a.P):
        rays=uv@np.linalg.inv(P[:,:3]).T
        points=rays*a.z[j,:,:,None]
        u=points[1:-1,2:]-points[1:-1,:-2]
        v=points[2:,1:-1]-points[:-2,1:-1]
        n=np.cross(u,v)
        norm=np.linalg.norm(n,axis=-1)
        conf=a.conf[j]>=1
        ok=(conf[1:-1,1:-1]&conf[1:-1,2:]&conf[1:-1,:-2]&conf[2:,1:-1]&conf[:-2,1:-1])
        ok&=(np.linalg.norm(u,axis=-1)<.1)&(np.linalg.norm(v,axis=-1)<.1)&(norm>1e-8)
        dot=np.abs((n*rays[1:-1,1:-1]).sum(2))/np.maximum(norm,1e-12)
        factors[j,1:-1,1:-1]=np.where(ok & (dot>.15),dot,0.)
    return factors


def geometry(z,before,after,factor):
    use=(factor>0)&(z>0)
    record={'samples':int(use.sum())}
    for label,p in [('before',before),('after',after)]:
        e=np.abs(z[use]-p[use])*factor[use]
        m=np.median(e) if len(e) else np.inf
        record[label]=dict(median_point_plane_mm=round(float(m)*1000,3) if np.isfinite(m) else None,
                           inliers_3cm=int((e<=.03).sum()))
    return record
