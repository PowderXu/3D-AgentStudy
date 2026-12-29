"""Kinematic and narrow-phase tests for candidate rigid motions."""
import numpy as np
from scipy.spatial import ConvexHull
from scene_io import transform

def bounds(v):
    return np.array([v.min(0),v.max(0)])

def overlap(a,b):
    return (np.minimum(a[1],b[1])-np.maximum(a[0],b[0])).min()

class Clearance:
    def __init__(self,trial,motions,ignore=(),support=None):
        self.a=trial.a
        self.meshes=self.a.scene.meshes
        self.moving={n:np.ascontiguousarray(transform(motions[n],self.meshes[n].v)) for n in trial.names}
        self.stationary={}
        self.baseline={}
        self.blocked={}
        self.tested={}
        self.floor=None
        self.top=None
        self.feet={}
        for n,mesh in self.meshes.items():
            if n in self.moving or n in ignore:continue
            v=np.ascontiguousarray(transform(motions[n],mesh.v))
            box=bounds(v)
            if overlap(trial.bounds,box)<-.4:continue
            self.stationary[n]=(v,box)
            if support==n:
                top=v[v[:,2]>box[1,2]-.003]
                if len(top)>2:
                    self.top=ConvexHull(top[:,:2]).equations
                    for item,pts in self.moving.items():
                        foot=pts[np.abs(pts[:,2]-box[1,2])<.004]
                        if len(foot):self.feet[item]=(foot,max(self.overhang(foot),.001))
    def overhang(self,v):
        return np.max(v[:,:2]@self.top[:,:2].T+self.top[:,2])
    def count(self,n,v,m,w):
        a,b=self.meshes[n].f,self.meshes[m].f
        return self.a.lib.collisions(v.ctypes.data,a.ctypes.data,len(a),w.ctypes.data,b.ctypes.data,len(b))
    def violation(self,T):
        for n,(foot,margin) in self.feet.items():
            if self.overhang(transform(T,foot))>margin+.0005:return n+' overshoots support'
        for n,v0 in self.moving.items():
            v=np.ascontiguousarray(transform(T,v0))
            b=bounds(v)
            for m,(w,b2) in self.stationary.items():
                if overlap(b,b2)<.0001:continue
                cross=self.count(n,v,m,w)
                if not cross:continue
                if (n,m) not in self.baseline:
                    self.baseline[n,m]=self.count(n,v0,m,w)
                initial=self.baseline[n,m]
                if not initial or cross>initial*1.15+2:
                    return n+' intersects '+m
        return None
    def allowed(self,T):
        key=T.tobytes()
        if key not in self.tested:
            reason=self.violation(T)
            if reason:self.blocked[reason]=self.blocked.get(reason,0)+1
            self.tested[key]=not reason
        return self.tested[key]
