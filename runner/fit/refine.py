"""Offline rigid calibration. Run python3 refine.py input.glb scene.glb.

Keep groups.json and the registered RGB-D files together beside the input
or this script. Only declared mesh families move, in declaration order.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys,shutil,hashlib
import json,time,tempfile
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.spatial import QhullError
from scipy.spatial.transform import Rotation
from scene_io import Scene, transform, affine
from depth_fit import (Scan, Trial, change, compare_layers, geometry, guard_loss,
                       protected_components, stamp, start, stats)
from constraints import Clearance

SUPPORTED = {'table', 'free', 'desktop'}
KINDS = SUPPORTED | {'wall', 'ceiling', 'mounted', 'shelf'}


@dataclass(frozen=True)
class Group:
    row: int
    root: str
    kind: str
    names: tuple[str, ...]  # Root first, then the exact declared members.
    support: str | None


def parse_group(row: object, index: int, meshes: Collection[str]) -> Group:
    if not isinstance(row, dict) or set(row) != {'root', 'kind', 'members', 'support'}:
        raise ValueError('expected root, kind, members and support')
    root, kind = row['root'], row['kind']
    members, support = row['members'], row['support']
    if not isinstance(kind, str) or kind not in KINDS:
        raise ValueError('unknown kind')
    if not isinstance(members, list):
        raise ValueError('members must be an array')
    names = (root, *members)
    for name in names + (() if support is None else (support,)):
        if not isinstance(name, str) or not name.strip():
            raise ValueError('expected a nonempty mesh name')
        if name not in meshes:
            raise ValueError(f'unknown mesh {name!r}')
    if len(set(names)) != len(names):
        raise ValueError('duplicate member or repeated implicit root')
    if support is not None:
        if kind not in SUPPORTED:
            raise ValueError('support is only allowed for table, free or desktop')
        if support in names:
            raise ValueError('support must be separate from the moving family')
    return Group(index, root, kind, names, support)


def validate_groups(rows: object, meshes: Collection[str]) -> tuple[list[Group], list[dict]]:
    """Validate before fitting so a later child cannot be split by an earlier move."""
    if not isinstance(rows, list):
        raise ValueError('groups.json must be an array')
    groups: dict[str, Group] = {}
    rejected = []

    def reject(index: int, reason: str) -> None:
        row = rows[index - 1]
        root = row.get('root') if isinstance(row, dict) else None
        label = root if isinstance(root, str) else f'row {index}'
        rejected.append(dict(row=index, group=label, nodes=[], accepted=False, reason=reason))

    for index, row in enumerate(rows, 1):
        try:
            group = parse_group(row, index, meshes)
            if group.root in groups:
                raise ValueError('duplicate root')
            groups[group.root] = group
        except ValueError as error:
            reject(index, str(error))

    families = {root: set(g.names) for root, g in groups.items()}
    candidates = []
    for g in groups.values():
        nodes = families[g.root]
        for child in groups.values():
            if child is g:
                continue
            if child.root in nodes or child.support in nodes:
                if not families[child.root] < nodes:
                    reason = 'incomplete or cyclic family'
                elif child.row < g.row:
                    reason = 'parent must precede child'
                elif child.support and child.support not in nodes:
                    reason = 'would separate child from support'
                else:
                    continue
                reject(g.row, f'{reason} (row {child.row})')
                break
        else:
            candidates.append(g)

    # Reserve declared subfamilies before resolving competing claims on a
    # loose member. An unrelated earlier row must not split a later child.
    roots = {g.root for g in candidates}
    linked = set()
    for parent in candidates:
        children = roots.intersection(parent.names[1:])
        if children:
            linked.add(parent.root)
            linked.update(children)
    valid = []
    for g in sorted(candidates, key=lambda item: item.root not in linked):
        nodes = families[g.root]
        for other in valid:
            owned = families[other.root]
            if nodes & owned and not (nodes < owned or owned < nodes):
                reject(g.row, f'partial overlap with row {other.row}')
                break
        else:
            valid.append(g)
    return sorted(valid, key=lambda g: g.row), rejected


def error_rose(before: dict, after: dict, key: str, tolerance: float = 0.) -> bool:
    """Missing model hits can give an infinite (JSON null) median."""
    old, new = before[key], after[key]
    return old is not None and (new is None or new > old + tolerance)


def motion_axes(kind: str, normal: np.ndarray | None) -> tuple[list, list, list]:
    """Trial directions, hard limits and initial search steps in metres/radians."""
    X, Y, Z, R = np.eye(4)
    if kind == 'wall':
        return [np.r_[normal, 0.], np.zeros(4)], [.02, .034], [.008, .012]
    if kind == 'mounted':
        return [np.r_[normal, 0.]], [.028], [.012]
    if kind == 'ceiling':
        return [-Z, np.zeros(4), np.zeros(4)], [.045, .012, .012], [.012, .006, .006]
    if kind == 'shelf':
        return [Z], [.04], [.016]
    if kind == 'table':
        return [X, Y], [.1, .1], [.032, .032]
    if kind == 'desktop':
        return [X, Y, R], [.035, .035, .09], [.016, .016, .04]
    if kind == 'free':
        return [X, Y, R], [.07, .07, .14], [.028, .028, .06]
    raise ValueError('unknown kind')


def configure_plane(trial: Trial, vertices: np.ndarray, normal: np.ndarray | None) -> None:
    """Use current world geometry, including any accepted parent motion."""
    pivot = trial.pivot
    if normal is None:
        def ceiling(x):
            r = Rotation.from_rotvec([x[1], x[2], 0]).as_matrix()
            dz = np.max((vertices - pivot) @ (r - np.eye(3))[2])
            return affine(r, pivot - r @ pivot - [0, 0, dz + x[0]])
        trial.custom = ceiling
        trial.prior = lambda x: .005 * (np.linalg.norm(x[1:]) / .01)**2
    else:
        hinge = pivot + normal * (np.max(vertices @ normal) - pivot @ normal)
        hinge[2] = vertices[:, 2].max()
        height = np.ptp(vertices[:, 2])
        axis = np.cross(normal, [0., 0., 1.])

        def lean(x):
            r = Rotation.from_rotvec(axis * (x[1] / height)).as_matrix()
            return affine(r, hinge - r @ hinge + normal*x[0] - [0, 0, height*(1-r[2, 2])])
        trial.custom = lean
        trial.limits[1] = min(trial.limits[1], .02 * height)
        trial.prior = lambda x: .004 * (x[1] / .03)**2


def configure_support(trial: Trial, tests: Clearance, base: str, info: dict) -> None:
    """Check the complete footprint, even when the initial contact has a gap."""
    if tests.top is None:
        raise ValueError('no usable horizontal support footprint')
    vertices, box = tests.stationary[base]
    top = box[1, 2]
    mesh = trial.a.scene.meshes[base]
    on_top = np.all(vertices[:, 2][mesh.f] >= top - .003, axis=1)
    triangles = vertices[mesh.f[on_top]]
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    if not np.any(abs(normals[:, 2]) > .999 * np.linalg.norm(normals, axis=1)):
        raise ValueError('no horizontal support face')
    bottom = trial.bounds[0, 2]
    gap = bottom - top
    info.update(support=base, initial_support_gap_mm=round(float(1000 * gap), 3))
    if abs(gap) >= .12:
        raise ValueError('support gap exceeds correction limit')
    if abs(gap) > .003:
        # The vertical correction is included in every rendered nonzero trial.
        trial.support_dz = -gap
    for name, points in tests.moving.items():
        foot = points[points[:, 2] <= bottom + .004]
        if len(foot):
            if tests.overhang(foot) > .001:
                raise ValueError('initial footprint outside support')
            tests.feet[name] = (foot, .001)


class Fitter:
    def __init__(self, scene: Scene, folder: Path):
        self.scene = scene
        rows = json.loads((folder / 'groups.json').read_text(encoding='utf-8'))
        self.groups, self.report = validate_groups(rows, scene.meshes)
        self.a = Scan(scene, folder)
        self.source_layers = self.a.layers.copy()
        self.before = self.a.compose()
        self.motions = {n: np.eye(4) for n in scene.meshes}

    def vertices(self, name: str) -> np.ndarray:
        return transform(self.motions[name], self.scene.meshes[name].v)

    def components(self, group: Group) -> dict[str, tuple[str, ...]]:
        """Protect nested families together, plus individually declared parts."""
        parts = {n: (n,) for n in group.names[1:]}
        for child in self.groups:
            if child.root in parts:
                parts[child.root] = child.names
        return parts

    def fit(self, group: Group) -> None:
        name, names, kind = group.root, group.names, group.kind
        info = dict(row=group.row, group=name, nodes=names, root=name, mode=kind, accepted=False)
        self.report.append(info)
        m = self.scene.meshes[name]
        pivot = transform(self.motions[name], m.pivot)
        vertices = self.vertices(name)
        normal = None
        if kind in ('wall', 'mounted'):
            normals = m.normals @ self.motions[name][:3, :3].T
            area = m.area * (abs(normals[:, 2]) < .05)
            if not area.max() or np.ptp(vertices[:, 2]) < 1e-6:
                info.update(reason='no reliable vertical mounting plane')
                return
            normal = normals[np.argmax(area)].copy()
            normal[2] = 0
            normal /= np.linalg.norm(normal)
            center = np.median([transform(self.motions[k], mesh.pivot)
                                for k, mesh in self.scene.meshes.items()], axis=0)
            if normal @ (center - pivot) < 0:
                normal *= -1
        trial = Trial(self.a, names, self.motions, pivot, *motion_axes(kind, normal))
        if trial.area < 350:
            info.update(reason='too little visible training area')
            return
        if kind in ('wall', 'ceiling'):
            configure_plane(trial, vertices, normal)
        else:
            trial.rgb_weight = .22
        try:
            tests = Clearance(trial, self.motions, support=group.support)
            if group.support is not None:
                configure_support(trial, tests, group.support, info)
        except QhullError:
            info.update(reason='degenerate support footprint')
            return
        except ValueError as error:
            info.update(reason=str(error))
            return
        info['collision_vetoes'] = tests.blocked
        parts = self.components(group)
        prev = {n: self.a.layers[n] for n in names}
        base = protected_components(self.a, prev, trial.bg, parts, 0) if parts else {}
        anchors = np.array([transform(self.motions[k], self.scene.meshes[k].pivot)
                            for key, q in base.items() if q['coverage5'] >= .8 and q['pixels'] >= 1000
                            for k in parts[key]])
        # Bound every member, including distant points swept by a small yaw.
        # The eight corners bound the displacement throughout the box.
        corners = np.array(np.meshgrid(*trial.bounds.T)).reshape(3, -1).T
        max_move = .06 if kind in ('wall', 'ceiling', 'desktop') else .18
        carries_support = any(g.support in names for g in self.groups)

        def allowed(T: np.ndarray) -> bool:
            if np.max(np.linalg.norm(transform(T, corners) - corners, axis=1)) > max_move:
                return False
            if carries_support and not np.allclose(T[2, :2], 0):
                return False
            if kind in ('wall', 'ceiling'):
                delta = transform(T, vertices) - vertices
                if kind == 'ceiling':
                    if delta[:, 2].max() > .0001 or delta[:, 2].min() < -min(.06, np.ptp(vertices[:, 2])):
                        return False
                else:
                    dist = delta @ normal
                    if dist.min() < -.0001 or dist.max() > .035:
                        return False
                    if anchors.size and np.max(np.linalg.norm(transform(T, anchors)-anchors, axis=1)) > .005:
                        return False
            return tests.allowed(T)

        x = trial.optimize(allowed)
        if kind in ('free', 'desktop') and x[2] != 0:
            # Re-optimize translation alone. Retain yaw only when the
            # more complex model earns its improvement on held views.
            shift=trial.optimize(allowed,dimensions=2)
            train_gain=trial.objective(x)-trial.objective(shift)
            val_gain=change(trial.measure(shift,trial.val),trial.measure(x,trial.val))
            info['yaw_comparison']=dict(training_objective_gain=float(train_gain),
                                        validation=val_gain,translation_only_m=trial.delta(shift)[:3].tolist())
            if train_gain<.002 or val_gain['score']<=0 or val_gain['gain5']<0:
                x=shift
                info['yaw_comparison']['decision']='translation only'
            else:info['yaw_comparison']['decision']='yaw supported'
        if parts and x.any():
            info['attenuation']=[]
            for iteration in range(4):
                T=trial.matrix(x)
                new={k:self.a.layer(self.scene.meshes[k],T@self.motions[k]) for k in names}
                after=protected_components(self.a,new,trial.bg,parts,0)
                worse=guard_loss(base,after)
                if not worse:break
                info['attenuation'].append(worse)
                x=x*.5
            else:
                info.update(reason='protected components would regress on fit views')
                return
            if not allowed(T):
                info.update(reason='reduced proposal violates clearance or contact limits')
                return
        if not x.any():
            info.update(reason='original pose maximizes feasible regularized fit', evaluations=len(trial.cache))
            return
        self.evaluate(trial, x, info, parts)
        # A single predeclared half-step may rescue a protected attachment.
        if kind in ('wall', 'ceiling') and info['reason'].startswith('protected validation'):
            fallback = x * .5
            T = trial.matrix(fallback)
            if allowed(T):
                reduced = {k: self.a.layer(self.scene.meshes[k], T @ self.motions[k]) for k in names}
                if guard_loss(base, protected_components(self.a, reduced, trial.bg, parts, 0)):
                    return
                alternative = dict(row=group.row, group=name, root=name, nodes=names, mode=kind,
                                   accepted=False, rejected_full_step=info, collision_vetoes=tests.blocked)
                self.evaluate(trial, fallback, alternative, parts)
                self.report[-1] = alternative

    def evaluate(self, trial: Trial, x: np.ndarray, info: dict, parts: dict) -> None:
        pivot=trial.pivot
        names=trial.names
        kind=info['mode']
        T=trial.matrix(x)
        info.update(proposal_blender_matrix=T.tolist(), evaluations=len(trial.cache),
                    displacement_m=(transform(T,pivot)-pivot).round(7).tolist(),
                    rotation_vector_rad=Rotation.from_matrix(T[:3,:3]).as_rotvec().round(7).tolist())
        info['fit']=f=change(trial.base,trial.measure(x,trial.train))
        info['validation']=v=change(trial.measure(trial.zero,trial.val),trial.measure(x,trial.val))
        why='validated gain'
        for split,r in [('fit',f),('validation',v)]:
            if r['weight'] < 140 or r['wins']<2: why=split+' has insufficient independent support'
            elif r['score']<.002 or r['gain5']<=0: why=split+' lacks both robust and coverage gain'
            elif r['mae_reduction_mm']<-.5: why=split+' increases truncated depth error'
            elif r['own5_after']<r['own5_before']-.005: why=split+' loses object inliers'
            elif r['wins']*2<r['losses']:why=split+' inconsistent across views'
            elif kind=='shelf' and r['rgb_edge_after']<=r['rgb_edge_before']+.005:
                why=split+' lacks RGB contour support for thin structure'
            else: continue
            break
        if why=='validated gain':
            prev={n:self.a.layers[n] for n in names}
            new={n:self.a.layer(self.scene.meshes[n],T@self.motions[n]) for n in names}
            if parts:
                b=protected_components(self.a,prev,trial.bg,parts,1)
                p=protected_components(self.a,new,trial.bg,parts,1)
                info['protected_validation']=dict(before=b,after=p)
                if guard_loss(b,p):why='protected validation loss on '+', '.join(guard_loss(b,p))
            info['visible_union']=metrics=compare_layers(self.a,prev,new,trial.bg)
            for key,pair in metrics.items():
                before,after=pair['before'],pair['after']
                if after['within_5cm']<=before['within_5cm']:
                    why=key+' no unweighted coverage benefit'
                elif error_rose(before, after, 'median_mm', 1.):
                    why=key+' median depth error rose'
                elif error_rose(before, after, 'clipped_mae_mm', .3):
                    why=key+' unweighted depth error rose'
            if why=='validated gain':
                for n in names:
                    self.motions[n]=T@self.motions[n]
                self.a.layers.update(new)
                info['accepted']=True
        info['reason']=why
        stamp(info['group'],np.round(x*1000,2),len(trial.cache),why,
              'gain%',round(100*f['gain5'],2),round(100*v['gain5'],2),v['wins'],v['losses'])

    def run(self) -> None:
        assigned = set()
        for group in self.groups:
            self.fit(group)
            assigned.update(group.names)
        self.report.sort(key=lambda record: record['row'])
        for name in self.scene.meshes:
            if name not in assigned:
                self.report.append(dict(group=name, nodes=[name], accepted=False,
                                        reason='static occluder outside valid groups'))
        self.final_check()

    def final_check(self) -> None:
        # Conditional leave-one-assembly-out test. A child proposal and a
        # previously fitted support form one family for rollback purposes.
        families=[]
        for r in self.report:
            if not r['accepted']:continue
            nodes=set(r['nodes'])
            for group in families:
                if nodes.intersection(group[0]):
                    group[0].update(nodes)
                    group[1].append(r)
                    break
            else: families.append((nodes,[r]))
        for nodes,records in reversed(families):
            a=self.a
            old={n:self.source_layers[n] for n in nodes}
            new={n:a.layers[n] for n in nodes}
            result=compare_layers(a,old,new,a.compose(nodes))['validation']
            b,p=result['before'],result['after']
            for r in records:r['family_validation']=result
            if (p['within_5cm']<=b['within_5cm'] or error_rose(b, p, 'clipped_mae_mm', .3)
                    or error_rose(b, p, 'median_mm', 1.)):
                a.layers.update(old)
                for n in nodes:self.motions[n]=np.eye(4)
                for r in records:r.update(accepted=False,reason='joint validation rollback')

    def contacts(self) -> list[dict]:
        # Final support gaps include any later motion of a dependent item.
        gaps=[]
        for r in self.report:
            if 'support' not in r:continue
            root,base=r['root'],r['support']
            bottom = min(self.vertices(n)[:, 2].min() for n in r['nodes'])
            gap = 1000 * (bottom - self.vertices(base)[:, 2].max())
            gaps.append(dict(item=root,support=base,before_mm=r['initial_support_gap_mm'],
                             after_mm=round(float(gap),3),accepted=r['accepted']))
        return gaps

    def summary(self) -> dict:
        a=self.a
        after=a.compose()
        def pair(mask):
            z=a.z[mask]
            return {k:stats(z,p[mask]) for k,p in [('before',self.before),('after',after)]}
        splits=['fit','validation','audit']
        total={k:pair(a.split==j) for j,k in enumerate(splits)}
        total['all']=pair(slice(None))
        total['high_confidence']=pair(a.conf==2)
        planar={key:geometry(a.z[a.split==j],self.before[a.split==j],after[a.split==j],a.plane[a.split==j])
                for j,key in enumerate(splits)}
        planar['all']=geometry(a.z,self.before,after,a.plane)
        frames=[dict(frame=i,split=splits[a.split[j]],geometry=geometry(a.z[j],self.before[j],after[j],a.plane[j]),**pair(j)) for j,i in enumerate(a.ids)]
        for key,metrics in total.items():
            b,p=metrics['before'],metrics['after']
            stamp(key,'coverage',b['coverage5'],'->',p['coverage5'],
                  'median mm',b['median_mm'],'->',p['median_mm'])
        regressions={key:[r['frame'] for r in frames if r['split']==key and
                          r['after']['within_5cm']<r['before']['within_5cm']] for key in splits}
        return dict(aggregate=total,geometry=planar,frames=frames,groups=self.report,
                    support_contacts=self.contacts(),lower_coverage_frames=regressions,
                    motions_blender={k:T.tolist() for k,T in self.motions.items() if not np.array_equal(T,np.eye(4))})

def publish(candidate: Path, log: Path, dst: Path) -> None:
    """Stage both files on the destination filesystem. If either replace
    fails, retain the previous matching pair, including the no-output case."""
    report=dst.with_name('refine.json')
    backups=[]
    for out in (dst,report):
        if out.is_symlink() or (out.exists() and not out.is_file()):
            raise ValueError('Expected a regular output path: '+str(out))
        previous=candidate.parent/('old-'+out.name)
        if out.exists():shutil.copyfile(out,previous)
        backups.append((out,previous))
    installed=0
    try:
        for staged,(out,_) in zip((candidate,log),backups):
            os.replace(staged,out)
            installed+=1
    except BaseException:
        for out,previous in reversed(backups[:installed]):
            if previous.exists():os.replace(previous,out)
            else:out.unlink(missing_ok=True)
        raise


def verify(scene: Scene, check: Scene, motions: dict[str, np.ndarray]) -> None:
    if check.tail!=scene.tail or list(scene.meshes)!=list(check.meshes):
        raise ValueError('Mesh list or binary payload changed')
    if len(scene.doc['meshes'])!=len(check.doc['meshes']):
        raise ValueError('Mesh count changed')
    if any('uri' in b and not b['uri'].startswith('data:') for k in ['buffers','images']
           for b in check.doc.get(k,[])):
        raise ValueError('Expected an embedded GLB')
    for n,m in check.meshes.items():
        T=motions[n]
        if not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1.e-8) or np.linalg.det(T[:3,:3])<0:
            raise ValueError('Non-rigid transform: '+n)
        if not np.allclose(m.v,transform(T,scene.meshes[n].v),atol=1e-7,rtol=0):
            raise ValueError('Reopened geometry diverges: '+n)


def write_result(src: Path, dst: Path, fit: Fitter) -> None:
    scene=fit.scene
    result=fit.summary()
    # Final whole-room guard independent of the order of the group updates.
    val=result['aggregate']['validation']
    old,new=val['before'],val['after']
    rollback=(new['coverage5']<old['coverage5'] or error_rose(old, new, 'median_mm')
              or error_rose(old, new, 'clipped_mae_mm'))
    if rollback:
        for group in fit.report:
            if group['accepted']:
                group.update(accepted=False,reason='whole-room validation rollback')
        fit.motions={n:np.eye(4) for n in scene.meshes}
        fit.a.layers=fit.source_layers.copy()
        result=fit.summary()
    result['rollback']=rollback
    with tempfile.TemporaryDirectory(dir=dst.parent) as td:
        tmp=Path(td)/'candidate.glb'
        if not result['motions_blender']:shutil.copyfile(src,tmp)
        else:scene.write(tmp,fit.motions)
        check=Scene(tmp)
        verify(scene,check,fit.motions)
        result['mesh_count']=len(check.meshes)
        result['triangle_count']=sum(len(m.f) for m in check.meshes.values())
        result['checks']={'input_mesh_nodes':len(scene.meshes),'output_mesh_nodes':len(check.meshes),
                          'unchanged_binary_chunk':True,'verified_rigid_world_transforms':True,
                          'input_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),
                          'output_sha256':hashlib.sha256(tmp.read_bytes()).hexdigest()}
        result['protocol']={
            'units':'Blender XYZ metres, rotations in radians, depth residuals axial',
            'split':'Interleaved whole views by sorted scan order. Fit proposes, validation selects or rejects, audit is report only.',
            'coverage5':'Fraction within 50 mm among all positive depth samples. Missing renders are failures.',
            'median_mm':'Median absolute axial error with no-hit pixels at infinity.',
            'clipped_mae_mm':'Mean absolute error capped at 300 mm including no-hit pixels.',
            'support_contacts':'Signed vertical gap of base geometry above horizontal support. Positive values indicate a gap.',
            'geometry':'Axial residual projected onto local observed normals on confident smooth neighborhoods. No-hits fail the 30 mm test.',
            'gain5':'Confidence-weighted net gain in covered pixels / initial visible group weight.',
            'score':'Gain in bounded multi-scale depth utility / initial visible group weight.',
            'visible_union':'Absolute scene statistics over either visible silhouette, with occlusion and revealed background.',
            'family_validation':'Conditional comparison in the final scene, reverting linked changes together.',
            'motions_blender':'Final world-space left multipliers. Unlisted nodes retain original world pose.'}
        result['seconds']=time.monotonic()-start
        log=Path(td)/'refine.json'
        log.write_text(json.dumps(result,indent=2,allow_nan=False))
        publish(tmp,log,dst)
    stamp('verified',len(check.meshes),'mesh nodes')


def main() -> None:
    if len(sys.argv)!=3:raise SystemExit('Usage: python3 refine.py input.glb scene.glb')
    src,dst=map(Path,sys.argv[1:])
    if src.resolve()==dst.resolve() or dst.suffix.lower()!='.glb':
        raise ValueError('Choose a separate .glb output path')
    scene=Scene(src)
    folder = src.parent if (src.parent / 'groups.json').is_file() else Path(__file__).resolve().parent
    fit = Fitter(scene, folder)
    fit.run()
    write_result(src,dst,fit)

if __name__=='__main__':main()
