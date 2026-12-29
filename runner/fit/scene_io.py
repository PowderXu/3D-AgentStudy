"""Read and patch GLB nodes, project the registered views and render depth on CPU."""
import copy
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

# Work in Blender coordinates, Z up. GLB and ARKit are Y up.
B = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
B4 = np.eye(4)
B4[:3, :3] = B


def affine(r, t):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, t
    return m


def transform(m, points):
    return points @ m[:3, :3].T + m[:3, 3]


def node_matrix(node):
    if 'matrix' in node:
        return np.array(node['matrix'], float).reshape(4, 4).T
    r = Rotation.from_quat(node.get('rotation', [0, 0, 0, 1])).as_matrix()
    return affine(r * node.get('scale', [1, 1, 1]), node.get('translation', [0, 0, 0]))


class Mesh:
    def __init__(self, vertices, faces):
        self.v = np.ascontiguousarray(vertices, np.float64)
        self.f = np.ascontiguousarray(faces, np.int32)
        if self.f.min() < 0 or self.f.max() >= len(self.v):
            raise ValueError("Out-of-bounds mesh indices")
        a, b, c = self.v[self.f].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        self.area = np.linalg.norm(n, axis=1) * 0.5
        self.normals = n / np.maximum(2 * self.area[:, None], 1e-15)
        self.pivot = (self.v.min(0) + self.v.max(0)) * 0.5


class Scene:
    """Static embedded GLB. Geometry is read in world space for fitting only."""

    def __init__(self, path):
        data = Path(path).read_bytes()
        magic, ver, total, n, kind = struct.unpack_from('<4sIII4s', data)
        if (magic, ver, total, kind) != (b'glTF', 2, len(data), b'JSON'):
            raise ValueError("Expected a glTF 2 binary file")
        self.doc = json.loads(data[20:20 + n])
        self.tail = data[20 + n:]
        self.bin = memoryview(self.tail)[8:]
        self.meshes, self.world = {}, {}

        def visit(idx, parent):
            node = self.doc['nodes'][idx]
            world = parent @ node_matrix(node)
            if 'mesh' in node:
                name = node['name']
                if name in self.world:
                    raise ValueError("Non-unique node name: " + name)
                self.world[name] = world
                vertices, faces = [], []
                start = 0
                for prim in self.doc['meshes'][node['mesh']]['primitives']:
                    if prim.get('mode', 4) != 4:
                        raise ValueError('Expected triangle primitives')
                    p = self.access(prim['attributes']['POSITION'])
                    f = self.access(prim['indices']) if 'indices' in prim else np.arange(len(p))
                    vertices.append(transform(B4 @ world, p))
                    faces.append(f.astype(np.int32).reshape(-1, 3) + start)
                    start += len(p)
                self.meshes[name] = Mesh(np.vstack(vertices), np.vstack(faces))
            for child in node.get('children', []):
                visit(child, world)
        for i in self.doc['scenes'][self.doc.get('scene', 0)]['nodes']:
            visit(i, np.eye(4))

    def access(self, idx):
        a = self.doc['accessors'][idx]
        if 'sparse' in a or 'bufferView' not in a:
            raise ValueError('Expected uncompressed geometry with dense accessors')
        v = self.doc['bufferViews'][a['bufferView']]
        if v.get('buffer', 0) != 0:
            raise ValueError('Expected one embedded GLB buffer')
        dtype = np.dtype({5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[a['componentType']])
        size = {'VEC3': 3, 'SCALAR': 1}[a['type']]
        off = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        return np.ndarray((a['count'], size), dtype, self.bin, off,
                          (v.get('byteStride', size * dtype.itemsize), dtype.itemsize))

    def write(self, path, motions):
        # Keep the entire binary payload, including embedded images, byte-for-byte.
        out = copy.deepcopy(self.doc)

        def visit(i, parent):
            n = out['nodes'][i]
            old = self.doc['nodes'][i]
            local = node_matrix(old)
            if 'mesh' in n:
                world = self.world[n['name']]
                target = B4.T @ motions[n['name']] @ B4 @ world
                if not np.allclose(target, parent @ local, rtol=0, atol=1e-12):
                    local = np.linalg.solve(parent, target)
                    for key in ('translation', 'rotation', 'scale'):
                        n.pop(key, None)
                    n['matrix'] = local.T.ravel().tolist()
            for child in n.get('children', []):
                visit(child, parent @ local)
        for i in out['scenes'][out.get('scene', 0)]['nodes']:
            visit(i, np.eye(4))
        j = json.dumps(out, separators=(',', ':'), allow_nan=False).encode()
        j += b' ' * (-len(j) % 4)
        head = struct.pack('<4sIII4s', b'glTF', 2, 20 + len(j) + len(self.tail), len(j), b'JSON')
        Path(path).write_bytes(head + j + self.tail)


def scan(folder):
    """Landscape depth and RGB have the same origin. No resizing offset
    belongs in K here. P maps Blender metres directly to (u*z, v*z, z)."""
    cams = json.loads((folder / 'cameras.json').read_text())
    ids, projections, depths, conf = [], [], [], []
    for i in sorted(map(int,cams)):
        info = cams[str(i)]
        k = np.array(info['K'], float)
        k[:2] /= 7.5
        projections.append(k @ np.linalg.inv(B4 @ np.array(info['c2w']))[:3])
        ids.append(i)
        for key, out in (('depth',depths),('conf',conf)):
            with Image.open(folder / f'{key}_{i:05d}.png') as im:
                out.append(np.asarray(im))
    return ids, np.array(projections), np.array(depths,np.float32)*.001, np.array(conf)
