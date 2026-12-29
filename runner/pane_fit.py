"""Adapt the Atrium V9 thin-film experiment to planar, measured room partitions."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from fit.scene_io import B4, transform


def pane_grid(scene, names):
    """Use the broadest transmissive primitive, excluding rails and opaque frames."""
    choices = []
    for node in scene.doc["nodes"]:
        if node.get("name") not in names or "mesh" not in node:
            continue
        for prim in scene.doc["meshes"][node["mesh"]]["primitives"]:
            if "material" not in prim:
                continue
            material = scene.doc["materials"][prim["material"]]
            tx = material.get("extensions", {}).get("KHR_materials_transmission", {})
            tau = tx.get("transmissionFactor", 0)
            if tau <= 0:
                continue
            name = node["name"]
            xyz = transform(B4 @ scene.world[name], scene.access(prim["attributes"]["POSITION"]))
            triangles = scene.access(prim["indices"]).reshape(-1, 3)
            a, b, c = xyz[triangles].transpose(1, 0, 2)
            area = np.linalg.norm(np.cross(b-a, c-a), axis=1).sum() / 2
            choices.append((area, name, material["name"], xyz, tau))
    if not choices:
        raise ValueError("No transmissive surface")
    area, name, material, xyz, tau = max(choices, key=lambda entry: entry[0])
    _, axes = np.linalg.eigh(np.cov(xyz.T))
    q = xyz @ axes
    height, width = 21, 33
    thickness, dy, dx = np.ptp(q, axis=0)
    if thickness > 0.12 * dy or dy < 0.02 or area < 0.6 * dx * dy:
        raise ValueError("No sufficiently planar filled pane")
    x, y = np.meshgrid(np.linspace(-dx/2, dx/2, width), np.linspace(-dy/2, dy/2, height))
    mid = (q.max(0) + q.min(0)) / 2
    centers = mid @ axes.T + x.ravel()[:, None] * axes[:, 2] + y.ravel()[:, None] * axes[:, 1]
    sigma = 0.55 * np.hypot(dy/(height-1), dx/(width-1))
    return name, material, centers, axes[:, 0], thickness, sigma, tau


def samples(scene, raster, source, key, item, names):
    name, material, xyz, normal, thick, sigma, tau = pane_grid(scene, names)
    label = list(scene.meshes).index(name)
    indices = cKDTree(xyz).query(xyz, k=12)[1]
    rays = []
    ids = list(raster["ids"])
    for frame, mask in item["masks"].items():
        if not mask["usable"] or int(frame) not in ids:
            continue
        slot = ids.index(int(frame))
        p = raster["P"][slot]
        projected = xyz @ p[:, :3].T + p[:, 3]
        uv = projected[:, :2] / np.maximum(0.001, projected[:, 2:])
        inside = (projected[:, 2] > 0.02) & ((uv >= 0) & (uv < [255, 191])).all(1)
        x, y = np.rint(uv).astype(int).T
        x, y = x.clip(0, 255), y.clip(0, 191)
        path = source / f"run/scan/{key}-{frame}.png"
        image = np.rot90(cv2.imread(str(path), 0))
        mask = cv2.resize(image, (256, 192), interpolation=cv2.INTER_AREA) > 127
        error = np.abs(raster["depth"][slot, y, x] - projected[:, 2])
        ok = inside & mask[y, x] & (raster["labels"][slot, y, x] == label)
        ok &= error < max(0.012, 2*thick)
        if ok.sum() < 15:
            continue
        idx = indices[ok]
        order = (xyz[idx] @ p[2, :3]).argsort(1)
        eye = np.linalg.solve(p[:, :3], -p[:, 3])
        rays.append(dict(frame=int(frame), uv=uv[ok], ray=xyz[ok]-eye, hit=xyz[ok],
                         idx=np.take_along_axis(idx, order, axis=1), cells=np.flatnonzero(ok)))
    if len(rays) < 2:
        raise ValueError(f"Only {len(rays)} modeling views support the measured pane")
    return dict(name=name, material=material, centers=xyz, normal=normal, sigma=sigma,
                prior=tau, rays=rays)


def observations(pane, photos, background):
    """Sample identical rays from the real photo and a render with the pane removed."""
    rows = []
    for slot, rays in enumerate(pane["rays"]):
        def sample(path):
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            uv = (rays["uv"] + 0.5) * (np.array(image.shape[1::-1]) / [256, 192]) - 0.5
            return cv2.remap(image, uv[:, None].astype("f"), None, cv2.INTER_LINEAR)[:, 0, ::-1] / 255
        i = rays["frame"]
        rows.append(dict(frame=np.full(len(rays["uv"]), slot), rgb=sample(photos / f"frame_{i:05}.jpg"),
                         bg=sample(background / f"bare-{i}.png"), ray=rays["ray"], hit=rays["hit"],
                         idx=rays["idx"], cells=rays["cells"]))
    return {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}


def fit(pane, rays, dual, dest):
    """Shared-opacity control and V9 dual geometry/appearance fields on the same rays."""
    import torch
    import torch.nn.functional as F

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32)

    xyz, normal = tensor(pane["centers"]), tensor(pane["normal"])
    ray, hit, rgb, bg = (tensor(rays[k]) for k in ("ray", "hit", "rgb", "bg"))
    idx = torch.as_tensor(rays["idx"], dtype=torch.long)
    n = len(xyz)
    frame = torch.as_tensor(rays["frame"], dtype=torch.long)
    count = len(pane["rays"])
    slots = frame[:, None] * n + idx
    support = torch.zeros(count*n).scatter_add_(0, slots.ravel(), torch.ones(idx.numel()))
    support = (support.reshape(count, n) > 0).sum(0)
    active = support >= 2
    if not active.any():
        raise ValueError("No common pane neighborhoods")
    direction = F.normalize(-ray, dim=1)
    basis = torch.cat([torch.ones_like(direction[:, :1]), direction], 1)
    origin = hit - ray
    denom = ray @ normal
    front = denom.abs() > 0.02
    safe = torch.where(front, denom, 1.0)
    offset = torch.zeros(n, requires_grad=True)
    logits = tensor([1.2, 1.45, -3.3]).repeat(n, 1).requires_grad_()
    sh = torch.zeros(n, 4, 6)
    sh[:, 0] = tensor([1., 1., 1., 2., 2., 2.])
    sh.requires_grad_()
    optimizer = torch.optim.Adam([offset, logits, sh], lr=0.034)

    def incoming(alpha):
        t = (1 - alpha).cumprod(1)
        return F.pad(t[:, :-1], (1, 0), value=1), t[:, -1:]

    def smoothness(value):
        grid = value.reshape(21, 33)
        return grid.diff(dim=0).abs().mean() + grid.diff(dim=1).abs().mean()

    for step in range(161):
        optimizer.zero_grad()
        shift = 0.0015 * offset.tanh()
        delta = (xyz + normal * shift[:, None])[idx] - origin[:, None]
        t = (delta @ normal) / safe[:, None]
        residual = t[..., None] * ray[:, None] - delta
        footprint = torch.exp(-0.5 * (residual / pane["sigma"]).square().sum(-1))
        footprint = footprint * active[idx] * front[:, None]
        rho, tau, beta = logits.sigmoid().unbind(1)
        base = rho * (1 - tau)
        spec = beta * (tau > 0.5) * (rho > 0.35)
        ag = footprint * (rho[idx] if dual else base[idx])
        w = incoming(ag)[0] * ag
        weight = w.sum(1)
        valid = weight > 0.15
        if not valid.any():
            raise ValueError("No identifiable surface in the rendered background")
        depth = (w*t).sum(1) / weight.clamp_min(1e-6)
        geometry = ((depth-1).abs() * ray.norm(dim=1))[valid].mean()
        ab, ar = footprint * base[idx], footprint * spec[idx]
        tc, tail = incoming(1 - (1 - ab) * (1 - ar))
        cb, cr = torch.einsum("nk,njkc->njc", basis, sh[idx]).sigmoid().chunk(2, -1)
        estimate = ((tc*ab)[..., None]*cb + (tc*(1-ab)*ar)[..., None]*cr).sum(1) + tail*bg
        error = (estimate-rgb).abs().mean()
        prior = ((w*tau[idx]).sum(1) - pane["prior"]).abs().mean()
        loss = error + 17*geometry + 8*smoothness(shift) + min(1, step/60)*0.09*prior
        loss = loss + 0.045*smoothness(tau) + 0.015*beta.mean() + 0.003*sh[:, 1:].square().mean()
        if step == 160:
            break
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite film solve")
    values = dict(tau=tau, rho=rho, beta=beta, sh=sh, shift=shift, support=support,
                  active=active, predicted=estimate, centers=xyz, normal=normal)
    np.savez_compressed(dest, **{k: v.detach().numpy() for k, v in values.items()})
    return dict(points=int(active.sum()), rays=len(rgb), rgb_mae=float(error.detach()*255),
                bare_mae=float((bg-rgb).abs().mean()*255), surface_mm=float(geometry.detach()*1000),
                transmission=float(tau[active].detach().median()))
