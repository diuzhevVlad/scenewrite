"""Sample thin surface disks, preferring the highest resolution visible view."""

import numpy as np
from embreex import rtcore_scene
from embreex.mesh_construction import TriangleMesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def cells(x, pitch):
    ijk = np.floor(x[:, :3] / pitch).astype("i8")
    n = x[:, 3:6]
    axis = np.abs(n).argmax(1)
    face = axis * 2 + (n[np.arange(len(n)), axis] < 0)
    # Exact grouping without scene-specific coordinate bounds.
    low = ijk.min(axis=0)
    size = ijk.max(axis=0) - low + 1
    return np.ravel_multi_index(tuple((ijk - low).T), tuple(size)) * 8 + face


def thin(x, pitch):
    if not len(x):
        return x
    code = cells(x, pitch)
    ids = np.lexsort((x[:, 9], code))
    return x[ids[np.r_[True, np.diff(code[ids]) != 0]]]


def gather(acc, views, j, rng, stride):
    a = views.poses[j]
    h, b = views.h, views.w
    im = views.read(j)
    y, x = np.mgrid[0:h:stride, 0:b:stride].reshape(2, -1)
    x = np.minimum(b - 1, x + rng.integers(0, stride, len(x)))
    y = np.minimum(h - 1, y + rng.integers(0, stride, len(y)))
    f = views.focal[j] * b
    u = np.array([(x + 0.5 - b / 2) / f, (y + 0.5 - h / 2) / f, np.ones(len(x))]).T
    ray = (u @ a[:3, :3].T).astype("f")
    p = np.repeat(a[:3, 3][None].astype("f"), len(x), axis=0)
    hit = acc.run(p, ray, output=1)
    keep = (hit["primID"] >= 0) & (hit["tfar"] < 42) & (hit["tfar"] > 0.055)
    pts = p[keep] + ray[keep] * hit["tfar"][keep, None]
    n = hit["Ng"][keep].astype("f")
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)
    n *= np.where((ray[keep] * n).sum(1) > 0, -1.0, 1.0)[:, None]
    incidence = np.maximum(0.12, -(ray[keep] * n).sum(1) / np.linalg.norm(ray[keep], axis=1))
    footprint = hit["tfar"][keep] / f / incidence**0.6
    cols = im[y[keep], x[keep]].astype("f") / 255.0
    # prefer views in which a point projects to a larger image patch
    return np.column_stack((pts, n, cols, footprint)).astype("f")


def sample(views, mesh_path, pitch, stride):
    acc = rtcore_scene.EmbreeScene()
    _mesh = TriangleMesh(acc, np.load(mesh_path)["triangles"])
    rng = np.random.default_rng(76311)
    buf = []
    for j in range(len(views.poses)):
        buf.append(gather(acc, views, j, rng, stride))
        if (j + 1) % 40 == 0 or j + 1 == len(views.poses):
            buf = [thin(np.concatenate(buf), pitch)]
            print("rays", j + 1, "cells", len(buf[0]))
    return buf[0]


def initialize(x, spacing, degree, limit):
    if len(x) < 5 or limit < 5:
        raise ValueError("Insufficient surface hits or model budget")
    code = cells(x, spacing * 2)
    _, i, j, cnt = np.unique(code, return_index=True, return_inverse=True, return_counts=True)
    j = j.reshape(-1)
    rgb = x[:, 6:9]
    avg = np.stack([np.bincount(j, weights=u) / cnt for u in rgb.T], axis=-1)
    energy = np.bincount(j, weights=((rgb - avg[j]) ** 2).mean(1)) / cnt
    fine = (energy > 0.00065) | (cnt > 5) | (x[i, 9] < 0.006)
    keep = fine[j]
    keep[i] = True
    x[i[~fine], 6:9] = avg[~fine]
    x = x[keep]
    pitch = np.where(fine[j[keep]], spacing, spacing * 1.85)
    if len(x) > limit:
        ix = np.random.default_rng(871).choice(len(x), limit, replace=False)
        x = x[ix]
        pitch = pitch[ix]
    p = x[:, :3]
    n = x[:, 3:6]
    z = np.where((abs(n[:, 2]) > 0.94)[:, None], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    tang = np.cross(z, n)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-10)
    r = Rotation.from_matrix(np.stack([tang, np.cross(n, tang), n], axis=-1)).as_quat()[
        :, [3, 0, 1, 2]
    ]
    # Wider disks on isolated distant samples, narrow along each surface normal.
    d = cKDTree(p).query(p, k=5, workers=4)[0][:, 1:].mean(1)
    sigma = np.maximum(0.55 * pitch, np.minimum(0.078, 0.70 * d))
    parameters = np.zeros((len(p), 11 + 3 * (degree + 1) ** 2), dtype="f")
    parameters[:, :3] = p
    parameters[:, 3:7] = r
    parameters[:, 7:10] = np.log(sigma[:, None] * [1, 1, 0.20])
    parameters[:, 10] = 0.9
    parameters[:, 11:14] = (np.clip(x[:, 6:9], 0.01, 0.99) - 0.5) / 0.2820947918
    return parameters, pitch
