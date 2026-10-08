"""LiDAR ray-cast simulation and realism injection.

The geometry step is deterministic: we shoot rays from virtual sensors at the
mesh and record where they hit. Realism is added afterwards as noise, ray-drop,
and a synthesized intensity channel.

Two scan modes are provided:
  - single spinning sensor (one origin, 360 sweep) for the live aesthetic.
  - multi-station orbit scan (`scan_full`) for full surface coverage: a sphere
    of viewpoints around the object, each casting a frustum inward, accumulated.
A single interior origin can only see inward-facing surfaces near its elevation
band, so full coverage requires looking at the object from many directions.
"""
import numpy as np
import open3d as o3d


def build_scene(mesh):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def bounding_sphere(mesh):
    bb = mesh.get_axis_aligned_bounding_box()
    center = np.asarray(bb.get_center())
    radius = 0.5 * float(np.linalg.norm(bb.get_extent()))
    return center, max(radius, 1e-6)


def make_rays(origin, channels, h_res, vfov_min_deg, vfov_max_deg,
              h_fov_deg=360.0):
    elev = np.deg2rad(np.linspace(vfov_min_deg, vfov_max_deg, channels))
    az = np.deg2rad(np.linspace(0.0, h_fov_deg, h_res, endpoint=False))
    elev_g, az_g = np.meshgrid(elev, az, indexing="ij")  # rows=beam, cols=az
    ce = np.cos(elev_g)
    dirs = np.stack([ce * np.cos(az_g), ce * np.sin(az_g), np.sin(elev_g)],
                    axis=-1).reshape(-1, 3).astype(np.float32)
    origins = np.tile(np.asarray(origin, np.float32), (dirs.shape[0], 1))
    rays = np.concatenate([origins, dirs], axis=1).astype(np.float32)
    return rays, (channels, h_res)


def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(theta),
                     np.sin(phi) * np.sin(theta),
                     np.cos(phi)], axis=1)


def station_origins(center, radius, stations, dist_mult=2.5):
    return center[None, :] + fibonacci_sphere(stations) * radius * dist_mult


def make_station_rays(origin, center, radius, grid, margin_deg=8.0):
    origin = np.asarray(origin, np.float64)
    center = np.asarray(center, np.float64)
    fwd = center - origin
    dist = np.linalg.norm(fwd)
    fwd = fwd / dist
    half = np.arcsin(np.clip(radius / dist, 0.0, 1.0)) + np.deg2rad(margin_deg)
    t = np.tan(half)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(fwd, up)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(up, fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    lin = np.linspace(-t, t, grid)
    gx, gy = np.meshgrid(lin, lin)
    dirs = (fwd[None, None, :]
            + gx[..., None] * right[None, None, :]
            + gy[..., None] * up[None, None, :]).reshape(-1, 3)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    origins = np.tile(origin.astype(np.float32), (dirs.shape[0], 1))
    return np.concatenate([origins, dirs.astype(np.float32)], axis=1)


def cast(scene, rays, max_range):
    ans = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
    t = ans["t_hit"].numpy()
    normals = ans["primitive_normals"].numpy()
    dirs = rays[:, 3:6]
    points = rays[:, :3] + dirs * t[:, None]
    valid = np.isfinite(t) & (t <= max_range)
    return points, t, dirs, normals, valid


def add_realism(points, t, dirs, normals, valid, range_noise, drop_prob,
                rng=None, normalize=True):
    if rng is None:
        rng = np.random.default_rng()

    keep = valid.copy()
    if drop_prob > 0.0:
        keep &= rng.random(keep.shape[0]) > drop_prob
    idx = np.where(keep)[0]
    if idx.size == 0:
        return np.empty((0, 3), np.float32), np.empty((0,), np.float32)

    d = dirs[idx]
    n = normals[idx]
    t0 = t[idx]
    ti = t0.copy()
    if range_noise > 0.0:
        ti = ti + rng.normal(0.0, range_noise, ti.shape)

    pts = points[idx] + d * (ti - t0)[:, None]

    # intensity: brighter for head-on hits and closer ranges
    cos_inc = np.clip(np.abs(np.sum(-d * n, axis=1)), 0.0, 1.0)
    intensity = cos_inc / np.clip(ti, 1e-3, None) ** 2
    if normalize and intensity.max() > 0:
        intensity = intensity / intensity.max()
    return pts.astype(np.float32), intensity.astype(np.float32)


def normalize_intensity(inten):
    if inten.size == 0:
        return inten
    m = float(inten.max())
    return inten / m if m > 0 else inten


def voxel_dedupe(pts, inten, voxel):
    if voxel <= 0.0 or pts.shape[0] == 0:
        return pts, inten
    keys = np.floor(pts / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx], inten[idx]


def coverage_range(center, radius, dist_mult=2.5):
    return radius * dist_mult + 2.2 * radius


def scan_full(scene, mesh, stations, grid, range_noise, drop_prob,
              rng=None, voxel=0.0, dist_mult=2.5):
    if rng is None:
        rng = np.random.default_rng(0)
    center, radius = bounding_sphere(mesh)
    rng_eff = coverage_range(center, radius, dist_mult)
    origins = station_origins(center, radius, stations, dist_mult)

    all_pts, all_int = [], []
    for o in origins:
        rays = make_station_rays(o, center, radius, grid)
        pts, t, d, n, valid = cast(scene, rays, rng_eff)
        p, inten = add_realism(pts, t, d, n, valid, range_noise, drop_prob,
                               rng, normalize=False)
        if len(p):
            all_pts.append(p)
            all_int.append(inten)
    if not all_pts:
        return np.empty((0, 3), np.float32), np.empty((0,), np.float32)
    pts = np.concatenate(all_pts)
    inten = normalize_intensity(np.concatenate(all_int))
    return voxel_dedupe(pts, inten, voxel)
