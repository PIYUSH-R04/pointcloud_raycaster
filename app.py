"""LiDAR Sim PoC.

Upload a photogrammetric mesh, scan it to build a point cloud, tune realism with
the knobs on the left, and export.

Two scan modes:
  - Full coverage (orbit): sensors are placed on a sphere around the object and
    each looks inward, so the union of returns covers the entire outer surface.
    This is the default, and is what you want for "scan the whole model".
  - Single spinning sensor: one origin sweeping 360 in place. Kept for the live
    beam aesthetic; it only sees surfaces facing that one point.
Tick "Animate" before Ray cast to watch it build (sweep beam, or station hops).
"""
import os
import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

import lidar

MESH_EXTS = (".ply", ".obj", ".stl", ".off", ".gltf", ".glb")


class App:
    def __init__(self):
        self.mesh = None
        self.scene_rc = None        # raycasting scene
        self.last_points = None     # (M,3) for export / re-render
        self.last_intensity = None
        self.rng = np.random.default_rng(0)
        self.center = np.zeros(3)   # model bbox center
        self.diag = 1.0             # model diagonal, for scaling defaults
        self._pending_bb = None     # deferred camera target (fixes cam warning)

        # animation state
        self.animating = False
        self.anim_mode = None       # "sweep" or "stations"
        self._acc_pts = []
        self._acc_int = []
        # sweep mode
        self.anim_rays = None
        self.anim_shape = None
        self.anim_origin = None
        self.anim_col = 0
        # station mode
        self.stations = None        # (S,3) origins
        self.station_idx = 0
        self.full_center = None
        self.full_radius = 1.0

        gui.Application.instance.initialize()
        self.window = gui.Application.instance.create_window(
            "LiDAR Sim PoC", 1300, 920)
        w = self.window
        em = w.theme.font_size

        # 3D viewport (fills everything right of the panel)
        self.view = gui.SceneWidget()
        self.view.scene = rendering.Open3DScene(w.renderer)
        self.view.scene.set_background([0.08, 0.08, 0.09, 1.0])
        w.add_child(self.view)

        # control panel
        self.panel = gui.Vert(0.25 * em, gui.Margins(em, em, em, em))

        self.panel.add_child(gui.Label("MODEL"))
        b_open = gui.Button("Upload model")
        b_open.set_on_clicked(self._on_open)
        self.panel.add_child(b_open)
        self.status = gui.Label("No model loaded")
        self.panel.add_child(self.status)
        self.chk_mesh = gui.Checkbox("Show model")
        self.chk_mesh.checked = True
        self.chk_mesh.set_on_checked(self._on_show_mesh)
        self.panel.add_child(self.chk_mesh)
        self.panel.add_fixed(0.5 * em)

        self.panel.add_child(gui.Label("COVERAGE"))
        self.chk_full = gui.Checkbox("Full coverage (orbit scan)")
        self.chk_full.checked = True
        self.panel.add_child(self.chk_full)
        self.s_stations = self._slider("Stations", 6, 80, 28, True)
        self.s_grid = self._slider("Grid per station", 32, 400, 180, True)
        self.panel.add_fixed(0.5 * em)

        self.panel.add_child(gui.Label("SINGLE SENSOR"))
        self.s_channels = self._slider("Channels (beams)", 4, 128, 32, True)
        self.s_hres = self._slider("Horizontal points", 90, 2048, 720, True)
        self.s_vmin = self._slider("Vert FOV min (deg)", -45, 0, -25)
        self.s_vmax = self._slider("Vert FOV max (deg)", 0, 45, 25)
        self.s_range = self._slider("Max range", 0.5, 100, 50)
        self.s_height = self._slider("Sensor offset (up)", -10, 10, 0)
        self.panel.add_fixed(0.5 * em)

        self.panel.add_child(gui.Label("REALISM"))
        self.s_noise = self._slider("Range noise (m)", 0.0, 0.2, 0.01)
        self.s_drop = self._slider("Ray-drop prob", 0.0, 0.9, 0.1)
        self.s_psize = self._slider("Point size", 1, 8, 2, True)
        self.s_psize.set_on_value_changed(self._on_point_size)
        self.panel.add_fixed(0.5 * em)

        self.chk_anim = gui.Checkbox("Animate (live build)")
        self.panel.add_child(self.chk_anim)
        b_scan = gui.Button("Ray cast")
        b_scan.set_on_clicked(self._on_scan)
        self.panel.add_child(b_scan)
        b_save = gui.Button("Download point cloud")
        b_save.set_on_clicked(self._on_save)
        self.panel.add_child(b_save)
        self.info = gui.Label("")
        self.panel.add_child(self.info)

        w.add_child(self.panel)
        w.set_on_layout(self._on_layout)
        w.set_on_tick_event(self._on_tick)

    # ---------- small helpers ----------
    def _slider(self, label, lo, hi, val, integer=False):
        self.panel.add_child(gui.Label(label))
        s = gui.Slider(gui.Slider.INT if integer else gui.Slider.DOUBLE)
        s.set_limits(lo, hi)
        if integer:
            s.int_value = int(val)
        else:
            s.double_value = float(val)
        self.panel.add_child(s)
        return s

    def _remove(self, name):
        if self.view.scene.has_geometry(name):
            self.view.scene.remove_geometry(name)

    def _on_layout(self, ctx):
        r = self.window.content_rect
        pw = 16 * ctx.theme.font_size
        self.panel.frame = gui.Rect(r.x, r.y, pw, r.height)
        self.view.frame = gui.Rect(r.x + pw, r.y, r.width - pw, r.height)
        # set the camera only once the viewport has a real size, otherwise
        # Filament rejects the projection ("Camera preconditions not met")
        if self._pending_bb is not None and self.view.frame.width > 0:
            self.view.setup_camera(60.0, self._pending_bb,
                                   self._pending_bb.get_center())
            self._pending_bb = None

    # ---------- model loading ----------
    def _on_open(self):
        dlg = gui.FileDialog(gui.FileDialog.OPEN, "Choose a mesh",
                             self.window.theme)
        for ext in MESH_EXTS:
            dlg.add_filter(ext, "Mesh " + ext)
        dlg.add_filter("", "All files")
        dlg.set_on_cancel(self.window.close_dialog)
        dlg.set_on_done(self._load_mesh)
        self.window.show_dialog(dlg)

    def _load_mesh(self, path):
        self.window.close_dialog()
        mesh = o3d.io.read_triangle_mesh(path)
        if mesh.is_empty() or len(mesh.triangles) == 0:
            self.status.text = "Not a triangle mesh"
            return
        mesh.compute_vertex_normals()
        self.mesh = mesh
        self.scene_rc = lidar.build_scene(mesh)
        self.last_points = None
        self.animating = False

        self.view.scene.clear_geometry()
        mat = rendering.MaterialRecord()
        mat.shader = "defaultLit"
        mat.base_color = [0.72, 0.72, 0.75, 1.0]
        self.view.scene.add_geometry("mesh", mesh, mat)
        self.view.scene.show_geometry("mesh", self.chk_mesh.checked)
        bb = mesh.get_axis_aligned_bounding_box()
        self.center = np.asarray(bb.get_center())
        self.diag = float(np.linalg.norm(bb.get_extent())) or 1.0
        # auto-scale the single-sensor knobs to whatever units this model uses
        self.s_range.set_limits(0.01 * self.diag, 3.0 * self.diag)
        self.s_range.double_value = 1.5 * self.diag
        self.s_height.set_limits(-self.diag, self.diag)
        self.s_height.double_value = 0.0
        self._pending_bb = bb       # camera set on next layout
        self.window.set_needs_layout()
        self.status.text = os.path.basename(path)
        self.info.text = f"{len(mesh.triangles):,} triangles"

    def _sensor_origin(self):
        # sit at the model centre; offset slider nudges it along the up axis
        o = self.center.copy()
        o[2] += self.s_height.double_value
        return o.tolist()

    # ---------- scanning ----------
    def _scan_rays(self, rays, max_range, normalize=True):
        pts, t, dirs, normals, valid = lidar.cast(
            self.scene_rc, rays, max_range)
        return lidar.add_realism(
            pts, t, dirs, normals, valid,
            self.s_noise.double_value, self.s_drop.double_value,
            self.rng, normalize=normalize)

    def _on_scan(self):
        if self.mesh is None:
            self.status.text = "Upload a model first"
            return
        self.animating = False
        self._remove("beam")
        self._remove("station")
        if self.chk_full.checked:
            self._scan_full()
        else:
            self._scan_single()

    # ---------- single spinning sensor ----------
    def _scan_single(self):
        origin = self._sensor_origin()
        rays, shape = lidar.make_rays(
            origin, self.s_channels.int_value, self.s_hres.int_value,
            self.s_vmin.double_value, self.s_vmax.double_value)
        self._draw_sensor(origin)

        if self.chk_anim.checked:
            self.anim_mode = "sweep"
            self.anim_rays, self.anim_shape, self.anim_origin = rays, shape, origin
            self.anim_col = 0
            self._acc_pts, self._acc_int = [], []
            self._remove("scan")
            self.animating = True
        else:
            pts, inten = self._scan_rays(rays, self.s_range.double_value)
            self.last_points, self.last_intensity = pts, inten
            self._show_points(pts, inten)
            self.info.text = (f"{len(pts):,} points" if len(pts)
                              else "0 points - raise Max range or widen FOV")

    # ---------- full coverage orbit scan ----------
    def _scan_full(self):
        center, radius = lidar.bounding_sphere(self.mesh)
        stations = self.s_stations.int_value
        self.full_center, self.full_radius = center, radius
        self.stations = lidar.station_origins(center, radius, stations)
        self._remove("sensor")

        if self.chk_anim.checked:
            self.anim_mode = "stations"
            self.station_idx = 0
            self._acc_pts, self._acc_int = [], []
            self._remove("scan")
            self.animating = True
        else:
            pts, inten = lidar.scan_full(
                self.scene_rc, self.mesh, stations, self.s_grid.int_value,
                self.s_noise.double_value, self.s_drop.double_value, self.rng)
            self.last_points, self.last_intensity = pts, inten
            self._show_points(pts, inten)
            self.info.text = f"{len(pts):,} points / {stations} stations"

    def _cast_station(self, origin):
        rays = lidar.make_station_rays(
            origin, self.full_center, self.full_radius, self.s_grid.int_value)
        rng_eff = lidar.coverage_range(self.full_center, self.full_radius)
        return self._scan_rays(rays, rng_eff, normalize=False)

    # ---------- tick (drives both animations) ----------
    def _on_tick(self):
        if not self.animating:
            return False
        if self.anim_mode == "sweep":
            return self._tick_sweep()
        return self._tick_stations()

    def _tick_sweep(self):
        ch, hres = self.anim_shape
        step = max(1, hres // 120)
        cols = list(range(self.anim_col, min(self.anim_col + step, hres)))
        idx = np.array([c * hres + col for col in cols for c in range(ch)],
                       dtype=np.int64)
        pts, inten = self._scan_rays(self.anim_rays[idx],
                                     self.s_range.double_value)
        if len(pts):
            self._acc_pts.append(pts)
            self._acc_int.append(inten)
        self._draw_beam(self.anim_origin, cols[-1])
        self._flush_accum()

        self.anim_col += step
        if self.anim_col >= hres:
            self._finish_anim("beam")
        return True

    def _tick_stations(self):
        origin = self.stations[self.station_idx]
        pts, inten = self._cast_station(origin)   # raw intensity
        if len(pts):
            self._acc_pts.append(pts)
            self._acc_int.append(inten)
        self._draw_station(origin)
        self._flush_accum(normalize=True)

        self.station_idx += 1
        self.info.text = f"station {self.station_idx}/{len(self.stations)}"
        if self.station_idx >= len(self.stations):
            self._finish_anim("station")
        return True

    def _flush_accum(self, normalize=False):
        if not self._acc_pts:
            return
        allp = np.concatenate(self._acc_pts)
        alli = np.concatenate(self._acc_int)
        if normalize:
            alli = lidar.normalize_intensity(alli)
        self.last_points, self.last_intensity = allp, alli
        self._show_points(allp, alli)

    def _finish_anim(self, marker):
        self.animating = False
        self._remove(marker)
        if self.last_intensity is not None:
            self.last_intensity = lidar.normalize_intensity(self.last_intensity)
            self._show_points(self.last_points, self.last_intensity)
        n = 0 if self.last_points is None else len(self.last_points)
        self.info.text = f"{n:,} points"

    # ---------- rendering ----------
    @staticmethod
    def _colormap(inten):
        # low -> blue, mid -> cyan, high -> yellow
        i = np.clip(inten, 0, 1)[:, None]
        low, mid, high = (np.array([0.10, 0.20, 0.80]),
                          np.array([0.10, 0.80, 0.80]),
                          np.array([1.00, 0.90, 0.20]))
        return np.where(i < 0.5, low + (mid - low) * (i / 0.5),
                        mid + (high - mid) * ((i - 0.5) / 0.5))

    def _show_points(self, pts, inten):
        self._remove("scan")
        if len(pts) == 0:
            return
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts)
        pc.colors = o3d.utility.Vector3dVector(self._colormap(inten))
        mat = rendering.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.point_size = float(self.s_psize.int_value)
        self.view.scene.add_geometry("scan", pc, mat)

    def _draw_sensor(self, origin):
        self._remove("sensor")
        r = max(1e-6, 0.012 * self.diag)
        s = o3d.geometry.TriangleMesh.create_cylinder(radius=r, height=2 * r)
        s.compute_vertex_normals()
        s.paint_uniform_color([1.0, 0.2, 0.1])
        s.translate(origin)
        mat = rendering.MaterialRecord()
        mat.shader = "defaultLit"
        self.view.scene.add_geometry("sensor", s, mat)

    def _draw_station(self, origin):
        self._remove("station")
        r = max(1e-6, 0.02 * self.diag)
        s = o3d.geometry.TriangleMesh.create_sphere(radius=r)
        s.compute_vertex_normals()
        s.paint_uniform_color([1.0, 0.3, 0.1])
        s.translate(origin)
        mat = rendering.MaterialRecord()
        mat.shader = "defaultLit"
        self.view.scene.add_geometry("station", s, mat)

    def _draw_beam(self, origin, col):
        self._remove("beam")
        az = 2.0 * np.pi * col / self.anim_shape[1]
        end = np.array(origin) + np.array([np.cos(az), np.sin(az), 0.0]) \
            * self.s_range.double_value
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector([origin, end.tolist()])
        ls.lines = o3d.utility.Vector2iVector([[0, 1]])
        ls.colors = o3d.utility.Vector3dVector([[1.0, 0.3, 0.1]])
        mat = rendering.MaterialRecord()
        mat.shader = "unlitLine"
        mat.line_width = 2.0
        self.view.scene.add_geometry("beam", ls, mat)

    def _on_point_size(self, _):
        if self.last_points is not None and len(self.last_points):
            self._show_points(self.last_points, self.last_intensity)

    def _on_show_mesh(self, show):
        if self.view.scene.has_geometry("mesh"):
            self.view.scene.show_geometry("mesh", show)

    # ---------- export ----------
    def _on_save(self):
        if self.last_points is None or len(self.last_points) == 0:
            self.status.text = "Nothing to save yet"
            return
        dlg = gui.FileDialog(gui.FileDialog.SAVE, "Save point cloud",
                             self.window.theme)
        dlg.add_filter(".ply", "Point cloud (.ply)")
        dlg.add_filter(".pcd", "Point cloud (.pcd)")
        dlg.set_on_cancel(self.window.close_dialog)
        dlg.set_on_done(self._save_pc)
        self.window.show_dialog(dlg)

    def _save_pc(self, path):
        self.window.close_dialog()
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(self.last_points)
        pc.colors = o3d.utility.Vector3dVector(
            self._colormap(self.last_intensity))
        o3d.io.write_point_cloud(path, pc)
        self.info.text = "Saved " + os.path.basename(path)


def main():
    App()
    gui.Application.instance.run()


if __name__ == "__main__":
    main()