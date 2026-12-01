"""D405 Mount Lab — single-window desktop app for choosing a camera mounting distance.

Live color / depth, a real-time 3D point cloud, tool-tip ROI metrics, trend plots,
snapshot logging and a per-distance comparison, all in one window.

    d405-live [--res 848|1280|640] [--out captures]
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import os
import sys
import time

import cv2
import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
import pyrealsense2 as rs
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .camera import describe, start_pipeline
from .metrics import (
    footprint_mm_per_px,
    min_z_mm,
    mount_label_warnings,
    points_per_cm2,
    roi_box,
    roi_metrics,
    theoretical_noise_mm,
)
from .viz import colorize

APP_NAME = "D405 Mount Lab"
ACCENT = "#257de0"          # series 1 (blue)
ACCENT_2 = "#f47230"        # series 2 (orange)
GOOD, WARN = "#2fbf71", "#f2a600"
ROI_COLOR = "#39d98a"
BG, PANEL, BORDER, MUTED, TEXT = "#16181d", "#1d2027", "#2c313a", "#8b93a3", "#e3e6ec"
CSV_FIELDS = ["time", "mount_mm", "roi_z_mm", "fill_pct", "temp_std_mm", "plane_rms_mm", "tilt_deg", "pts_per_cm2",
              "mm_per_px", "theory_noise_mm", "roi_mm", "roi_u", "roi_v", "filter", "res"]
RESOLUTIONS = [("848 × 480", 848), ("1280 × 720", 1280), ("640 × 480", 640)]


# --------------------------------------------------------------------------- I/O helpers
def write_ply(path: str, xyz_m: np.ndarray, rgb: np.ndarray | None) -> None:
    """Binary little-endian PLY (x, y, z in metres, optional uchar RGB)."""
    n = len(xyz_m)
    props = "property float x\nproperty float y\nproperty float z\n"
    dtype = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if rgb is not None:
        props += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        dtype += [("r", "u1"), ("g", "u1"), ("b", "u1")]
    rec = np.empty(n, dtype=dtype)
    rec["x"], rec["y"], rec["z"] = xyz_m[:, 0], xyz_m[:, 1], xyz_m[:, 2]
    if rgb is not None:
        rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n{props}end_header\n".encode())
        f.write(rec.tobytes())


def write_png(path: str, bgr: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", bgr)  # imencode+tofile also works for non-ASCII paths on Windows
    if ok:
        buf.tofile(path)


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def read_rows(csv_path: str) -> list[dict]:
    with open(csv_path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- camera thread
class Settings:
    """Values the UI writes and the camera thread reads (plain attributes, GIL-atomic)."""

    def __init__(self):
        self.roi_c: tuple[int, int] | None = None
        self.roi_mm = 20.0
        self.win = 10
        self.use_filter = False
        self.near, self.far = 50.0, 300.0
        self.deci = 2
        self.snapshot_req: dict | None = None


class CameraWorker(QtCore.QThread):
    opened = QtCore.Signal(dict)
    failed = QtCore.Signal(str)
    frame = QtCore.Signal(dict)
    snapshot = QtCore.Signal(dict)

    def __init__(self, res: int, settings: Settings):
        super().__init__()
        self.res, self.s, self._running = res, settings, True

    def stop(self):
        self._running = False

    def run(self):
        try:
            pipe, prof, has_color, w, h, fps = start_pipeline(self.res)
        except (RuntimeError, SystemExit) as e:
            self.failed.emit(str(e) or "카메라를 시작할 수 없습니다.")
            return
        try:
            self._loop(pipe, prof, has_color, w, h, fps)
        except Exception as e:  # keep the UI alive and tell the user
            self.failed.emit(f"스트리밍 오류: {e}")
        finally:
            pipe.stop()

    def _loop(self, pipe, prof, has_color, w, h, fps):
        cam = describe(prof)
        intr, scale, base = cam["intr"], cam["depth_scale_mm"], cam["baseline_mm"]
        self.opened.emit(dict(name=cam["name"], usb=cam["usb"], fw=cam["firmware"], serial=cam["serial"],
                              w=w, h=h, fps=fps, color=has_color, fx=intr.fx, baseline=base,
                              min_z=min_z_mm(intr.fx, base)))
        # saved next to each session so .ply points can be projected back to pixels later
        self._cam_meta = dict(width=w, height=h, fx=intr.fx, fy=intr.fy, ppx=intr.ppx, ppy=intr.ppy,
                              distortion=str(intr.model), coeffs=list(intr.coeffs), baseline_mm=base,
                              depth_scale_mm=scale, firmware=cam["firmware"], frame="depth (color aligned to depth)")
        align = rs.align(rs.stream.depth) if has_color else None
        spatial, temporal = rs.spatial_filter(), rs.temporal_filter()
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        rx, ry = (uu - intr.ppx) / intr.fx, (vv - intr.ppy) / intr.fy
        buf = collections.deque(maxlen=60)
        last_filter, t_prev, fps_live = None, time.perf_counter(), float(fps)

        while self._running:
            try:
                fs = pipe.wait_for_frames(1500)
            except RuntimeError:
                continue
            s = self.s
            if s.use_filter != last_filter:
                buf.clear()
                last_filter = s.use_filter
            raw_cf = fs.get_color_frame() if has_color else None  # un-aligned: no depth holes, for display
            rgb_view = np.asanyarray(raw_cf.get_data()).copy() if raw_cf else None
            if align:
                fs = align.process(fs)
            df = fs.get_depth_frame()
            if s.use_filter:
                df = temporal.process(spatial.process(df)).as_depth_frame()
            cf = fs.get_color_frame() if has_color else None
            depth = np.asanyarray(df.get_data()).astype(np.float32) * scale
            rgb = np.asanyarray(cf.get_data()).copy() if cf is not None else None  # aligned: colors the cloud
            buf.append(depth)
            now = time.perf_counter()
            fps_live = 0.85 * fps_live + 0.15 / max(now - t_prev, 1e-3)
            t_prev = now

            # ROI of fixed physical size around the tool tip
            cu, cv_ = s.roi_c or (int(intr.ppx), int(intr.ppy))
            cu, cv_ = int(np.clip(cu, 0, w - 1)), int(np.clip(cv_, 0, h - 1))
            patch = depth[max(cv_ - 3, 0):cv_ + 4, max(cu - 3, 0):cu + 4]
            zc = float(np.median(patch[patch > 0])) if (patch > 0).any() else 150.0
            box = roi_box(intr, (cu, cv_), zc, s.roi_mm, w, h)
            x0, y0, x1, y1 = box
            frames = list(buf)[-max(2, s.win):]
            m = roi_metrics(np.stack([b[y0:y1, x0:x1] for b in frames]), x0, y0, intr)
            zref = m.z_mm if np.isfinite(m.z_mm) else zc
            mm_px = float(footprint_mm_per_px(zref, intr.fx))

            # 3D: display frame x = right, y = forward (optical axis), z = up
            sel = (depth > s.near) & (depth < s.far)
            if s.deci > 1:
                keep = np.zeros_like(sel)
                keep[::s.deci, ::s.deci] = True
                sel &= keep
            z = depth[sel]
            pts = np.c_[rx[sel] * z, z, -ry[sel] * z].astype(np.float32)
            dvis = colorize(depth, s.near, s.far)[:, :, ::-1]  # BGR → RGB
            cols = (rgb[sel] if rgb is not None else dvis[sel]).astype(np.float32) / 255.0
            roi_mask = np.zeros((h, w), bool)
            roi_mask[y0:y1, x0:x1] = True
            in_roi = roi_mask[sel]
            cols[in_roi] = cols[in_roi] * 0.3 + np.array([0.22, 0.85, 0.54], np.float32) * 0.7
            cols4 = np.c_[cols, np.ones(len(cols), np.float32)]

            payload = dict(
                rgb=rgb_view, depth_vis=np.ascontiguousarray(dvis), box=box, center=(cu, cv_), m=m.as_dict(),
                z=m.z_mm, mm_px=mm_px, density=points_per_cm2(m.n_valid, box, zref, intr),
                theory=float(theoretical_noise_mm(zref, intr.fx, base)),
                fov=(w * mm_px, h * zref / intr.fy), frame_fill=float((depth > 0).mean() * 100),
                fps=fps_live, pts=pts, cols=cols4, w=w, h=h, filter=s.use_filter,
            )
            req, s.snapshot_req = s.snapshot_req, None
            if req is not None:
                self._save_snapshot(req, payload, depth, rgb, rx, ry, s)
            self.frame.emit(payload)

    def _save_snapshot(self, req, p, depth, rgb, rx, ry, s):
        os.makedirs(req["dir"], exist_ok=True)
        meta_path = os.path.join(req["dir"], "camera.json")
        if not os.path.exists(meta_path):
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(self._cam_meta, f, indent=2)
        m, (x0, y0, x1, y1) = p["m"], p["box"]
        row = dict(time=dt.datetime.now().strftime("%H:%M:%S"), mount_mm=req["mount"], roi_z_mm=round(p["z"], 1),
                   fill_pct=round(m["fill_pct"], 1), temp_std_mm=round(m["temporal_std_mm"], 3),
                   plane_rms_mm=round(m["plane_rms_mm"], 3), tilt_deg=round(m["tilt_deg"], 1),
                   pts_per_cm2=round(p["density"]), mm_per_px=round(p["mm_px"], 3),
                   theory_noise_mm=round(p["theory"], 3), roi_mm=s.roi_mm, roi_u=p["center"][0],
                   roi_v=p["center"][1], filter=int(p["filter"]), res=f"{p['w']}x{p['h']}")
        new = not os.path.exists(req["csv"])
        with open(req["csv"], "a", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if new:
                wr.writeheader()
            wr.writerow(row)
        base = os.path.join(req["dir"], f"mount{int(req['mount']):03d}_{req['idx']:02d}")
        sel = (depth > s.near) & (depth < s.far)  # full resolution, camera frame, metres
        z = depth[sel] / 1000.0
        write_ply(base + ".ply", np.c_[rx[sel] * z, ry[sel] * z, z], rgb[sel] if rgb is not None else None)
        dbgr = np.ascontiguousarray(p["depth_vis"][:, :, ::-1])
        view = p["rgb"]
        img = np.hstack([cv2.cvtColor(view, cv2.COLOR_RGB2BGR), dbgr]) if view is not None else dbgr.copy()
        for off in ([0, p["w"]] if view is not None else [0]):
            cv2.rectangle(img, (x0 + off, y0), (x1 + off, y1), (138, 217, 57), 2)
        write_png(base + ".png", img)
        row["files"] = base
        self.snapshot.emit(row)


# --------------------------------------------------------------------------- widgets
class ImageView(QtWidgets.QWidget):
    """Aspect-preserving image with ROI overlay. Left-click → ROI centre, right-click → reset."""

    clicked = QtCore.Signal(int, int)
    reset = QtCore.Signal()

    def __init__(self, title: str):
        super().__init__()
        self.title, self._img, self._box, self._center = title, None, None, None
        self._target, self._wh = QtCore.QRectF(), (1, 1)
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setCursor(Qt.CrossCursor)

    def set_frame(self, rgb: np.ndarray, box, center):
        h, w = rgb.shape[:2]
        self._img = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
        self._box, self._center, self._wh = box, center, (w, h)
        self.update()

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QtGui.QColor("#0f1115"))
        if self._img is None:
            p.setPen(QtGui.QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, "카메라 대기 중…")
            return
        w, h = self._wh
        sc = min(self.width() / w, self.height() / h)
        tw, th = w * sc, h * sc
        self._target = QtCore.QRectF((self.width() - tw) / 2, (self.height() - th) / 2, tw, th)
        p.drawImage(self._target, self._img)
        tx, ty = self._target.x(), self._target.y()
        if self._box:
            x0, y0, x1, y1 = self._box
            p.setPen(QtGui.QPen(QtGui.QColor(ROI_COLOR), 2))
            p.drawRect(QtCore.QRectF(tx + x0 * sc, ty + y0 * sc, (x1 - x0) * sc, (y1 - y0) * sc))
            cu, cv_ = self._center
            cx, cy = tx + (cu + 0.5) * sc, ty + (cv_ + 0.5) * sc
            p.setPen(QtGui.QPen(QtGui.QColor(ROI_COLOR), 1))
            p.drawLine(QtCore.QPointF(cx - 8, cy), QtCore.QPointF(cx + 8, cy))
            p.drawLine(QtCore.QPointF(cx, cy - 8), QtCore.QPointF(cx, cy + 8))
        p.fillRect(QtCore.QRectF(tx + 8, ty + 8, 74, 22), QtGui.QColor(0, 0, 0, 150))
        p.setPen(QtGui.QColor(TEXT))
        p.drawText(QtCore.QRectF(tx + 8, ty + 8, 74, 22), Qt.AlignCenter, self.title)

    def mousePressEvent(self, e):
        if self._img is None or not self._target.contains(e.position()):
            return
        if e.button() == Qt.RightButton:
            self.reset.emit()
            return
        sc = self._target.width() / self._wh[0]
        u = int((e.position().x() - self._target.x()) / sc)
        v = int((e.position().y() - self._target.y()) / sc)
        self.clicked.emit(u, v)


class MetricGrid(QtWidgets.QWidget):
    def __init__(self, items):
        super().__init__()
        lay = QtWidgets.QGridLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setHorizontalSpacing(10)
        lay.setVerticalSpacing(4)
        self.values = {}
        for i, (key, name) in enumerate(items):
            n = QtWidgets.QLabel(name)
            n.setObjectName("metricName")
            v = QtWidgets.QLabel("—")
            v.setObjectName("metricValue")
            v.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            lay.addWidget(n, i, 0)
            lay.addWidget(v, i, 1)
            self.values[key] = v

    def set(self, key, text):
        self.values[key].setText(text)


def _plot(title, ylabel, xlabel=None):
    pw = pg.PlotWidget()
    pw.setTitle(f"<span style='color:{TEXT};font-size:10pt;font-weight:600'>{title}</span>")
    pw.setLabel("left", ylabel)
    if xlabel:
        pw.setLabel("bottom", xlabel)
    pw.showGrid(x=True, y=True, alpha=0.15)
    pw.setMenuEnabled(False)
    for ax in ("left", "bottom"):
        pw.getAxis(ax).enableAutoSIPrefix(False)
    return pw


def _goal_line(pw, y):
    line = pg.InfiniteLine(pos=y, angle=0, pen=pg.mkPen(MUTED, width=1, style=Qt.DashLine))
    pw.addItem(line)
    return line


class _WheelGuard(QtCore.QObject):
    """Spin boxes / combos ignore the mouse wheel unless focused, so scrolling the panel never edits values."""

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Wheel and not obj.hasFocus():
            ev.ignore()
            return True
        return False


_WHEEL_GUARD = None


def _guard(w):
    global _WHEEL_GUARD
    if _WHEEL_GUARD is None:
        _WHEEL_GUARD = _WheelGuard()
    w.setFocusPolicy(Qt.StrongFocus)
    w.installEventFilter(_WHEEL_GUARD)
    return w


def _rgba(hex_color: str, alpha: float) -> str:
    c = QtGui.QColor(hex_color)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {int(alpha * 255)})"


def _spin(lo, hi, val, step, decimals=0, suffix=""):
    sp = _guard(QtWidgets.QDoubleSpinBox() if decimals else QtWidgets.QSpinBox())
    if decimals:
        sp.setDecimals(decimals)
    sp.setRange(lo, hi)
    sp.setSingleStep(step)
    sp.setValue(val)
    if suffix:
        sp.setSuffix(suffix)
    sp.setKeyboardTracking(False)
    return sp


# --------------------------------------------------------------------------- main window
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, res: int, out_root: str):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1680, 980)
        self.s, self.res, self.out_root = Settings(), res, os.path.abspath(out_root)
        self.worker: CameraWorker | None = None
        self.session_dir: str | None = None
        self.rows: list[dict] = []
        self.hist = collections.deque(maxlen=600)
        self.t0 = time.perf_counter()
        self._last_payload = None
        self._build()
        self._shortcuts()
        self.start_camera()

    # ---------- layout
    def _build(self):
        self.color_view, self.depth_view = ImageView("COLOR"), ImageView("DEPTH")
        for v in (self.color_view, self.depth_view):
            v.clicked.connect(self._set_roi)
            v.reset.connect(lambda: self._set_roi(None, None))
        left = QtWidgets.QSplitter(Qt.Vertical)
        left.addWidget(self.color_view)
        left.addWidget(self.depth_view)

        self.gl = gl.GLViewWidget()
        self.gl.setBackgroundColor(QtGui.QColor("#101216"))
        self.scatter = gl.GLScatterPlotItem(pos=np.zeros((1, 3), np.float32), size=2.0, pxMode=True)
        self.scatter.setGLOptions("opaque")
        self.gl.addItem(self.scatter)
        grid = gl.GLGridItem()
        grid.setSize(400, 400)
        grid.setSpacing(20, 20)
        grid.translate(0, 200, -120)
        grid.setColor((255, 255, 255, 25))
        self.gl.addItem(grid)
        axis = gl.GLAxisItem()
        axis.setSize(30, 30, 30)
        self.gl.addItem(axis)
        self._reset_view()
        gl_box = QtWidgets.QWidget()
        gl_lay = QtWidgets.QVBoxLayout(gl_box)
        gl_lay.setContentsMargins(0, 0, 0, 0)
        gl_lay.setSpacing(0)
        hint = QtWidgets.QLabel("  3D 점군 · 왼쪽 드래그 회전 · 휠 줌 · 가운데 드래그 이동"
                                " · ROI 점은 초록색 · 원점 축 = 카메라 (30 mm)")
        hint.setObjectName("hint")
        hint.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        gl_lay.addWidget(hint)
        gl_lay.addWidget(self.gl, 1)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._trend_tab(), "실시간 추이")
        self.tabs.addTab(self._compare_tab(), "거리별 비교")
        self.tabs.addTab(self._table_tab(), "스냅샷 기록")

        center = QtWidgets.QSplitter(Qt.Vertical)
        center.addWidget(gl_box)
        center.addWidget(self.tabs)
        center.setSizes([620, 330])

        main = QtWidgets.QSplitter(Qt.Horizontal)
        main.addWidget(left)
        main.addWidget(center)
        main.setSizes([560, 800])

        root = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(root)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(main, 1)
        lay.addWidget(self._side_panel())
        self.setCentralWidget(root)
        self.statusBar().showMessage("준비")

    def _side_panel(self):
        panel = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(panel)
        v.setContentsMargins(4, 0, 4, 0)
        v.setSpacing(8)

        # camera
        g = QtWidgets.QGroupBox("카메라")
        f = QtWidgets.QFormLayout(g)
        self.cam_label = QtWidgets.QLabel("연결 중…")
        self.cam_label.setWordWrap(True)
        self.cam_label.setObjectName("camLabel")
        self.cam_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.res_combo = _guard(QtWidgets.QComboBox())
        for name, r in RESOLUTIONS:
            self.res_combo.addItem(name, r)
        self.res_combo.setCurrentIndex([r for _, r in RESOLUTIONS].index(self.res))
        self.res_combo.currentIndexChanged.connect(lambda: self.start_camera(self.res_combo.currentData()))
        btn = QtWidgets.QPushButton("다시 연결")
        btn.clicked.connect(lambda: self.start_camera())
        f.addRow(self.cam_label)
        f.addRow("해상도", self.res_combo)
        f.addRow(btn)
        v.addWidget(g)

        # measurement setup
        g = QtWidgets.QGroupBox("측정 조건")
        f = QtWidgets.QFormLayout(g)
        self.mount_spin = _spin(50, 400, 150, 5, suffix=" mm")
        self.mount_spin.setToolTip("카메라 → 툴 끝 거리 (스냅샷에 기록되는 라벨)")
        self.roi_spin = _spin(5, 80, 20, 5, suffix=" mm")
        self.roi_spin.valueChanged.connect(lambda x: setattr(self.s, "roi_mm", float(x)))
        self.win_spin = _spin(2, 60, 10, 1, suffix=" 프레임")
        self.win_spin.valueChanged.connect(lambda x: setattr(self.s, "win", int(x)))
        self.filter_chk = QtWidgets.QCheckBox("후처리 필터 (spatial + temporal)")
        self.filter_chk.toggled.connect(lambda b: setattr(self.s, "use_filter", b))
        f.addRow("장착 거리", self.mount_spin)
        f.addRow("ROI 크기", self.roi_spin)
        f.addRow("시간 창", self.win_spin)
        f.addRow(self.filter_chk)
        tip = QtWidgets.QLabel("영상에서 <b>툴 끝을 클릭</b> → ROI · 우클릭 = 중앙")
        tip.setObjectName("hint")
        f.addRow(tip)
        self.label_warn = QtWidgets.QLabel("")
        self.label_warn.setObjectName("warn")
        self.label_warn.setVisible(False)
        f.addRow(self.label_warn)
        v.addWidget(g)

        # live metrics
        g = QtWidgets.QGroupBox("실시간 지표 (ROI)")
        gl_ = QtWidgets.QVBoxLayout(g)
        self.badge = QtWidgets.QLabel("—")
        self.badge.setObjectName("badge")
        self.badge.setAlignment(Qt.AlignCenter)
        gl_.addWidget(self.badge)
        self.metrics = MetricGrid([
            ("z", "ROI 거리 Z"), ("fill", "Fill"), ("tstd", "시간 노이즈"), ("rms", "평면 RMS"),
            ("tilt", "기울기"), ("dens", "점 밀도"), ("mmpx", "해상도"), ("theory", "이론 노이즈"),
            ("fov", "시야 @Z"), ("ffill", "전체 Fill"), ("fps", "FPS"),
        ])
        gl_.addWidget(self.metrics)
        v.addWidget(g)

        # thresholds
        g = QtWidgets.QGroupBox("판정 기준")
        f = QtWidgets.QFormLayout(g)
        self.goal_fill = _spin(50, 100, 95, 1, decimals=1, suffix=" %")
        self.goal_tstd = _spin(0.05, 5, 0.5, 0.05, decimals=2, suffix=" mm")
        self.goal_fill.valueChanged.connect(self._update_goals)
        self.goal_tstd.valueChanged.connect(self._update_goals)
        f.addRow("Fill ≥", self.goal_fill)
        f.addRow("시간 노이즈 <", self.goal_tstd)
        v.addWidget(g)

        # 3D display
        g = QtWidgets.QGroupBox("3D 표시")
        f = QtWidgets.QFormLayout(g)
        self.near_spin = _spin(0, 1000, 50, 10, suffix=" mm")
        self.far_spin = _spin(20, 2000, 300, 10, suffix=" mm")
        self.near_spin.valueChanged.connect(lambda x: setattr(self.s, "near", float(x)))
        self.far_spin.valueChanged.connect(lambda x: setattr(self.s, "far", float(x)))
        self.deci_combo = _guard(QtWidgets.QComboBox())
        for name, d in [("전체 점", 1), ("1/2 (권장)", 2), ("1/4", 4)]:
            self.deci_combo.addItem(name, d)
        self.deci_combo.setCurrentIndex(1)
        self.deci_combo.currentIndexChanged.connect(lambda: setattr(self.s, "deci", self.deci_combo.currentData()))
        self.psize = _spin(1, 8, 2, 1, suffix=" px")
        self.psize.valueChanged.connect(lambda x: self.scatter.setData(size=float(x)))
        reset = QtWidgets.QPushButton("시점 초기화  (R)")
        reset.clicked.connect(self._reset_view)
        rng = QtWidgets.QHBoxLayout()
        rng.addWidget(self.near_spin)
        rng.addWidget(QtWidgets.QLabel("–"))
        rng.addWidget(self.far_spin)
        f.addRow("표시 범위", rng)
        f.addRow("솎아내기", self.deci_combo)
        f.addRow("점 크기", self.psize)
        f.addRow(reset)
        v.addWidget(g)

        # actions
        self.snap_btn = QtWidgets.QPushButton("스냅샷 저장   (Space)")
        self.snap_btn.setObjectName("primary")
        self.snap_btn.clicked.connect(self.take_snapshot)
        v.addWidget(self.snap_btn)
        row = QtWidgets.QGridLayout()
        for i, (text, fn) in enumerate([("리포트 저장", self.export_report), ("폴더 열기", self.open_folder),
                                        ("CSV 불러오기", self.load_csv), ("새 세션", self.new_session)]):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b, i // 2, i % 2)
        v.addLayout(row)
        self.session_label = QtWidgets.QLabel("세션: (첫 스냅샷 때 생성)")
        self.session_label.setObjectName("hint")
        self.session_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.session_label.setWordWrap(True)
        v.addWidget(self.session_label)
        v.addStretch(1)

        for lbl in panel.findChildren(QtWidgets.QLabel):
            lbl.setWordWrap(True)
        for w in panel.findChildren(QtWidgets.QAbstractSpinBox) + panel.findChildren(QtWidgets.QComboBox):
            w.setMinimumWidth(0)
            w.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(380)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        return scroll

    def _trend_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        self.p_fill = _plot("Fill", "%", "시간 [s]")
        self.p_fill.setYRange(0, 102)
        self.p_tstd = _plot("시간 노이즈", "mm", "시간 [s]")
        self.c_fill = self.p_fill.plot(pen=pg.mkPen(ACCENT, width=2))
        self.c_tstd = self.p_tstd.plot(pen=pg.mkPen(ACCENT, width=2))
        self.gl_fill_t = _goal_line(self.p_fill, 95)
        self.gl_tstd_t = _goal_line(self.p_tstd, 0.5)
        lay.addWidget(self.p_fill)
        lay.addWidget(self.p_tstd)
        return w

    def _compare_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        xl = "장착 거리 [mm]"
        self.cmp = {}
        for key, title, unit in [("fill_pct", "Fill", "%"), ("temp_std_mm", "시간 노이즈", "mm"),
                                 ("pts_per_cm2", "점 밀도", "pts/cm²")]:
            pw = _plot(title, unit, xl)
            raw = pg.ScatterPlotItem(size=7, pen=None, brush=pg.mkBrush(37, 125, 224, 90))
            mean = pw.plot(pen=pg.mkPen(ACCENT, width=2), symbol="o", symbolSize=9,
                           symbolBrush=ACCENT, symbolPen=pg.mkPen(PANEL, width=2))
            pw.addItem(raw)
            self.cmp[key] = (pw, raw, mean)
            lay.addWidget(pw)
        self.gl_fill_c = _goal_line(self.cmp["fill_pct"][0], 95)
        self.gl_tstd_c = _goal_line(self.cmp["temp_std_mm"][0], 0.5)
        self.cmp["fill_pct"][0].setYRange(0, 102)
        return w

    def _table_tab(self):
        self.table = QtWidgets.QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(["시각", "장착 [mm]", "Z [mm]", "Fill %", "시간노이즈 [mm]",
                                              "평면RMS [mm]", "밀도 [pts/cm²]", "mm/px", "필터"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        return self.table

    def _shortcuts(self):
        self._shortcut_list = []
        for key, fn in [(Qt.Key_Space, self.take_snapshot), (Qt.Key_R, self._reset_view),
                        (Qt.Key_F, self.filter_chk.toggle)]:
            sc = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            sc.setContext(Qt.ApplicationShortcut)
            sc.activated.connect(fn)
            self._shortcut_list.append(sc)

    # ---------- camera
    def start_camera(self, res: int | None = None):
        if res is not None:
            self.res = res
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)
        self.cam_label.setText("연결 중…")
        self.s.roi_c = None
        self.worker = CameraWorker(self.res, self.s)
        self.worker.opened.connect(self._on_opened)
        self.worker.failed.connect(self._on_failed)
        self.worker.frame.connect(self._on_frame)
        self.worker.snapshot.connect(self._on_snapshot)
        self.worker.start()

    def _on_opened(self, info):
        usb_warn = "" if not info["usb"].startswith("2") else \
            f"<br><span style='color:{WARN}'>⚠ USB {info['usb']} — USB 3 포트 권장 (fps 제한)</span>"
        self.cam_label.setText(
            f"<b>{info['name']}</b> · FW {info['fw']}<br>"
            f"{info['w']}×{info['h']} @ {info['fps']} fps · USB {info['usb']}<br>"
            f"baseline {info['baseline']:.1f} mm · 최소거리 ≈ {info['min_z']:.0f} mm{usb_warn}")
        self.statusBar().showMessage(f"{info['name']} 연결됨 (S/N {info['serial']})", 5000)

    def _on_failed(self, msg):
        self.cam_label.setText(f"<span style='color:{WARN}'>⚠ {msg}</span><br>USB 연결 확인 후 '다시 연결'")
        self.statusBar().showMessage(msg)

    def _set_roi(self, u, v):
        self.s.roi_c = None if u is None else (u, v)

    def _reset_view(self):
        self.gl.setCameraPosition(distance=420, elevation=18, azimuth=-112)
        self.gl.opts["center"] = pg.Vector(0, 170, 0)
        self.gl.update()

    # ---------- per-frame update
    def _on_frame(self, p):
        self._last_payload = p
        if p["rgb"] is not None:
            self.color_view.set_frame(p["rgb"], p["box"], p["center"])
        self.depth_view.set_frame(p["depth_vis"], p["box"], p["center"])
        if len(p["pts"]):
            self.scatter.setData(pos=p["pts"], color=p["cols"])
            self.scatter.setVisible(True)
        else:
            self.scatter.setVisible(False)

        m = p["m"]
        fill, tstd = m["fill_pct"], m["temporal_std_mm"]
        good = fill >= self.goal_fill.value() and np.isfinite(tstd) and tstd < self.goal_tstd.value()
        self.badge.setText("✓  기준 충족" if good else "✗  기준 미달")
        col = GOOD if good else WARN
        self.badge.setStyleSheet(f"background:{_rgba(col, 0.14)}; color:{col}; border:1px solid {col};")

        def fmt(x, spec, unit=""):
            return "—" if x is None or not np.isfinite(x) else f"{x:{spec}}{unit}"

        g = self.metrics
        g.set("z", fmt(p["z"], ".1f", " mm"))
        g.set("fill", f"{fill:.1f} %  (현재 {m['cur_fill_pct']:.0f} %)")
        g.set("tstd", fmt(tstd, ".3f", " mm"))
        g.set("rms", fmt(m["plane_rms_mm"], ".3f", " mm"))
        g.set("tilt", fmt(m["tilt_deg"], ".1f", "°"))
        g.set("dens", f"{p['density']:.0f} pts/cm²")
        g.set("mmpx", f"{p['mm_px']:.3f} mm/px")
        g.set("theory", f"{p['theory']:.3f} mm")
        g.set("fov", f"{p['fov'][0]:.0f} × {p['fov'][1]:.0f} mm")
        g.set("ffill", f"{p['frame_fill']:.0f} %")
        g.set("fps", f"{p['fps']:.1f}")
        self._show_label_warning(self._label_warnings(p["z"]))

        self.hist.append((time.perf_counter() - self.t0, fill, tstd))
        h = np.array(self.hist, dtype=np.float64)
        self.c_fill.setData(h[:, 0], h[:, 1])
        self.c_tstd.setData(h[:, 0], np.nan_to_num(h[:, 2], nan=0.0))

    def _update_goals(self):
        for line in (self.gl_fill_t, self.gl_fill_c):
            line.setValue(self.goal_fill.value())
        for line in (self.gl_tstd_t, self.gl_tstd_c):
            line.setValue(self.goal_tstd.value())

    # ---------- snapshots & session
    def _ensure_session(self):
        if self.session_dir is None:
            self.session_dir = os.path.join(self.out_root, "session_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
            self._show_session()
        return self.session_dir

    def _show_session(self, extra=""):
        # folder name only: a long unbreakable path would widen the side panel
        self.session_label.setText(f"세션: {os.path.basename(self.session_dir)}{extra}")
        self.session_label.setToolTip(self.session_dir)

    @property
    def csv_path(self):
        return os.path.join(self._ensure_session(), "snapshots.csv")

    def _label_warnings(self, roi_z):
        prev = [(_num(r["mount_mm"]), _num(r["roi_z_mm"])) for r in self.rows]
        return mount_label_warnings(self.mount_spin.value(), roi_z, prev)

    def _show_label_warning(self, warns):
        text = "\n".join("⚠ " + w for w in warns)
        if text != self.label_warn.text():  # avoid relayout every frame
            self.label_warn.setText(text)
            self.label_warn.setVisible(bool(warns))

    def _confirm_label(self) -> bool:
        warns = self._label_warnings(self._last_payload["z"])
        if not warns:
            return True
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Warning)
        box.setWindowTitle("장착 거리 확인")
        box.setText(f"장착 거리 {self.mount_spin.value()} mm로 저장할까요?")
        box.setInformativeText("\n\n".join(warns))
        save = box.addButton("그대로 저장", QtWidgets.QMessageBox.AcceptRole)
        cancel = box.addButton("취소 (거리 수정)", QtWidgets.QMessageBox.RejectRole)
        box.setDefaultButton(cancel)  # Space / Enter cancel: a mislabelled row is worse than a retake
        for sc in self._shortcut_list:  # let Space reach the dialog's buttons
            sc.setEnabled(False)
        try:
            box.exec()
        finally:
            for sc in self._shortcut_list:
                sc.setEnabled(True)
        return box.clickedButton() is save

    def take_snapshot(self):
        if self._last_payload is None:
            self.statusBar().showMessage("아직 프레임이 없습니다.", 3000)
            return
        if not self._confirm_label():
            self.statusBar().showMessage("스냅샷 취소: 장착 거리 값을 확인하세요.", 5000)
            self.mount_spin.setFocus()
            self.mount_spin.selectAll()
            return
        self.s.snapshot_req = dict(dir=self._ensure_session(), csv=self.csv_path, idx=len(self.rows) + 1,
                                   mount=float(self.mount_spin.value()))
        self.snap_btn.setEnabled(False)
        QtCore.QTimer.singleShot(400, lambda: self.snap_btn.setEnabled(True))

    def _on_snapshot(self, row):
        self._add_row(row)
        self._refresh_compare()
        self.tabs.setCurrentIndex(1)
        self.statusBar().showMessage(f"스냅샷 저장: {os.path.basename(row['files'])}.ply / .png", 6000)

    def _add_row(self, row):
        self.rows.append(row)
        r = self.table.rowCount()
        self.table.insertRow(r)
        vals = [row.get("time", ""), row["mount_mm"], row["roi_z_mm"], row["fill_pct"], row["temp_std_mm"],
                row["plane_rms_mm"], row["pts_per_cm2"], row["mm_per_px"], "ON" if int(row["filter"]) else "off"]
        for c, val in enumerate(vals):
            it = QtWidgets.QTableWidgetItem(str(val))
            it.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(r, c, it)
        self.table.scrollToBottom()

    def _refresh_compare(self):
        if not self.rows:
            for _, raw, mean in self.cmp.values():
                raw.setData([], [])
                mean.setData([], [])
            return
        mounts = np.array([float(r["mount_mm"]) for r in self.rows])
        for key, (_, raw, mean) in self.cmp.items():
            vals = np.array([_num(r.get(key)) for r in self.rows])
            ok = np.isfinite(vals)
            raw.setData(mounts[ok], vals[ok])
            xs = np.unique(mounts[ok])
            mean.setData(xs, [vals[ok][mounts[ok] == x].mean() for x in xs])

    def new_session(self):
        self.session_dir, self.rows = None, []
        self.table.setRowCount(0)
        self._refresh_compare()
        self.session_label.setText("세션: (첫 스냅샷 때 생성)")

    def load_csv(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "스냅샷 CSV 불러오기", self.out_root, "CSV (*.csv)")
        if not path:
            return
        self.new_session()
        self.session_dir = os.path.dirname(path)
        self._show_session(" (이어서 기록)")
        for row in read_rows(path):
            if "mount_mm" in row:
                self._add_row(row)
        self._refresh_compare()
        self.tabs.setCurrentIndex(1)

    def open_folder(self):
        d = self.session_dir or self.out_root
        os.makedirs(d, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(d))

    def export_report(self):
        if not self.rows or self.session_dir is None or not os.path.exists(self.csv_path):
            self.statusBar().showMessage("스냅샷이 없습니다. 먼저 장착 거리별로 저장하세요.", 4000)
            return
        from .analyze import plot_results

        out, note = os.path.join(self.session_dir, "report.png"), ""
        try:
            plot_results([self.csv_path], out)
        except OSError:
            # usually an image viewer still holds the previous report.png open (Windows file lock)
            out = os.path.join(self.session_dir, f"report_{dt.datetime.now():%H%M%S}.png")
            try:
                plot_results([self.csv_path], out)
            except Exception as e:  # noqa: BLE001 - tell the user instead of failing silently
                QtWidgets.QMessageBox.warning(self, "리포트 저장 실패", f"리포트를 저장하지 못했습니다.\n{e}")
                return
            note = " (report.png가 다른 프로그램에서 열려 있어 새 이름으로 저장)"
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(out))
        self.statusBar().showMessage(f"리포트 저장: {out}{note}", 8000)

    def closeEvent(self, e):
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)
        super().closeEvent(e)


# --------------------------------------------------------------------------- theme & entry point
QSS = f"""
QWidget {{ font-size: 10pt; }}
QMainWindow, QScrollArea, QScrollArea > QWidget > QWidget {{ background: {BG}; }}
QGroupBox {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 8px;
             margin-top: 16px; padding: 12px 10px 10px 10px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {MUTED}; }}
QLabel#metricName {{ color: {MUTED}; }}
QLabel#metricValue {{ color: {TEXT}; font-family: Consolas, 'Cascadia Mono', monospace; font-size: 11pt; }}
QLabel#hint {{ color: {MUTED}; font-size: 9pt; }}
QLabel#warn {{ color: {WARN}; font-size: 9pt; }}
QLabel#camLabel {{ color: {TEXT}; }}
QLabel#badge {{ border-radius: 6px; padding: 6px; font-weight: 700; font-size: 11pt; }}
QPushButton {{ background: #262a33; border: 1px solid {BORDER}; border-radius: 6px; padding: 6px 8px; }}
QPushButton:hover {{ background: #2e3340; }}
QPushButton#primary {{ background: {ACCENT}; border: none; color: white; font-weight: 700;
                       font-size: 11pt; padding: 11px; }}
QPushButton#primary:hover {{ background: #3a8cf0; }}
QPushButton#primary:disabled {{ background: #1e4f87; color: #c8d6ea; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 6px; background: {PANEL}; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 6px 14px; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTableWidget {{ background: {PANEL}; alternate-background-color: #22262e; gridline-color: {BORDER}; }}
QHeaderView::section {{ background: #22262e; color: {MUTED}; border: none; padding: 4px; }}
QSplitter::handle {{ background: {BG}; }}
"""


def apply_theme(app: QtWidgets.QApplication):
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    c = QtGui.QColor
    for role, col in [(QtGui.QPalette.Window, c(BG)), (QtGui.QPalette.WindowText, c(TEXT)),
                      (QtGui.QPalette.Base, c("#14161b")), (QtGui.QPalette.AlternateBase, c(PANEL)),
                      (QtGui.QPalette.Text, c(TEXT)), (QtGui.QPalette.Button, c("#262a33")),
                      (QtGui.QPalette.ButtonText, c(TEXT)), (QtGui.QPalette.Highlight, c(ACCENT)),
                      (QtGui.QPalette.HighlightedText, c("#ffffff")), (QtGui.QPalette.ToolTipBase, c(PANEL)),
                      (QtGui.QPalette.ToolTipText, c(TEXT))]:
        pal.setColor(role, col)
    app.setPalette(pal)
    app.setStyleSheet(QSS)
    pg.setConfigOptions(antialias=True, background=PANEL, foreground=MUTED)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=int, default=848, choices=[640, 848, 1280])
    ap.add_argument("--out", default="captures", help="root folder for sessions")
    args = ap.parse_args(argv)
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    apply_theme(app)
    win = MainWindow(args.res, args.out)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
