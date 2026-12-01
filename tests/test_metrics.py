"""Metric sanity checks on synthetic depth — no camera required."""
from types import SimpleNamespace

import numpy as np
import pytest

from d405eval.metrics import footprint_mm_per_px, min_z_mm, points_per_cm2, roi_box, roi_metrics, theoretical_noise_mm

INTR = SimpleNamespace(fx=429.2, fy=429.2, ppx=424.0, ppy=240.0)
W, H = 848, 480


def plane_depth(z0=150.0, slope_x=0.0, noise=0.0, n=10, seed=0):
    """Depth image (N, H, W) of the plane Z = z0 + slope_x * X observed through INTR."""
    rng = np.random.default_rng(seed)
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rx = (u - INTR.ppx) / INTR.fx
    # Z = z0 + s * X with X = rx * Z  →  Z = z0 / (1 - s * rx)
    z = z0 / (1.0 - slope_x * rx)
    return np.stack([z + rng.normal(0, noise, z.shape) for _ in range(n)]).astype(np.float32)


def crop(stack, box):
    x0, y0, x1, y1 = box
    return stack[:, y0:y1, x0:x1]


def test_roi_box_has_constant_physical_size():
    for z in (100, 150, 230):
        x0, _, x1, _ = roi_box(INTR, (424, 240), z, 20.0, W, H)
        assert (x1 - x0) * z / INTR.fx == pytest.approx(20.0, abs=z / INTR.fx * 2)


def test_flat_fronto_parallel_plane():
    stack = plane_depth(150.0)
    box = roi_box(INTR, (424, 240), 150.0, 20.0, W, H)
    m = roi_metrics(crop(stack, box), box[0], box[1], INTR)
    assert m.fill_pct == pytest.approx(100.0)
    assert m.z_mm == pytest.approx(150.0, abs=1e-3)
    assert m.plane_rms_mm < 1e-3
    assert m.temporal_std_mm < 1e-6
    assert m.tilt_deg < 0.01


def test_tilted_plane_reports_tilt():
    stack = plane_depth(150.0, slope_x=np.tan(np.radians(20)))
    box = roi_box(INTR, (424, 240), 150.0, 30.0, W, H)
    m = roi_metrics(crop(stack, box), box[0], box[1], INTR)
    assert m.tilt_deg == pytest.approx(20.0, abs=0.2)
    assert m.plane_rms_mm < 1e-2


def test_noise_is_recovered():
    stack = plane_depth(150.0, noise=0.3, n=30)
    box = roi_box(INTR, (424, 240), 150.0, 20.0, W, H)
    m = roi_metrics(crop(stack, box), box[0], box[1], INTR)
    assert m.temporal_std_mm == pytest.approx(0.3, rel=0.1)
    # plane fit runs on the temporal mean, so its residual shrinks by ~sqrt(N)
    assert m.plane_rms_mm == pytest.approx(0.3 / np.sqrt(30), rel=0.2)


def test_holes_lower_fill_rate():
    stack = plane_depth(150.0)
    box = roi_box(INTR, (424, 240), 150.0, 20.0, W, H)
    roi = crop(stack, box).copy()
    roi[:, :, : roi.shape[2] // 2] = 0  # left half missing in every frame
    m = roi_metrics(roi, box[0], box[1], INTR)
    assert m.fill_pct == pytest.approx(50.0, abs=2.0)


def test_empty_roi_is_nan_not_crash():
    m = roi_metrics(np.zeros((5, 20, 20), np.float32), 0, 0, INTR)
    assert m.fill_pct == 0 and m.n_valid == 0 and np.isnan(m.z_mm)


def test_theory_helpers():
    assert min_z_mm(429.2, 18.0) == pytest.approx(61.3, abs=0.1)
    assert footprint_mm_per_px(150.0, 429.2) == pytest.approx(0.3495, abs=1e-3)
    # noise grows with Z²
    assert theoretical_noise_mm(300, 429.2, 18) == pytest.approx(4 * theoretical_noise_mm(150, 429.2, 18))
    # a full ROI's density equals 1 / (mm/px)² · 100
    box = (0, 0, 60, 60)
    expected = 1 / footprint_mm_per_px(150.0, 429.2) ** 2 * 100
    assert points_per_cm2(3600, box, 150.0, INTR) == pytest.approx(expected, rel=1e-6)


def test_mount_label_warnings():
    from d405eval.metrics import mount_label_warnings as w

    assert w(150, 155) == []                      # label matches the ROI depth
    assert w(150, float("nan")) == []             # no depth → no opinion
    assert len(w(150, 231)) == 1                  # +54 %: wrong label or ROI off the tip
    # camera moved 120 → ~190 mm but the label stayed at 150 (first measurement session)
    prev = [(150, 155.4), (150, 155.6), (150, 166.4), (150, 153.1)]
    assert len(w(150, 185.0, prev)) == 1          # jump +30 mm, but still within 25 % of the label
    assert len(w(150, 192.0, prev)) == 2          # jump and +28 % off the label
    assert w(150, 160.0, prev) == []              # small change at the same position
    assert w(230, 231.0, prev) == []              # label changed → earlier 150 mm shots are ignored
