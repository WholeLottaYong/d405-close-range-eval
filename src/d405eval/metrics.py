"""Depth quality metrics for a stereo depth camera (numpy only, no camera needed).

All distances are in millimetres. ``intr`` is any object exposing ``fx, fy, ppx, ppy``
(``pyrealsense2.intrinsics`` works, so does ``types.SimpleNamespace``).
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np

#: D4xx stereo ASIC disparity search range used for the minimum-Z estimate [px]
DISPARITY_RANGE_PX = 126
#: Typical sub-pixel disparity RMS used for the theoretical noise model [px]
SUBPIXEL_RMS_PX = 0.08


@dataclass
class RoiStats:
    fill_pct: float          # pixels valid in >= 50 % of frames / all ROI pixels
    cur_fill_pct: float      # valid pixels in the newest frame
    n_valid: int             # number of pixels counted as valid
    z_mm: float = np.nan     # median depth of valid pixels
    temporal_std_mm: float = np.nan  # median per-pixel std over the frame window
    plane_rms_mm: float = np.nan     # RMS residual of a least-squares plane fit
    tilt_deg: float = np.nan         # angle between fitted plane normal and optical axis

    def as_dict(self) -> dict:
        return asdict(self)


def roi_box(intr, center_uv, z_mm: float, roi_mm: float, width: int, height: int):
    """Square ROI of *physical* size ``roi_mm`` at depth ``z_mm`` → pixel box (x0, y0, x1, y1)."""
    half = int(round(intr.fx * (roi_mm / 2.0) / max(z_mm, 30.0)))
    half = int(np.clip(half, 3, min(width, height) // 2 - 1))
    u, v = int(center_uv[0]), int(center_uv[1])
    return max(u - half, 0), max(v - half, 0), min(u + half, width), min(v + half, height)


def roi_metrics(stack_mm: np.ndarray, x0: int, y0: int, intr, min_valid_ratio: float = 0.5) -> RoiStats:
    """Quality metrics for an ROI depth stack.

    Parameters
    ----------
    stack_mm : (N, h, w) array, depth in mm with 0 meaning "no data".
    x0, y0   : top-left pixel of the ROI in the full image (for deprojection).
    """
    stack_mm = np.asarray(stack_mm, dtype=np.float32)
    if stack_mm.ndim == 2:
        stack_mm = stack_mm[None]
    valid = stack_mm > 0
    n_px = stack_mm.shape[1] * stack_mm.shape[2]
    pix_ok = valid.mean(axis=0) >= min_valid_ratio
    stats = RoiStats(
        fill_pct=float(pix_ok.sum() / n_px * 100.0),
        cur_fill_pct=float(valid[-1].mean() * 100.0),
        n_valid=int(pix_ok.sum()),
    )
    if stats.n_valid < 10:
        return stats

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s = np.where(valid, stack_mm, np.nan)
        z_mean = np.nanmean(s, axis=0)
        stats.temporal_std_mm = float(np.nanmedian(np.nanstd(s, axis=0)[pix_ok]))

    ys, xs = np.nonzero(pix_ok)
    z = z_mean[pix_ok].astype(np.float64)
    X = (xs + x0 - intr.ppx) / intr.fx * z
    Y = (ys + y0 - intr.ppy) / intr.fy * z
    A = np.c_[X, Y, np.ones_like(X)]
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    stats.plane_rms_mm = float(np.sqrt(np.mean((z - A @ coef) ** 2)))
    normal = np.array([coef[0], coef[1], -1.0])
    stats.tilt_deg = float(np.degrees(np.arccos(1.0 / np.linalg.norm(normal))))
    stats.z_mm = float(np.median(z))
    return stats


def theoretical_noise_mm(z_mm, fx_px: float, baseline_mm: float, subpixel_px: float = SUBPIXEL_RMS_PX):
    """Stereo depth RMS error: σz = z² · σd / (f · b)."""
    z = np.asarray(z_mm, dtype=np.float64)
    return z ** 2 * subpixel_px / (fx_px * baseline_mm)


def min_z_mm(fx_px: float, baseline_mm: float, disparity_px: int = DISPARITY_RANGE_PX) -> float:
    """Closest measurable depth given the disparity search range: z_min = f · b / d_max."""
    return fx_px * baseline_mm / disparity_px


def footprint_mm_per_px(z_mm, fx_px: float):
    """Lateral size of one pixel on a fronto-parallel surface at depth z."""
    return np.asarray(z_mm, dtype=np.float64) / fx_px


def points_per_cm2(n_valid: int, box, z_mm: float, intr) -> float:
    x0, y0, x1, y1 = box
    area_cm2 = (x1 - x0) * z_mm / intr.fx * (y1 - y0) * z_mm / intr.fy / 100.0
    return float(n_valid / area_cm2) if area_cm2 > 0 else 0.0


#: ROI depth may differ from the mount label by this fraction before we warn (off-axis view, ROI behind the tip)
LABEL_REL_TOL = 0.25
#: depth jump between snapshots that share a mount label: max(abs, rel * label) [mm, -]
LABEL_MOVE_MM, LABEL_MOVE_REL = 20.0, 0.12


def mount_label_warnings(mount_mm: float, roi_z_mm: float, previous=()) -> list[str]:
    """Reasons to doubt the mount-distance label of a snapshot (empty list = looks fine).

    ``previous`` holds ``(mount_mm, roi_z_mm)`` of earlier snapshots in the session. Two checks:
    the camera was moved but the label was left unchanged (ROI depth jumped while the label stayed),
    and the ROI depth is far from the label (wrong label, or the ROI is not on the tool tip).
    """
    z, mount = float(roi_z_mm), float(mount_mm)
    if not (np.isfinite(z) and np.isfinite(mount) and mount > 0):
        return []
    out = []
    same = [float(pz) for pm, pz in previous if np.isfinite(float(pz)) and abs(float(pm) - mount) < 0.5]
    if same:
        ref = float(np.median(same))
        if abs(z - ref) > max(LABEL_MOVE_MM, LABEL_MOVE_REL * mount):
            out.append(f"같은 장착 거리 {mount:.0f} mm로 찍은 이전 스냅샷의 ROI Z는 {ref:.0f} mm, 지금은 {z:.0f} mm "
                       f"({z - ref:+.0f} mm). 카메라를 옮겼다면 장착 거리 값을 바꾸세요.")
    rel = (z - mount) / mount
    if abs(rel) > LABEL_REL_TOL:
        out.append(f"ROI Z {z:.0f} mm가 장착 거리 {mount:.0f} mm와 {rel * 100:+.0f} % 다릅니다. "
                   f"장착 거리 값과 ROI가 팁 끝에 있는지 확인하세요.")
    return out
