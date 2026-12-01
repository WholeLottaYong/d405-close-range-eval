"""Guided distance sweep against a flat target.

Place a flat (ideally textured) board fronto-parallel to the camera at each target distance
shown on screen and press SPACE. Each capture averages N frames and stores one CSV row,
a PLY point cloud and a PNG.

Keys: SPACE capture & advance · n/b next/prev target · +/- ROI size · q/ESC quit
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os

import cv2
import numpy as np
import pyrealsense2 as rs

from .camera import describe, start_pipeline
from .metrics import roi_box, roi_metrics
from .viz import colorize, put_lines

TARGETS_MM = [50, 70, 100, 120, 150, 180, 200, 250, 300]
CSV_FIELDS = ["target_mm", "z_med_mm", "err_mm", "fill_pct", "plane_rms_mm", "temp_std_mm", "tilt_deg",
              "n_px", "roi_mm", "res"]


def _save_ply(path, depth_frame, color_frame):
    pc = rs.pointcloud()
    if color_frame is not None:
        pc.map_to(color_frame)
    pc.calculate(depth_frame).export_to_ply(path, color_frame if color_frame is not None else depth_frame)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=int, default=848, choices=[640, 848, 1280])
    ap.add_argument("--frames", type=int, default=30, help="frames averaged per capture")
    ap.add_argument("--roi", type=float, default=20.0, help="ROI edge length [mm]")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--out", default="captures")
    ap.add_argument("--tag", default="", help="session name, e.g. textured / plain")
    args = ap.parse_args()

    pipe, prof, has_color, w, h, fps = start_pipeline(args.res, not args.no_color)
    cam = describe(prof)
    intr, scale_mm = cam["intr"], cam["depth_scale_mm"]
    align = rs.align(rs.stream.depth) if has_color else None
    print(f"{cam['name']} USB {cam['usb']}  {w}x{h}@{fps}  fx={intr.fx:.1f}")

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.out, f"sweep_{stamp}{'_' + args.tag if args.tag else ''}")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow(CSV_FIELDS)

    idx, roi_mm, rows = 0, args.roi, []
    center = (int(intr.ppx), int(intr.ppy))
    for _ in range(fps):
        pipe.wait_for_frames()

    def grab():
        fs = pipe.wait_for_frames()
        if align:
            fs = align.process(fs)
        return fs.get_depth_frame(), (fs.get_color_frame() if has_color else None)

    try:
        while True:
            df, cf = grab()
            depth = np.asanyarray(df.get_data()).astype(np.float32) * scale_mm
            patch = depth[center[1] - 3:center[1] + 4, center[0] - 3:center[0] + 4]
            zc = float(np.median(patch[patch > 0])) if (patch > 0).any() else TARGETS_MM[idx]
            box = roi_box(intr, center, zc, roi_mm, w, h)
            x0, y0, x1, y1 = box
            live = roi_metrics(depth[y0:y1, x0:x1], x0, y0, intr)

            vis = colorize(depth)
            if cf is not None:
                vis = np.hstack([cv2.cvtColor(np.asanyarray(cf.get_data()), cv2.COLOR_RGB2BGR), vis])
            for off in ([0, w] if cf is not None else [0]):
                cv2.rectangle(vis, (x0 + off, y0), (x1 + off, y1), (255, 255, 255), 2)
            put_lines(vis, [
                (f"TARGET {TARGETS_MM[idx]} mm [{idx + 1}/{len(TARGETS_MM)}]  SPACE=capture n/b +/- q",
                 (255, 255, 255)),
                (f"live Z={live.z_mm:.1f}mm fill={live.fill_pct:.0f}% rms={live.plane_rms_mm:.2f}mm "
                 f"tilt={live.tilt_deg:.1f}deg ROI={roi_mm:.0f}mm", (255, 255, 255)),
            ], origin=(10, 22), step=22)
            cv2.imshow("D405 distance sweep", vis)
            k = cv2.waitKey(1) & 0xFF

            if k in (ord("q"), 27):
                break
            elif k == ord("n"):
                idx = min(idx + 1, len(TARGETS_MM) - 1)
            elif k == ord("b"):
                idx = max(idx - 1, 0)
            elif k in (ord("+"), ord("=")):
                roi_mm += 5
            elif k == ord("-"):
                roi_mm = max(5, roi_mm - 5)
            elif k == ord(" "):
                tgt = TARGETS_MM[idx]
                stack = []
                for _ in range(args.frames):
                    df, cf = grab()
                    stack.append((np.asanyarray(df.get_data()).astype(np.float32) * scale_mm)[y0:y1, x0:x1])
                m = roi_metrics(np.stack(stack), x0, y0, intr)
                row = dict(target_mm=tgt, z_med_mm=round(m.z_mm, 2), err_mm=round(m.z_mm - tgt, 2),
                           fill_pct=round(m.fill_pct, 1), plane_rms_mm=round(m.plane_rms_mm, 3),
                           temp_std_mm=round(m.temporal_std_mm, 3), tilt_deg=round(m.tilt_deg, 1),
                           n_px=m.n_valid, roi_mm=roi_mm, res=f"{w}x{h}")
                rows.append(row)
                with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
                    csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)
                base = os.path.join(out_dir, f"{tgt:03d}mm")
                _save_ply(base + ".ply", df, cf)
                cv2.imwrite(base + ".png", vis)
                print(f"[capture] {tgt} mm → Z {row['z_med_mm']} ({row['err_mm']:+}) fill {row['fill_pct']}% "
                      f"rms {row['plane_rms_mm']} tstd {row['temp_std_mm']} tilt {row['tilt_deg']}°")
                idx = min(idx + 1, len(TARGETS_MM) - 1)
    finally:
        pipe.stop()
        cv2.destroyAllWindows()

    if rows:
        print("\n target |  Z_med  |  err  | fill% | plane_rms | temp_std | tilt")
        for r in rows:
            print(f" {r['target_mm']:6} | {r['z_med_mm']:7} | {r['err_mm']:+5} | {r['fill_pct']:5} | "
                  f"{r['plane_rms_mm']:9} | {r['temp_std_mm']:8} | {r['tilt_deg']}")
    print(f"\nCSV: {os.path.abspath(csv_path)}")


if __name__ == "__main__":
    main()
