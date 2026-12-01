"""RealSense helpers: pipeline start-up that adapts to USB 2 / USB 3 and a device-info CLI."""
from __future__ import annotations

import pyrealsense2 as rs

RESOLUTIONS = {640: (640, 480), 848: (848, 480), 1280: (1280, 720)}


def start_pipeline(res: int = 848, want_color: bool = True):
    """Start depth (+ color) at the highest fps the current link supports.

    Returns ``(pipeline, profile, has_color, width, height, fps)``.
    On USB 2 the D405 tops out at 848x480@10 / 1280x720@5, on USB 3 at 30–90 fps.
    """
    w, h = RESOLUTIONS[res]
    for color in ([True, False] if want_color else [False]):
        for fps in (30, 15, 10, 5):
            cfg = rs.config()
            cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
            if color:
                cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
            pipe = rs.pipeline()
            if cfg.can_resolve(rs.pipeline_wrapper(pipe)):
                return pipe, pipe.start(cfg), color, w, h, fps
    raise SystemExit(f"Could not start a {w}x{h} depth stream. Is the camera connected?")


def describe(profile) -> dict:
    dev = profile.get_device()
    ds = dev.first_depth_sensor()
    intr = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
    baseline = ds.get_option(rs.option.stereo_baseline) if ds.supports(rs.option.stereo_baseline) else 18.0
    return dict(
        name=dev.get_info(rs.camera_info.name),
        serial=dev.get_info(rs.camera_info.serial_number),
        firmware=dev.get_info(rs.camera_info.firmware_version),
        usb=dev.get_info(rs.camera_info.usb_type_descriptor),
        depth_scale_mm=ds.get_depth_scale() * 1000.0,
        baseline_mm=baseline,
        intr=intr,
    )


def info_main():
    """``d405-info``: list connected RealSense devices and their depth modes."""
    ctx = rs.context()
    devs = list(ctx.query_devices())
    if not devs:
        raise SystemExit("No RealSense device found.")
    for d in devs:
        I = rs.camera_info
        print(f"{d.get_info(I.name)}  S/N {d.get_info(I.serial_number)}  FW {d.get_info(I.firmware_version)}"
              f"  USB {d.get_info(I.usb_type_descriptor)}")
        ds = d.first_depth_sensor()
        if ds.supports(rs.option.stereo_baseline):
            print(f"  stereo baseline: {ds.get_option(rs.option.stereo_baseline):.2f} mm")
        modes = sorted({(p.as_video_stream_profile().width(), p.as_video_stream_profile().height(), p.fps())
                        for p in ds.get_stream_profiles()
                        if p.stream_type() == rs.stream.depth and p.format() == rs.format.z16})
        print("  depth z16 modes:", ", ".join(f"{w}x{h}@{f}" for w, h, f in modes))
