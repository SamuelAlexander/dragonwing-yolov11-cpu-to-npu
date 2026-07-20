#!/usr/bin/env python3
"""YOLOv11 detection on the IQ-9075's Hexagon NPU, from a video file or a live camera.

Same interface as the quickstart guide's video_demo.py; the only difference is that
inference runs through the QNN delegate on the NPU (backend_type=htp) instead of the
CPU. Works with both the float and the w8a8 quantized model.

Three ways to run it:
  webcam, headless (annotated .mp4 out, the default over SSH):
      python3 video_demo_npu.py --model M.tflite --seconds 30 --out demo.mp4
  video file in, annotated video out (processes the whole clip):
      python3 video_demo_npu.py --model M.tflite --source clip.mp4 --out annotated.mp4
  live window on the board's monitor:
      python3 video_demo_npu.py --model M.tflite --display

In the live window: press f to toggle fullscreen, q to quit.
"""
import argparse
import os
import time

import cv2

from yolo_common import YoloDetector, draw_detections

WIN = "YOLOv11 on IQ-9075 NPU"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", default="0", help="camera index or video file path")
    ap.add_argument("--seconds", type=int, default=30,
                    help="camera capture duration; ignored for video files")
    ap.add_argument("--out", default="demo_out.mp4")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--display", action="store_true", help="show a window instead of saving")
    args = ap.parse_args()
    model_name = os.path.basename(args.model)

    is_file = not str(args.source).isdigit()
    source = args.source if is_file else int(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"could not open source {args.source}")
    if not is_file:
        # request MJPG: uncompressed YUYV at 720p is capped near 10 FPS by USB
        # bandwidth on most webcams; MJPG gets the camera's full frame rate
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    det = YoloDetector(args.model, conf=args.conf, backend="htp")
    print("QNN delegate loaded: inference runs on the Hexagon NPU (htp)")

    if args.display:
        # resizable window without the Qt toolbar; starts at the source size,
        # f toggles fullscreen, q quits
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(WIN, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280,
                         int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720)

    writer = None
    fullscreen = False
    t_start = time.time()
    t_end = None if is_file else t_start + args.seconds
    fps_avg = None
    frames = 0

    while True:
        if t_end and not args.display and time.time() >= t_end:
            break
        ok, frame = cap.read()
        if not ok:
            break

        t0 = time.perf_counter()
        results = det.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        dt = time.perf_counter() - t0
        fps = 1.0 / dt
        fps_avg = fps if fps_avg is None else 0.9 * fps_avg + 0.1 * fps

        draw_detections(frame, results,
                        [f"{fps_avg:.1f} FPS inference (NPU)", model_name])

        frames += 1
        if args.display:
            cv2.imshow(WIN, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    WIN, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        else:
            if writer is None:
                h, w = frame.shape[:2]
                # files keep their own frame rate; live capture plays back at the
                # measured processing rate so the output feels real-time
                out_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else max(fps_avg, 4.0)
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                         out_fps or 25.0, (w, h))
            writer.write(frame)

    elapsed = time.time() - t_start
    cap.release()
    if writer:
        writer.release()
        print(f"saved {frames} frames to {args.out}")
    if is_file:
        print(f"average {fps_avg:.1f} FPS inference-only")
    else:
        # inference rate and delivered rate differ once the camera, not the
        # model, is the bottleneck; report both so neither gets overclaimed
        print(f"average {fps_avg:.1f} FPS inference-only")
        print(f"average {frames / elapsed:.1f} FPS end-to-end (capture + inference + draw)")


if __name__ == "__main__":
    main()
