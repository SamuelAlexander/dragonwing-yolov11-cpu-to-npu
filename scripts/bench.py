#!/usr/bin/env python3
"""Timed benchmark harness: one delegate config, N warmed-up runs, mean/p50/p90.

Also runs a detection pass on bus.jpg for the accuracy sanity check and appends
a row to results/bench_log.csv (path, delegate, stats, date) so every run this
project ever does is preserved, not just the latest.
"""
import argparse
import csv
import os
import time
from datetime import datetime, timezone

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from yolo_common import YoloDetector, COCO


def make_interpreter(model_path, backend, precision=None, threads=8):
    kwargs = {}
    if backend == "cpu":
        interp = Interpreter(model_path=model_path, num_threads=threads)
    else:
        from ai_edge_litert.interpreter import load_delegate
        opts = {"backend_type": backend}
        if precision is not None:
            key = "gpu_precision" if backend == "gpu" else "htp_precision"
            opts[key] = precision
        delegate = load_delegate("/usr/lib/libQnnTFLiteDelegate.so", options=opts)
        interp = Interpreter(model_path=model_path, experimental_delegates=[delegate])
    interp.allocate_tensors()
    return interp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", required=True, choices=["cpu", "gpu", "htp"])
    ap.add_argument("--label", required=True, help="row label for the results table")
    ap.add_argument("--precision", default=None)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--threads", type=int, default=8, help="CPU backend only")
    ap.add_argument("--bus-image", default="../test-data/bus.jpg")
    args = ap.parse_args()

    interp = make_interpreter(args.model, args.backend, args.precision, args.threads)
    inp = interp.get_input_details()[0]
    # build directly from the reported shape; NCHW vs NHWC doesn't matter for
    # random timing noise, only for the real accuracy check below
    x = np.random.rand(*inp["shape"]).astype(inp["dtype"])

    for _ in range(args.warmup):
        interp.set_tensor(inp["index"], x)
        interp.invoke()

    times_ms = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        times_ms.append((time.perf_counter() - t0) * 1000)

    times_ms = np.array(times_ms)
    mean, p50, p90 = times_ms.mean(), np.percentile(times_ms, 50), np.percentile(times_ms, 90)
    fps = 1000.0 / mean

    print(f"{args.label}: mean={mean:.2f}ms p50={p50:.2f}ms p90={p90:.2f}ms fps={fps:.1f}")

    # accuracy sanity check on bus.jpg using the same interpreter/backend
    det = YoloDetector.__new__(YoloDetector)
    det.interp = interp
    det.inp = inp
    det.outs = interp.get_output_details()
    shape = inp["shape"]
    det.nchw = shape[1] == 3
    if det.nchw:
        _, _, det.ih, det.iw = shape
    else:
        _, det.ih, det.iw, _ = shape
    det.conf = 0.4
    import cv2
    img = cv2.cvtColor(cv2.imread(args.bus_image), cv2.COLOR_BGR2RGB)
    dets = det.detect(img)
    dets_str = "; ".join(f"{label} {score:.2f}" for label, score, _ in sorted(dets, key=lambda d: -d[1]))
    print(f"  bus.jpg detections: {dets_str}")

    os.makedirs("../results", exist_ok=True)
    log_path = "../results/bench_log.csv"
    is_new = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(["date", "label", "backend", "precision", "model", "runs",
                        "mean_ms", "p50_ms", "p90_ms", "fps", "bus_detections"])
        w.writerow([datetime.now(timezone.utc).isoformat(), args.label, args.backend,
                    args.precision or "default", os.path.basename(args.model), args.runs,
                    f"{mean:.2f}", f"{p50:.2f}", f"{p90:.2f}", f"{fps:.1f}", dets_str])


if __name__ == "__main__":
    main()
