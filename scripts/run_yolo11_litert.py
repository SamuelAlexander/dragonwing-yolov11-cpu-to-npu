#!/usr/bin/env python3
"""Run AI Hub-compiled YOLOv11-det (.tflite) on the IQ-9075 with LiteRT.

Model I/O (qai_hub_models export, postprocessing included):
  input:  image [1, 640, 640, 3] float32 RGB, range 0-1 (NHWC in tflite)
  output: boxes [1, N, 4] xyxy (pixels, 640x640 space)
          scores [1, N]
          class_idx [1, N] uint8
"""
import argparse
import os
import time

import cv2
import numpy as np
from PIL import Image

from yolo_common import draw_detections

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tflite_runtime.interpreter import Interpreter

COCO = (
    "person bicycle car motorcycle airplane bus train truck boat traffic-light "
    "fire-hydrant stop-sign parking-meter bench bird cat dog horse sheep cow "
    "elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee "
    "skis snowboard sports-ball kite baseball-bat baseball-glove skateboard "
    "surfboard tennis-racket bottle wine-glass cup fork knife spoon bowl banana "
    "apple sandwich orange broccoli carrot hot-dog pizza donut cake chair couch "
    "potted-plant bed dining-table toilet tv laptop mouse remote keyboard "
    "cell-phone microwave oven toaster sink refrigerator book clock vase "
    "scissors teddy-bear hair-drier toothbrush"
).split()


def nms(boxes, scores, iou_thr=0.45):
    idxs = scores.argsort()[::-1]
    keep = []
    while len(idxs):
        i = idxs[0]
        keep.append(i)
        if len(idxs) == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[idxs[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[idxs[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[idxs[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[idxs[1:], 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_o = (boxes[idxs[1:], 2] - boxes[idxs[1:], 0]) * (
            boxes[idxs[1:], 3] - boxes[idxs[1:], 1]
        )
        iou = inter / (area_i + area_o - inter + 1e-9)
        idxs = idxs[1:][iou < iou_thr]
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="out.jpg")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=None,
                    help="CPU threads; LiteRT uses 1 unless told otherwise (try 8)")
    args = ap.parse_args()

    interp = Interpreter(model_path=args.model, num_threads=args.threads)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    outs = interp.get_output_details()
    _, ih, iw, _ = inp["shape"]

    img = Image.open(args.image).convert("RGB")
    w0, h0 = img.size
    x = np.asarray(img.resize((iw, ih)), dtype=np.float32)[None] / 255.0

    # warmup + timed runs
    interp.set_tensor(inp["index"], x)
    interp.invoke()
    t0 = time.perf_counter()
    for _ in range(args.runs):
        interp.invoke()
    dt = (time.perf_counter() - t0) / args.runs * 1000

    def get(name_frag, fallback_idx):
        for o in outs:
            if name_frag in o["name"]:
                return interp.get_tensor(o["index"])
        return interp.get_tensor(outs[fallback_idx]["index"])

    boxes = get("boxes", 0)[0].astype(np.float32)
    scores = get("scores", 1)[0].astype(np.float32)
    cls = get("class", 2)[0].astype(np.int32)

    m = scores >= args.conf
    boxes, scores, cls = boxes[m], scores[m], cls[m]
    keep = nms(boxes, scores)

    sx, sy = w0 / iw, h0 / ih
    threads = f", {args.threads} threads" if args.threads else ""
    print(f"inference: {dt:.1f} ms/run (avg of {args.runs}, CPU via LiteRT{threads})")
    print(f"detections (conf>={args.conf}):")
    results = []
    for i in keep:
        x1, y1, x2, y2 = boxes[i]
        name = COCO[cls[i]] if cls[i] < len(COCO) else str(cls[i])
        print(f"  {name:14s} {scores[i]:.2f}  [{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}]")
        results.append((name, float(scores[i]),
                        (x1 * sx, y1 * sy, x2 * sx, y2 * sy)))
    frame = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    draw_detections(frame, results,
                    [f"{dt:.1f} ms/frame (CPU)", os.path.basename(args.model)])
    cv2.imwrite(args.out, frame)
    print(f"annotated image saved: {args.out}")


if __name__ == "__main__":
    main()
