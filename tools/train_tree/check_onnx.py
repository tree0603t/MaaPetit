"""Validate the exported ONNX exactly the way the game agent will run it.

Uses the same letterbox (114 grey, 640x384) + RGB/255 preprocessing as
`agent/coastal_ai.py::FishDetectorAI`, decodes the raw YOLOv8 head, runs NMS and
reports precision / recall at IoU 0.5 on the val split. Writes metrics.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort

IN_W, IN_H = 640, 384


def letterbox(bgr):
    h, w = bgr.shape[:2]
    scale = min(IN_W / w, IN_H / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    canvas = np.full((IN_H, IN_W, 3), 114, np.uint8)
    px, py = (IN_W - nw) // 2, (IN_H - nh) // 2
    canvas[py : py + nh, px : px + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, scale, px, py


def detect(sess, bgr, conf=0.35, iou=0.45):
    canvas, scale, px, py = letterbox(bgr)
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (IN_W, IN_H), swapRB=True, crop=False)
    out = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0]
    if out.shape[0] < out.shape[1]:
        out = out.T
    scores = out[:, 4:].max(axis=1)
    keep = scores >= conf
    out, scores = out[keep], scores[keep]
    boxes = []
    for (cx, cy, w, h), s in zip(out[:, :4], scores):
        cx, cy, w, h = (cx - px) / scale, (cy - py) / scale, w / scale, h / scale
        boxes.append([cx - w / 2, cy - h / 2, w, h])
    idx = cv2.dnn.NMSBoxes(boxes, scores.tolist(), conf, iou) if boxes else []
    return [(boxes[i], float(scores[i])) for i in np.asarray(idx).reshape(-1)]


def iou_xywh(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    model, data = Path(sys.argv[1]), Path(sys.argv[2])
    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    inp, outp = sess.get_inputs()[0], sess.get_outputs()[0]
    print("input", inp.name, inp.shape, "output", outp.name, outp.shape)
    assert list(inp.shape[2:]) == [IN_H, IN_W], f"unexpected input shape {inp.shape}"

    tp = fp = fn = 0
    neg_frames = neg_frames_with_fp = 0
    for img_path in sorted((data / "images" / "val").glob("*.jpg")):
        bgr = cv2.imread(str(img_path))
        h, w = bgr.shape[:2]
        gts = []
        for line in (data / "labels" / "val" / f"{img_path.stem}.txt").read_text().splitlines():
            _, x, y, bw, bh = map(float, line.split())
            gts.append([(x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h])
        preds = sorted(detect(sess, bgr), key=lambda p: -p[1])
        used = set()
        for box, _ in preds:
            best, best_j = 0.0, -1
            for j, g in enumerate(gts):
                if j not in used and (v := iou_xywh(box, g)) > best:
                    best, best_j = v, j
            if best >= 0.5:
                tp += 1
                used.add(best_j)
            else:
                fp += 1
        fn += len(gts) - len(used)
        if not gts:
            neg_frames += 1
            neg_frames_with_fp += 1 if preds else 0

    metrics = {
        "precision@0.5": round(tp / max(1, tp + fp), 4),
        "recall@0.5": round(tp / max(1, tp + fn), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "negative_val_frames": neg_frames,
        "negative_frames_with_false_positive": neg_frames_with_fp,
        "input_shape": inp.shape,
        "output_shape": outp.shape,
    }
    print(json.dumps(metrics, indent=2))
    (model.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
