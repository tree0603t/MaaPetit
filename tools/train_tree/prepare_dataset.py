"""Build an Ultralytics YOLO dataset from the `dataset/tree` branch layout.

src/
  images/*.jpg      1280x720 frames
  labels/*.txt      YOLO labels, class 0 = tree (an empty file = negative frame)

Frames are sorted by capture time and split in contiguous chunks so near-identical
neighbouring frames never land on both sides of the train/val split.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=6, help="1 of every N chunks goes to val")
    args = ap.parse_args()

    images = sorted((args.src / "images").glob("*.jpg"))
    labelled = [p for p in images if (args.src / "labels" / f"{p.stem}.txt").is_file()]
    if not labelled:
        raise SystemExit("no labelled images found")

    counts = {"train": [0, 0, 0], "val": [0, 0, 0]}  # images, boxes, negatives
    for split in ("train", "val"):
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)

    def has_boxes(img: Path) -> bool:
        return any(line.strip() for line in (args.src / "labels" / f"{img.stem}.txt").read_text().splitlines())

    # Split positives and negatives separately so both kinds always reach the val set.
    split_of: dict[Path, str] = {}
    for group in ([p for p in labelled if has_boxes(p)], [p for p in labelled if not has_boxes(p)]):
        chunk = args.chunk if len(group) >= args.chunk * args.val_every else max(2, len(group) // (2 * args.val_every))
        for i, img in enumerate(group):
            split_of[img] = "val" if (i // chunk) % args.val_every == args.val_every // 2 else "train"

    for img in labelled:
        split = split_of[img]
        src_label = args.src / "labels" / f"{img.stem}.txt"
        lines = []
        for raw in src_label.read_text(encoding="utf-8").splitlines():
            parts = raw.split()
            if len(parts) < 5 or parts[0] != "0":
                continue
            x, y, w, h = (min(1.0, max(0.0, float(v))) for v in parts[1:5])
            if w * 1280 < 6 or h * 720 < 6:
                continue
            lines.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        shutil.copy2(img, args.out / "images" / split / img.name)
        (args.out / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        c = counts[split]
        c[0] += 1
        c[1] += len(lines)
        c[2] += 0 if lines else 1

    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: tree\n",
        encoding="utf-8",
    )
    for split, (n, b, neg) in counts.items():
        print(f"{split}: {n} images, {b} boxes, {neg} negative frames")


if __name__ == "__main__":
    main()
