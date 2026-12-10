# Tree detector dataset

- `images/`: 1280x720 frames captured by the `capture_tree_samples` task (2026-12-10).
- `labels/`: YOLO txt labels, single class `0 = tree` (added after manual review).

Used by `.github/workflows/train-tree-detector.yml` on the code branch.

## Labels v1 (2026-12-10)

Started from the AI-assisted "v2" labels (1277 boxes / 400 frames) and manually reviewed
frame by frame (`labels_review_decisions.txt`: K keep, D drop frame, X:i,j delete boxes).
Dropped frames whose boxes grouped whole tree rows, misaligned close-up trunks, or labelled
houses / campfires / snowmen / the blue plaza sculpture as trees. Distant tree rows are left
unlabelled on purpose. Only frames with a label file are used for training.
