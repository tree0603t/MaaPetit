"""Capture raw game frames for training the tree/flower detector.

The task sends no input at all: the player walks around groves or flower beds manually while
it saves a 1280x720 frame every `interval_ms`, skipping near-duplicates. Frames land in
`debug/vision_dataset/<target>/` (target = tree | flower) and are later auto-labelled and used
to train the detector used by auto chop / auto water.
"""
from __future__ import annotations

from datetime import datetime
import time

import cv2
import numpy as np
from maa.custom_action import CustomAction

from action.farming_common import parse_int
from client_config import parse_custom_param
from daily.runtime import ROOT, Runtime
from registration import agent_action
from task_control import TaskStopped

DATASET_ROOT = ROOT / "debug" / "vision_dataset"
TARGETS = {"tree": "树木", "flower": "花卉"}
FRAME_W, FRAME_H = 1280, 720


def _thumb(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def _save_jpeg(path, frame: np.ndarray) -> bool:
    # cv2.imwrite cannot handle non-ASCII Windows paths, so encode first and write bytes.
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


@agent_action("maapetit.capture_tree_samples")
class CaptureTreeSamplesAction(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "采集训练截图参数")
        interval_sec = parse_int(params.get("interval_ms"), 1500, 500, 10000) / 1000.0
        max_frames = parse_int(params.get("max_frames"), 400, 10, 3000)
        duration_sec = parse_int(params.get("duration_min"), 15, 1, 120) * 60.0
        min_change = float(parse_int(params.get("min_change"), 6, 0, 50))

        target = str(params.get("target", "tree") or "tree").strip().lower()
        if target not in TARGETS:
            target = "tree"
        dataset_dir = DATASET_ROOT / target

        runtime = Runtime(context)
        dataset_dir.mkdir(parents=True, exist_ok=True)
        existing = len(list(dataset_dir.glob("*.jpg")))
        runtime.log(
            f"开始采集{TARGETS[target]}训练截图：每 {interval_sec:.1f} 秒一张，最多 {max_frames} 张 / {duration_sec / 60:.0f} 分钟。"
            f"本任务不会操作游戏，请手动在有{TARGETS[target]}的地方从不同距离和角度走动。（已有 {existing} 张）"
        )
        saved = 0
        skipped = 0
        last_thumb: np.ndarray | None = None
        deadline = time.monotonic() + duration_sec
        try:
            while saved < max_frames and time.monotonic() < deadline and not runtime.stopped:
                frame = runtime.capture()
                if frame is not None and frame.ndim == 3:
                    if frame.shape[1] != FRAME_W or frame.shape[0] != FRAME_H:
                        frame = cv2.resize(frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
                    thumb = _thumb(frame)
                    if last_thumb is not None and float(cv2.absdiff(thumb, last_thumb).mean()) < min_change:
                        skipped += 1
                    else:
                        name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".jpg"
                        if _save_jpeg(dataset_dir / name, frame):
                            saved += 1
                            last_thumb = thumb
                            if saved == 1 or saved % 20 == 0:
                                runtime.log(f"已采集 {saved} 张（跳过 {skipped} 张重复画面）。")
                runtime.sleep(interval_sec)
        except TaskStopped:
            pass
        runtime.log(
            f"采集结束：本次保存 {saved} 张，文件夹内共 {existing + saved} 张，位置：{dataset_dir}"
        )
        return True
