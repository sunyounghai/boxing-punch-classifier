"""영상에서 YOLO Pose로 관절을 뽑아 BoxingVI와 같은 형식(x, y를 0~1로)으로 저장한다.

실행: python -m src.extract_pose data/external/sample_15s.mp4
"""

import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from src.boxingvi_loader import MAX_FRAMES
from src.train_baseline import DEVICE

WEIGHTS = "notebooks/yolo11n-pose.pt"
OUT_DIR = Path("outputs/pose")


def extract_pose(video: str | Path) -> np.ndarray:
    """프레임마다 가장 큰 사람의 관절 (T, 17, 2). 사람이 없는 프레임은 NaN."""
    frames = []
    for r in YOLO(WEIGHTS)(str(video), stream=True, verbose=False, device=DEVICE):
        if len(r.boxes) == 0:
            frames.append(np.full((17, 2), np.nan, dtype=np.float32))
            continue
        k = int(r.boxes.xywh[:, 2:].prod(1).argmax())
        frames.append(r.keypoints.xyn[k].cpu().numpy())
    return np.stack(frames)


def to_clip(pose: np.ndarray, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
    """start~end 프레임(끝 포함)을 모델 입력용 skeleton (1, MAX_FRAMES, 17, 2)과 mask로 바꾼다."""
    clip = pose[start : end + 1]
    if not 1 <= len(clip) <= MAX_FRAMES or np.isnan(clip).any():
        raise ValueError(f"프레임 {start}~{end}: 길이가 1~{MAX_FRAMES}가 아니거나 사람이 없는 프레임이 있음")
    skeleton = np.zeros((1, MAX_FRAMES, 17, 2), dtype=np.float32)
    skeleton[0, : len(clip)] = clip
    return skeleton, np.arange(MAX_FRAMES)[None] < len(clip)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    pose = extract_pose(sys.argv[1])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{Path(sys.argv[1]).stem}.npy"
    np.save(out, pose)
    print(f"저장: {out} {pose.shape} / 사람이 없는 프레임: {np.isnan(pose).any(axis=(1, 2)).sum()}")


if __name__ == "__main__":
    main()
