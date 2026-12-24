from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["jab", "cross", "lead hook", "lead uppercut", "rear hook", "rear uppercut"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
VIDEO_NAMES = [f"V{i}" for i in range(1, 11)]
MAX_FRAMES = 25
OPPOSITE_STANCE = ["V4"]  # 앞손이 오른손인 영상. 거울상으로 바꿔 앞손을 왼손으로 통일
LR_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]  # COCO 관절의 좌우 짝


@dataclass
class VideoData:
    name: str
    skeleton: np.ndarray
    mask: np.ndarray
    labels: np.ndarray
    start: np.ndarray
    end: np.ndarray


def read_annotations(path: str | Path) -> pd.DataFrame:
    raw = pd.read_excel(path, header=None)

    def norm(s: pd.Series) -> pd.Series:
        return s.astype(str).str.strip().str.lower()

    class_col, best = None, 0
    for c in raw.columns:
        hits = norm(raw[c]).isin(CLASS_TO_ID).sum()
        if hits > best:
            class_col, best = c, hits
    if class_col is None:
        raise ValueError("클래스 열을 찾지 못함")

    rows = raw[norm(raw[class_col]).isin(CLASS_TO_ID)]
    num_cols = [
        c
        for c in raw.columns
        if c != class_col and pd.to_numeric(rows[c], errors="coerce").notna().all()
    ]
    if len(num_cols) < 2:
        raise ValueError("시작/끝 프레임 열을 찾지 못함")

    out = pd.DataFrame(
        {
            "start": rows[num_cols[0]].astype(int).values,
            "end": rows[num_cols[1]].astype(int).values,
            "class": norm(rows[class_col]).values,
        }
    )

    out["label"] = out["class"].map(CLASS_TO_ID)
    return out.reset_index(drop=True)


def split_clips(frames: np.ndarray, ann: pd.DataFrame) -> np.ndarray:
    """프레임 단위 배열 (N, 1, J, [frame, x, y])을 클립 단위 (clips, MAX_FRAMES, J, 2)로 자른다."""
    frame_no = frames[:, 0, 0, 0].astype(int)
    xy = frames[:, 0, :, 1:]
    out = np.zeros((len(ann), MAX_FRAMES, xy.shape[1], 2), dtype=xy.dtype)
    for i, (s, e) in enumerate(zip(ann["start"], ann["end"])):
        want = np.arange(s, e + 1)[:MAX_FRAMES]
        idx = np.searchsorted(frame_no, want)
        if (idx >= len(frame_no)).any() or (frame_no[idx] != want).any():
            raise ValueError(f"클립 {i}: 프레임 {s}~{e}가 skeleton에 없음")
        out[i, : len(want)] = xy[idx]
    return out


def normalize(skeleton: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """클립마다 엉덩이 중점을 원점으로, 몸통 길이(어깨 중점~엉덩이 중점)를 1로 맞춘다. 패딩 프레임은 0 유지."""
    hip = (skeleton[:, :, 11] + skeleton[:, :, 12]) / 2  # (clips, T, 2)
    neck = (skeleton[:, :, 5] + skeleton[:, :, 6]) / 2
    torso = np.linalg.norm(neck - hip, axis=-1)  # (clips, T)

    out = np.zeros_like(skeleton)
    for i, m in enumerate(mask):
        center = hip[i, m].mean(axis=0)
        scale = np.median(torso[i, m])
        out[i, m] = (skeleton[i, m] - center) / scale
    return out


def mirror(skeleton: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """좌우 거울상으로 바꾼다: x를 뒤집고 왼쪽·오른쪽 관절을 맞바꾼다. 패딩 프레임은 0 유지."""
    out = skeleton[:, :, LR_SWAP].copy()
    out[..., 0] = np.where(mask[..., None], 1 - out[..., 0], 0)
    return out


def load_video(data_dir: str | Path, name: str) -> VideoData:
    data_dir = Path(data_dir)
    ann = read_annotations(data_dir / "annotation" / f"{name}.xlsx")
    sk = np.load(data_dir / "skeleton" / f"{name}.npy")
    if sk.shape[1:] == (1, 17, 3):  # V6: 클립이 아닌 프레임 단위 저장
        sk = split_clips(sk, ann)

    if len(sk) != len(ann):
        raise ValueError(f"{name}: 클립 수 불일치 ({len(ann)} vs {len(sk)})")

    mask = ~(sk == 0).all(axis=(2, 3))
    if name in OPPOSITE_STANCE:
        sk = mirror(sk, mask)

    length = (ann["end"] - ann["start"] + 1).values
    keep = (length >= 1) & (length <= MAX_FRAMES)

    return VideoData(
        name=name,
        skeleton=sk[keep],
        mask=mask[keep],
        labels=ann["label"].values[keep],
        start=ann["start"].values[keep],
        end=ann["end"].values[keep],
    )