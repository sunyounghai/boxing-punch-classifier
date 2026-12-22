from pathlib import Path

from src.boxingvi_loader import VIDEO_NAMES, VideoData, load_video

# 같은 선수·촬영 환경이 학습과 검증에 나뉘지 않도록 유튜브 채널 기준으로 묶음
FOLDS = [
    ["V1", "V6"],  # NateBowerFitness
    ["V2", "V3", "V4"],  # FightCamp
    ["V5"],  # Self-Improvement Boxer
    ["V7", "V8"],  # Precision Striking
    ["V9", "V10"],  # wearecult, Utah Lee (클립 수가 적어 합침)
]


def load_fold(data_dir: str | Path, fold: int) -> tuple[list[VideoData], list[VideoData]]:
    """fold번 묶음을 검증용, 나머지를 학습용으로 불러와 (train, val)로 반환한다."""
    val_names = FOLDS[fold]
    train = [load_video(data_dir, n) for n in VIDEO_NAMES if n not in val_names]
    val = [load_video(data_dir, n) for n in val_names]
    return train, val
