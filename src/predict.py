"""저장된 관절 파일에서 지정한 구간의 펀치를 예측한다. 먼저 save_model과 extract_pose를 실행해야 한다.

실행: python -m src.predict outputs/pose/sample_15s.npy 100 109         (시작·끝 프레임, 끝 포함)
      python -m src.predict outputs/pose/sample_15s.npy 100 109 mirror  (화면에서 오른발이 앞인 영상)
"""

import sys

import numpy as np
import torch

from src.boxingvi_loader import CLASSES, mirror, normalize
from src.extract_pose import to_clip
from src.save_model import load_model


def predict(model: torch.nn.Module, pose: np.ndarray, start: int, end: int, use_mirror: bool) -> np.ndarray:
    """펀치 6종의 확률 (CLASSES 순서)."""
    skeleton, mask = to_clip(pose, start, end)
    if use_mirror:
        skeleton = mirror(skeleton, mask)
    flat = normalize(skeleton, mask).reshape(1, mask.shape[1], -1)
    x = np.concatenate([flat, mask[..., None]], axis=-1).transpose(0, 2, 1)
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32)).softmax(1)[0].numpy()


def main() -> None:
    args = sys.argv[1:]
    if len(args) not in (3, 4) or args[3:] not in ([], ["mirror"]):
        sys.exit(__doc__)
    prob = predict(load_model(), np.load(args[0]), int(args[1]), int(args[2]), len(args) == 4)
    for i in prob.argsort()[::-1]:
        print(f"{CLASSES[i]:15s} {prob[i]:.1%}")


if __name__ == "__main__":
    main()
