"""영상 10개 전체로 1D-CNN을 학습해 파일로 저장한다. 성능 평가는 train_baseline의 5-fold 점수를 본다.

실행: python -m src.save_model
"""

from pathlib import Path

import torch

from src.boxingvi_loader import VIDEO_NAMES, load_video
from src.train_baseline import CNN1D, DATA_DIR, to_tensors, train_model

MODEL_PATH = Path("outputs/models/cnn1d.pt")


def load_model() -> CNN1D:
    model = CNN1D()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    return model.eval()


def main() -> None:
    x, y = to_tensors([load_video(DATA_DIR, n) for n in VIDEO_NAMES], use_norm=True)
    model = train_model(x, y, seed=0).cpu()
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)

    with torch.no_grad():
        same = torch.allclose(model(x), load_model()(x))
    print(f"{len(y)}개 클립으로 학습, 저장: {MODEL_PATH} / 다시 불러온 모델의 출력 일치: {same}")


if __name__ == "__main__":
    main()
