"""1D-CNN 기준 모델 또는 ST-GCN을 5-fold로 학습하고 평가한다.

실행: python -m src.train_baseline raw cnn     (원본 좌표, 1D-CNN)
      python -m src.train_baseline norm cnn    (정규화 좌표, 1D-CNN)
      python -m src.train_baseline norm stgcn  (정규화 좌표, ST-GCN)
"""

import sys

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn

from src.boxingvi_loader import CLASSES, VideoData, normalize
from src.split import FOLDS, load_fold
from src.stgcn import STGCN

DATA_DIR = "dataset"
SEEDS = [0, 1, 2]
EPOCHS = 30
BATCH_SIZE = 256
LR = 2e-3
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class CNN1D(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(35),  # 17관절 x (x, y) + mask
            nn.Conv1d(35, hidden, 5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, len(CLASSES)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = x[:, -1:]
        h = self.net(x) * mask
        return self.head(h.sum(-1) / mask.sum(-1))  # 유효 프레임만 평균


def to_tensors(videos: list[VideoData], use_norm: bool) -> tuple[torch.Tensor, torch.Tensor]:
    xs = []
    for v in videos:
        sk = normalize(v.skeleton, v.mask) if use_norm else v.skeleton
        flat = sk.reshape(len(sk), sk.shape[1], -1)
        xs.append(np.concatenate([flat, v.mask[..., None]], axis=-1).transpose(0, 2, 1))
    x = torch.tensor(np.concatenate(xs), dtype=torch.float32)
    y = torch.tensor(np.concatenate([v.labels for v in videos]), dtype=torch.long)
    return x, y


def train_model(x: torch.Tensor, y: torch.Tensor, seed: int, model_name: str = "cnn") -> nn.Module:
    torch.manual_seed(seed)
    model = (STGCN(len(CLASSES)) if model_name == "stgcn" else CNN1D()).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    weight = len(y) / (len(CLASSES) * torch.bincount(y, minlength=len(CLASSES)))
    loss_fn = nn.CrossEntropyLoss(weight=weight.to(DEVICE))
    x, y = x.to(DEVICE), y.to(DEVICE)

    model.train()
    for _ in range(EPOCHS):  # 검증 점수로 epoch를 고르지 않고 고정
        for idx in torch.randperm(len(y)).to(DEVICE).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss_fn(model(x[idx]), y[idx]).backward()
            optimizer.step()
    return model.eval()


def train_predict(
    x: torch.Tensor, y: torch.Tensor, x_val: torch.Tensor, seed: int, model_name: str = "cnn"
) -> np.ndarray:
    model = train_model(x, y, seed, model_name)
    with torch.no_grad():
        return model(x_val.to(DEVICE)).argmax(1).cpu().numpy()


def scores(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    return accuracy_score(y, pred), f1_score(y, pred, average="macro")


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in ("raw", "norm") or sys.argv[2] not in ("cnn", "stgcn"):
        sys.exit(__doc__)
    use_norm, model_name = sys.argv[1] == "norm", sys.argv[2]

    data = []
    for k in range(len(FOLDS)):
        train, val = load_fold(DATA_DIR, k)
        data.append((*to_tensors(train, use_norm), *to_tensors(val, use_norm)))
    y_all = np.concatenate([d[3].numpy() for d in data])
    preds = [[train_predict(x, y, xv, s, model_name) for x, y, xv, _ in data] for s in SEEDS]

    for k, d in enumerate(data):
        acc, f1 = np.mean([scores(d[3].numpy(), p[k]) for p in preds], axis=0)
        print(f"fold {k} {FOLDS[k]}: acc={acc:.3f} macro F1={f1:.3f}")

    total = np.array([scores(y_all, np.concatenate(p)) for p in preds])
    for s, (acc, f1) in zip(SEEDS, total):
        print(f"전체 (seed {s}): acc={acc:.3f} macro F1={f1:.3f}")
    print(f"전체 평균: acc={total[:, 0].mean():.3f} macro F1={total[:, 1].mean():.3f}")

    y_rep = np.tile(y_all, len(SEEDS))
    p_rep = np.concatenate([np.concatenate(p) for p in preds])
    for name, f in zip(CLASSES, f1_score(y_rep, p_rep, average=None)):
        print(f"  {name:15s} F1={f:.3f}")
    print("혼동 행렬 (행=정답, 열=예측, 행 기준 %):")
    print((confusion_matrix(y_rep, p_rep, normalize="true") * 100).round().astype(int))


if __name__ == "__main__":
    main()
