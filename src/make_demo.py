"""펀치마다 클립 2개를 무작위로 뽑아 관절 움직임과 예측을 GIF로 만든다.

예측은 5-fold에서 그 클립의 영상을 학습하지 않은 모델로 한다. 제목 색: 초록=정답, 빨강=오답.
실행: python -m src.make_demo
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from src.boxingvi_loader import CLASSES, normalize
from src.split import FOLDS, load_fold
from src.stgcn import EDGES
from src.train_baseline import DATA_DIR, to_tensors, train_predict

OUT = "docs/demo.gif"
ROWS = 2
FPS = 10  # 원본(약 24~30fps)보다 느리게 재생
ASPECT = 16 / 9  # 0~1 좌표를 원래 화면 비율로 되돌림
RIGHT_ARM, LEFT_ARM = [6, 8, 10], [5, 7, 9]


def main() -> None:
    skeleton, mask, label, pred, name = [], [], [], [], []
    for k in range(len(FOLDS)):
        train, val = load_fold(DATA_DIR, k)
        x_val, y_val = to_tensors(val, use_norm=True)
        pred.append(train_predict(*to_tensors(train, use_norm=True), x_val, seed=0))
        label.append(y_val.numpy())
        for v in val:
            sk = v.skeleton * [ASPECT, 1]
            skeleton.append(normalize(sk, v.mask))
            mask.append(v.mask)
            name += [v.name] * len(v.labels)
    skeleton, mask, label, pred = map(np.concatenate, (skeleton, mask, label, pred))
    print(f"전체 정확도 (seed 0): {(label == pred).mean():.3f}")

    rng = np.random.default_rng(0)
    picks = np.stack([rng.choice(np.where(label == c)[0], ROWS, replace=False) for c in range(len(CLASSES))], 1)

    fig, axes = plt.subplots(ROWS, len(CLASSES), figsize=(12, 5.6))
    lines = []
    for ax, i in zip(axes.flat, picks.flat):
        ok = label[i] == pred[i]
        ax.set_title(f"{CLASSES[label[i]]}\npred: {CLASSES[pred[i]]}", color="green" if ok else "red", fontsize=11)
        ax.set(xlim=(-1.5, 1.5), ylim=(2.1, -2.0), aspect="equal", xticks=[], yticks=[], xlabel=name[i])
        body = [ax.plot([], [], color="0.6", lw=2)[0] for _ in EDGES]
        arms = [ax.plot([], [], color=c, lw=3, marker="o", ms=4)[0] for c in ("tab:blue", "tab:orange")]
        lines.append((i, body, arms))
        print(f"{name[i]:4s} 정답 {CLASSES[label[i]]:15s} 예측 {CLASSES[pred[i]]}")
    fig.suptitle("Top: true punch / pred: model trained without this video   (blue = left arm, orange = right arm)", fontsize=10)
    fig.tight_layout()

    def draw(t: int) -> None:
        for i, body, arms in lines:
            joints = skeleton[i, min(t, mask[i].sum() - 1)]  # 짧은 클립은 마지막 자세로 멈춤
            for line, (a, b) in zip(body, EDGES):
                line.set_data(*joints[[a, b]].T)
            for line, arm in zip(arms, (LEFT_ARM, RIGHT_ARM)):
                line.set_data(*joints[arm].T)

    frames = max(mask[i].sum() for i in picks.flat) + 3
    FuncAnimation(fig, draw, frames=frames).save(OUT, writer=PillowWriter(fps=FPS), dpi=80)
    print("저장:", OUT)


if __name__ == "__main__":
    main()
