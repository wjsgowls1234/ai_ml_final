"""혼동 행렬 이미지 저장

eval_baseline.py가 만든 logs/<이름>_eval.txt (val)와
p4_predict.py가 만든 results/test_<이름>.txt (test)에서 혼동 행렬을 읽어
results/confusion_matrix_<이름>.png로 저장한다. 왼쪽 val, 오른쪽 test.

python scripts/save_confusion_matrix.py                 # wce_yn, ce
python scripts/save_confusion_matrix.py --names wce focal
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def read_cm(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("Confusion matrix"))
    labels = lines[i + 1].split()
    rows = [lines[i + 2 + r].split() for r in range(len(labels))]
    return labels, np.array([[int(v) for v in r[1:]] for r in rows])


def draw(ax, labels, cm, title):
    ax.imshow(cm, cmap="Blues")
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(c, r, cm[r, c], ha="center", va="center", fontsize=13,
                    color="white" if cm[r, c] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["wce_yn", "ce"])
    args = ap.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    for n in args.names:
        lv, cv = read_cm(ROOT / "logs" / f"{n}_eval.txt")
        lt, ct = read_cm(ROOT / "results" / f"test_{n}.txt")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
        draw(axes[0], lv, cv, f"{n}  val ({cv.sum()} windows)")
        draw(axes[1], lt, ct, f"{n}  test ({ct.sum()} frames)")
        fig.tight_layout()
        out = ROOT / "results" / f"confusion_matrix_{n}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print("saved", out)


if __name__ == "__main__":
    main()
