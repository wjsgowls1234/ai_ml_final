"""Evaluate a trained checkpoint on the validation set.

사용: python eval_baseline.py --loss {ce, wce, focal, focal_alpha}   (기본 ce)
  checkpoints/best_mlp_<loss>.pth 를 불러옴 (ce에서 그 파일이 없으면 checkpoints/best_mlp.pth)
출력: overall accuracy, 클래스별 n / correct / recall / precision / F1, macro F1, 혼동 행렬
      (행 = 정답, 열 = 예측). logs/<loss>_eval.txt 에도 저장.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.p3_train_mlp import LOSS_CHOICES, MODEL_CHOICES, build_model, normalize_yaw  # noqa: E402

DATA_DIR = ROOT / "data" / "dataset"
LOG_DIR = ROOT / "logs"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss", choices=LOSS_CHOICES, default="ce")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--yaw-norm", action="store_true")
    parser.add_argument("--z-aug", action="store_true", help="체크포인트 이름용 (평가 때는 증강 없음)")
    parser.add_argument("--model", choices=MODEL_CHOICES, default="mlp")
    args = parser.parse_args()

    run_name = (args.loss + ("_do" if args.dropout > 0 else "") + ("_yn" if args.yaw_norm else "")
                + ("_za" if args.z_aug else "") + ("_cnn" if args.model == "cnn" else ""))
    ckpt = ROOT / "checkpoints" / f"best_mlp_{run_name}.pth"
    if not ckpt.exists() and run_name == "ce":
        ckpt = ROOT / "checkpoints" / "best_mlp.pth"

    lines = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    labels = json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8"))
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    k = len(names)

    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy").astype(int)
    if args.yaw_norm:
        X_val = normalize_yaw(X_val)

    model = build_model(args.model, 3, args.dropout)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X_val, dtype=torch.float32)).argmax(1).numpy()

    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_val, pred):
        cm[t, p] += 1

    log(f"Loss: {run_name}")
    log(f"Checkpoint: {ckpt.relative_to(ROOT)}")
    log(f"Val samples: {len(y_val)}  X_val shape: {X_val.shape}")
    log(f"Overall accuracy: {(pred == y_val).mean():.3f} ({(pred == y_val).sum()}/{len(y_val)})\n")

    log(f"{'class':<10}{'n':>4}{'correct':>9}{'recall':>9}{'precision':>11}{'F1':>8}")
    f1s = []
    for i, n in enumerate(names):
        support = cm[i].sum()
        rec = cm[i, i] / support if support else float("nan")
        prec = cm[i, i] / cm[:, i].sum() if cm[:, i].sum() else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        log(f"{n:<10}{support:>4}{cm[i, i]:>9}{rec:>9.3f}{prec:>11.3f}{f1:>8.3f}")
    log(f"\nMacro F1: {np.nanmean(f1s):.3f}")

    log("\nConfusion matrix (rows = true, cols = predicted):")
    w = max(len(n) for n in names) + 2
    log(" " * w + "".join(f"{n:>{w}}" for n in names))
    for i, n in enumerate(names):
        log(f"{n:<{w}}" + "".join(f"{v:>{w}}" for v in cm[i]))

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out = LOG_DIR / f"{run_name}_eval.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nLog saved: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
