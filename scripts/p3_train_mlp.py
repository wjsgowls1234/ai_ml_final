# p3_train_mlp.py
# 템플릿과 다른 점: --loss 옵션으로 손실 함수를 골라 비교할 수 있게 함 (기본값 ce = 템플릿과 같음)
#   ce          : CrossEntropy (템플릿 그대로)
#   wce         : 클래스 가중 CrossEntropy. 가중치 = train 라벨 빈도의 역수, 평균이 1이 되게 정규화
#   focal       : Focal loss (gamma = --gamma, 기본 2.0), alpha 없음
#   focal_alpha : Focal loss + 클래스별 alpha (wce와 같은 역빈도 가중치)
# 나머지 하이퍼파라미터(seed 42, batch 16, 30 epoch, Adam lr 0.001, 모델 구조)는 모두 같음.
# 체크포인트: checkpoints/best_mlp_<loss>.pth (ce는 checkpoints/best_mlp.pth에도 저장)
# 로그: logs/<loss>_train.txt
# Val Loss는 손실 함수와 상관없이 비교할 수 있도록 항상 가중치 없는 CrossEntropy로 계산함.
# --model cnn : MLP 대신 1D CNN(ActionCNN)으로 학습 (8번째 실험). 실행 이름 뒤에 _cnn이 붙음. 기본값은 mlp.
# --dropout 0.3 : 은닉층 뒤에 Dropout 추가 (5번째 실험, 실행 이름 wce_do). 기본값 0이면 템플릿과 같은 구조.
# --yaw-norm : 창마다 처음 3프레임의 골반 방향이 같은 쪽을 보도록 세로축으로 회전 (6번째 실험, 실행 이름 뒤에 _yn).
# --z-aug : 학습 때만 z 좌표를 0.6~1.0배로 무작위 축소 (7번째 실험, 실행 이름 뒤에 _za).
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
LOSS_CHOICES = ["ce", "wce", "focal", "focal_alpha"]
MODEL_CHOICES = ["mlp", "cnn"]


# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2, dropout=0.0):
        super().__init__()
        layers = [nn.Flatten(), nn.Linear(input_size, 128), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers += [nn.Linear(128, 64), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(64, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class ActionCNN(nn.Module):
    """1D CNN (8번째 실험): 30프레임을 시간 순서대로 훑으며 이웃한 5프레임의 움직임 패턴을 봄.
    입력은 MLP와 같은 (B, 30, 99)"""

    def __init__(self, in_channels=99, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x.transpose(1, 2))  # (B, 30, 99) → (B, 99, 30)


def build_model(model_type="mlp", num_classes=3, dropout=0.0):
    if model_type == "cnn":
        if dropout > 0:
            raise ValueError("--model cnn에는 dropout 층이 없음")
        return ActionCNN(num_classes=num_classes)
    return ActionMLP(num_classes=num_classes, dropout=dropout)


class FocalLoss(nn.Module):
    """FL = -alpha_t * (1 - p_t)^gamma * log(p_t), 배치 평균"""

    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha if alpha is not None else torch.tensor([]))

    def forward(self, logits, y):
        log_p = F.log_softmax(logits, dim=1).gather(1, y.unsqueeze(1)).squeeze(1)
        p = log_p.exp()
        loss = -((1 - p) ** self.gamma) * log_p
        if self.alpha.numel() > 0:
            loss = loss * self.alpha[y]
        return loss.mean()


def normalize_yaw(X, n_ref=3):
    """몸 방향 정규화: 30프레임 구간마다 앞 n_ref 프레임의 골반 방향(왼쪽 골반 23 - 오른쪽 골반 24)이
    항상 +x 쪽이 되도록 구간 전체를 수직축(y)으로 회전. 몸이 어느 쪽을 보든 같은 모양이 됨.
    구간 안에서 방향이 바뀌는 turn은 회전량이 그대로 남음.
    X: (N, 30, 99) → (N, 30, 99)"""
    P = X.reshape(X.shape[0], X.shape[1], 33, 3).astype(np.float32)
    hip = (P[:, :n_ref, 23] - P[:, :n_ref, 24]).mean(axis=1)  # (N, 3)
    theta = np.arctan2(hip[:, 2], hip[:, 0])  # x-z 평면에서의 각도
    c, s = np.cos(theta)[:, None, None], np.sin(theta)[:, None, None]
    x, z = P[..., 0].copy(), P[..., 2].copy()
    P[..., 0] = x * c + z * s
    P[..., 2] = -x * s + z * c
    return P.reshape(X.shape)


def inverse_freq_weights(y_train, num_classes):
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    w = 1.0 / counts
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32), counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss", choices=LOSS_CHOICES, default="ce")
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--yaw-norm", action="store_true", help="몸 방향 정규화 (6번째 실험)")
    parser.add_argument("--z-aug", action="store_true",
                        help="깊이 축소 증강 (7번째 실험): 학습 배치마다 샘플별 z를 무작위로 z-min~1.0배")
    parser.add_argument("--z-min", type=float, default=0.6)
    parser.add_argument("--model", choices=MODEL_CHOICES, default="mlp", help="cnn = 1D CNN (8번째 실험)")
    args = parser.parse_args()
    run_name = (args.loss + ("_do" if args.dropout > 0 else "") + ("_yn" if args.yaw_norm else "")
                + ("_za" if args.z_aug else "") + ("_cnn" if args.model == "cnn" else ""))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(msg=""):
        print(msg)
        log_lines.append(msg)

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    log(f"Device: {device}")
    log(f"Dropout: {args.dropout}")
    log(f"Loss: {args.loss}" + (f" (gamma={args.gamma})" if args.loss.startswith("focal") else ""))

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")
    if args.yaw_norm:
        X_train, X_val = normalize_yaw(X_train), normalize_yaw(X_val)
        log("Yaw normalization: on")
    if args.z_aug:
        log(f"Z-scale augmentation: on (z x U({args.z_min}, 1.0), train only)")

    num_classes = 3
    weights, counts = inverse_freq_weights(y_train.astype(int), num_classes)
    log(f"Train counts per class: {counts.astype(int).tolist()}")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model
    model = build_model(args.model, num_classes, args.dropout).to(device)
    if args.model != "mlp":
        log(f"Model: {args.model} ({sum(p.numel() for p in model.parameters()):,} params)")

    if args.loss == "ce":
        criterion = nn.CrossEntropyLoss()
    elif args.loss == "wce":
        log(f"Class weights: {[round(v, 3) for v in weights.tolist()]}")
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    elif args.loss == "focal":
        criterion = FocalLoss(gamma=args.gamma).to(device)
    else:  # focal_alpha
        log(f"Focal alpha: {[round(v, 3) for v in weights.tolist()]}")
        criterion = FocalLoss(gamma=args.gamma, alpha=weights).to(device)
    val_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    ckpt_path = MODEL_DIR / f"best_mlp_{run_name}.pth"
    best_val_acc = -1.0
    best_epoch = 0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            if args.z_aug:
                # 단안 영상에서 깊이(z) 보폭이 작게 잡히는 상황을 흉내 냄 (학습 때만)
                X = X.view(X.shape[0], X.shape[1], 33, 3).clone()
                scale = torch.empty(X.shape[0], 1, 1, device=device).uniform_(args.z_min, 1.0)
                X[..., 2] = X[..., 2] * scale
                X = X.view(X.shape[0], X.shape[1], 99)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = val_criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        log(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss(CE): {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), ckpt_path)
            if args.loss == "ce" and args.dropout == 0 and args.model == "mlp":
                torch.save(model.state_dict(), MODEL_DIR / "best_mlp.pth")

    log("\nTraining completed.")
    log(f"Best validation accuracy: {best_val_acc:.3f} (epoch {best_epoch})")
    log(f"Checkpoint: {ckpt_path.relative_to(ROOT)}")

    log_path = LOG_DIR / f"{run_name}_train.txt"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"Log saved: {log_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
