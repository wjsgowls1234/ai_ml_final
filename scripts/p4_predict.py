# p4_predict.py  (4단계: 처음 보는 테스트 영상으로 평가 + 데모 영상 만들기)
#
# 템플릿과 다른 점
#  - 템플릿은 영상 전체를 라벨 하나로 예측함. 여기서는 영상 안에 walking/pose/turn이 이어지므로
#    프레임마다(그 프레임을 가운데로 하는 30프레임 구간으로) 예측함.
#  - 정답 구간 CSV와 비교해 Acc, 클래스별 Precision/Recall/F1, Macro F1, 혼동행렬을 계산하고
#    학습한 모델 8개(ce, wce, focal, focal_alpha, wce_do, wce_yn, wce_yn_za, wce_yn_cnn)를 같은 테스트 영상으로 비교함.
#  - 데모용 MP4: 원본 영상 + MediaPipe 2D 스켈레톤 + 예측/정답 라벨 + 클래스 확률 막대.
#
# 실행 (final_project 폴더에서, runway 환경):
#   python scripts/p4_predict.py
#   (키포인트가 없으면 p1_1과 같은 설정으로 먼저 추출해 data/test_keypoints/에 저장함)
#
# 입력
#   data/test_videos/test_video.mp4            직접 찍은 테스트 영상
#   data/test_keypoints/test_video_labels.csv  정답 구간 (start_frame,end_frame,label,note)
#                                              label이 ignore인 구간은 평가에서 뺌 (동작 경계)
# 출력
#   data/test_keypoints/test_video.npz         키포인트 (없을 때만 새로 만듦)
#   results/test_<model>.txt                   모델별 평가 결과
#   results/test_summary.csv                   모델 비교표
#   results/test_segments.csv                  구간(note)별 정확도 (예: 앞모습/뒷모습 걷기)
#   results/demo_<demo-model>.mp4              데모 영상
#   --smooth N 을 주면 프레임별 확률을 앞뒤 N프레임 이동평균으로 부드럽게 한 뒤 판단 (후처리).
#   이때 결과 파일 이름 뒤에 _smoothN 이 붙어 스무딩 전 결과를 덮어쓰지 않음.
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.p3_train_mlp import build_model, normalize_yaw  # noqa: E402

DATA_DIR = ROOT / "data" / "dataset"
CKPT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
SEQ_LENGTH = 30
HALF = SEQ_LENGTH // 2

# 실험 이름 → 모델 생성 옵션 (wce_do만 dropout 레이어가 있음)
MODELS = {
    "ce": {},
    "wce": {},
    "focal": {},
    "focal_alpha": {},
    "wce_do": {"dropout": 0.3},
    "wce_yn": {"yaw_norm": True},  # 6번째 실험: 몸 방향 정규화 (입력에도 같은 정규화 적용)
    "wce_yn_za": {"yaw_norm": True},  # 7번째 실험: + 깊이 축소 증강 (학습 때만, 예측은 wce_yn과 같음)
    "wce_yn_cnn": {"yaw_norm": True, "model_type": "cnn"},  # 8번째 실험: wce_yn에서 모델만 1D CNN으로 바꿈
}

CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
]
LEFT = {11, 13, 15, 23, 25, 27, 29, 31}
CLASS_COLORS = {"walking": (80, 200, 80), "pose": (60, 170, 255), "turn": (230, 120, 230)}  # BGR


# ---------------------------------------------------------------------------
# 1) 키포인트 읽기
# ---------------------------------------------------------------------------
def load_keypoints(npz_path):
    """returns motion (T,33,3) world 좌표, frames (T,) 원본 영상 프레임 번호, img2d {frame: (33,3)}"""
    z = np.load(npz_path, allow_pickle=True)
    df = pd.DataFrame(z["data"], columns=["frame", "landmark", "x", "y", "z", "visibility"])
    frames, motion = [], []
    for f, g in df.groupby("frame"):
        frames.append(int(f))
        motion.append(g.sort_values("landmark")[["x", "y", "z"]].values.astype(np.float32))
    img2d = {}
    if "image" in z.files and len(z["image"]):
        im = np.asarray(z["image"], dtype=np.float64)
        for f in np.unique(im[:, 0]).astype(int):
            r = im[im[:, 0] == f]
            img2d[int(f)] = r[np.argsort(r[:, 1])][:, 2:5]
    return np.stack(motion), np.array(frames), img2d


def load_labels(csv_path, n_frames):
    """프레임별 정답 라벨 (구간 밖이나 ignore는 None)과 구간 설명(note)"""
    gt = [None] * n_frames
    note = [""] * n_frames
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            a, b = int(row["start_frame"]), int(row["end_frame"])
            lab = row["label"].strip()
            for t in range(a, min(b, n_frames - 1) + 1):
                gt[t] = None if lab == "ignore" else lab
                note[t] = row.get("note", "").strip()
    return gt, note


# ---------------------------------------------------------------------------
# 2) 프레임별 예측: 각 프레임을 가운데로 하는 30프레임 구간 (stride 1)
# ---------------------------------------------------------------------------
def predict_per_frame(model, motion, frames, n_video_frames, yaw_norm=False):
    """returns probs (n_video_frames, C) — 예측할 수 없는 프레임(앞뒤 15프레임, 미검출)은 NaN"""
    T = len(motion)
    windows = np.stack([motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
                        for s in range(0, T - SEQ_LENGTH + 1)])
    if yaw_norm:
        windows = normalize_yaw(windows)
    with torch.no_grad():
        p = torch.softmax(model(torch.tensor(windows, dtype=torch.float32)), 1).numpy()
    probs = np.full((n_video_frames, p.shape[1]), np.nan, dtype=np.float32)
    for s in range(len(windows)):
        center = frames[s + HALF]  # 구간 가운데 프레임의 원본 번호
        probs[center] = p[s]
    return probs


def smooth_probs(probs, n):
    """앞뒤 n프레임(총 2n+1) 이동평균. NaN(예측 없음) 프레임은 평균에서 빼고, 원래 NaN인 프레임은 그대로 NaN"""
    if n <= 0:
        return probs
    out = np.full_like(probs, np.nan)
    valid = ~np.isnan(probs).any(1)
    for t in np.where(valid)[0]:
        a, b = max(0, t - n), min(len(probs), t + n + 1)
        w = probs[a:b][valid[a:b]]
        out[t] = w.mean(0)
    return out


def metrics(y_true, y_pred, names):
    k = len(names)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    rows = []
    for i in range(k):
        sup = cm[i].sum()
        rec = cm[i, i] / sup if sup else float("nan")
        prec = cm[i, i] / cm[:, i].sum() if cm[:, i].sum() else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (sup and cm[:, i].sum() and prec + rec > 0) else 0.0
        rows.append((names[i], sup, cm[i, i], rec, prec, f1))
    acc = np.trace(cm) / cm.sum()
    macro = float(np.mean([r[5] for r in rows if r[1] > 0]))
    return acc, macro, rows, cm


# ---------------------------------------------------------------------------
# 3) 데모 영상
# ---------------------------------------------------------------------------
def make_demo(video_path, out_path, probs, gt, names, img2d, model_name):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = None
    t = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if writer is None:
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        s = max(1.0, h / 720)  # 글자 크기 배율

        lm = img2d.get(t)
        if lm is not None:
            px = [(int(x * w), int(y * h)) for x, y, _ in lm]
            for a, b in CONNECTIONS:
                col = (255, 150, 60) if (a in LEFT and b in LEFT) else (50, 130, 255)
                cv2.line(frame, px[a], px[b], col, max(2, int(3 * s)), cv2.LINE_AA)
            for x, y in px[11:]:
                cv2.circle(frame, (x, y), max(3, int(4 * s)), (0, 255, 255), -1, cv2.LINE_AA)

        # 상단 정보 패널
        pad = int(12 * s)
        cv2.rectangle(frame, (0, 0), (w, int(170 * s)), (0, 0, 0), -1)
        p = probs[t]
        if np.isnan(p).any():
            pred_txt, pred_col = "PRED: -", (200, 200, 200)
        else:
            pi = int(p.argmax())
            pred_txt, pred_col = f"PRED: {names[pi].upper()}", CLASS_COLORS.get(names[pi], (255, 255, 255))
        cv2.putText(frame, pred_txt, (pad, int(50 * s)), cv2.FONT_HERSHEY_SIMPLEX, 1.4 * s, pred_col, int(3 * s), cv2.LINE_AA)
        g = gt[t]
        gt_txt = f"TRUE: {g.upper()}" if g else "TRUE: (boundary)"
        mark = ""
        if g and not np.isnan(p).any():
            mark = "  O" if names[int(p.argmax())] == g else "  X"
        mark_col = (80, 220, 80) if mark.strip() == "O" else (60, 60, 255)
        cv2.putText(frame, gt_txt, (pad, int(95 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, (230, 230, 230), int(2 * s), cv2.LINE_AA)
        if mark:
            (tw, _), _ = cv2.getTextSize(gt_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, int(2 * s))
            cv2.putText(frame, mark, (pad + tw, int(95 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, mark_col, int(3 * s), cv2.LINE_AA)
        # 확률 막대
        bx, bw, bh = pad, int(w * 0.5), int(14 * s)
        for i, n in enumerate(names):
            y0 = int((112 + i * 19) * s)
            cv2.putText(frame, n, (bx, y0 + bh), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, (220, 220, 220), 1, cv2.LINE_AA)
            x0 = bx + int(80 * s)
            cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + bh), (70, 70, 70), -1)
            if not np.isnan(p).any():
                cv2.rectangle(frame, (x0, y0), (x0 + int(bw * p[i]), y0 + bh), CLASS_COLORS.get(n, (255, 255, 255)), -1)
        cv2.putText(frame, f"model: {model_name}   frame {t}  {t / fps:.1f}s", (pad, h - pad),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
        writer.write(frame)
        t += 1
    cap.release()
    if writer is not None:
        writer.release()


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(ROOT / "data" / "test_videos" / "test_video.mp4"))
    ap.add_argument("--labels", default=str(ROOT / "data" / "test_keypoints" / "test_video_labels.csv"))
    ap.add_argument("--models", nargs="+", default=list(MODELS.keys()))
    ap.add_argument("--demo-model", default="wce", help="데모 영상에 쓸 모델 (none이면 만들지 않음)")
    ap.add_argument("--extract", action="store_true", help="키포인트가 있어도 다시 추출 (영상을 바꿨을 때)")
    ap.add_argument("--smooth", type=int, default=0, help="확률 이동평균 반경(프레임). 0이면 끔")
    args = ap.parse_args()

    video = Path(args.video)
    sfx = f"_smooth{args.smooth}" if args.smooth > 0 else ""
    kp_path = ROOT / "data" / "test_keypoints" / f"{video.stem}.npz"
    if args.extract or not kp_path.exists():
        print(f"키포인트가 없어서 추출합니다 (p1_1과 같은 설정): {video.name}")
        from scripts.p1_1_create_raw_keypoints import extract_3d_keypoints
        kp_path.parent.mkdir(parents=True, exist_ok=True)
        extract_3d_keypoints(str(video), str(kp_path))

    motion, frames, img2d = load_keypoints(kp_path)
    if video.exists():
        cap = cv2.VideoCapture(str(video))
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    else:
        # 레포에는 영상을 올리지 않으므로, 영상이 없으면 키포인트만으로 평가하고 데모 영상은 건너뜀
        n_video = int(max(frames)) + 1
        args.demo_model = "none"
        print(f"영상이 없어 키포인트만으로 평가합니다 (데모 영상 생략): {video}")
    print(f"영상 {n_video}프레임, 사람이 검출된 프레임 {len(frames)}개")
    if len(frames) < n_video:
        print(f"  미검출 {n_video - len(frames)}프레임 → 그 프레임을 가운데로 하는 구간은 예측하지 않음")

    labels = json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8"))
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    gt, note = load_labels(args.labels, n_video)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    summary, seg_rows, all_probs = [], [], {}
    for m in args.models:
        ck = CKPT_DIR / f"best_mlp_{m}.pth"
        if not ck.exists():
            print(f"[건너뜀] 체크포인트 없음: {ck.name}")
            continue
        kw = dict(MODELS.get(m, {}))
        yn = kw.pop("yaw_norm", False)
        model = build_model(num_classes=len(names), **kw)
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        model.eval()
        probs = smooth_probs(predict_per_frame(model, motion, frames, n_video, yaw_norm=yn), args.smooth)
        all_probs[m] = probs

        idx = [t for t in range(n_video) if gt[t] is not None and not np.isnan(probs[t]).any()]
        y_true = [labels[gt[t]] for t in idx]
        y_pred = [int(probs[t].argmax()) for t in idx]
        acc, macro, rows, cm = metrics(y_true, y_pred, names)

        lines = [f"Model: {m}  ({ck.name})", f"Test video: {video.name}",
                 f"평가 프레임: {len(idx)} (경계/미검출/앞뒤 15프레임 제외)",
                 f"Accuracy: {acc:.3f}  Macro F1: {macro:.3f}", "",
                 f"{'class':<10}{'n':>5}{'correct':>9}{'recall':>9}{'precision':>11}{'F1':>8}"]
        for n, sup, c, rec, prec, f1 in rows:
            lines.append(f"{n:<10}{sup:>5}{c:>9}{rec:>9.3f}{prec:>11.3f}{f1:>8.3f}")
        lines += ["", "Confusion matrix (rows = true, cols = predicted):",
                  " " * 10 + "".join(f"{n:>10}" for n in names)]
        for i, n in enumerate(names):
            lines.append(f"{n:<10}" + "".join(f"{v:>10}" for v in cm[i]))
        text = "\n".join(lines)
        print("\n" + text)
        (RESULT_DIR / f"test_{m}{sfx}.txt").write_text(text + "\n", encoding="utf-8")

        summary.append({"model": m, "frames": len(idx), "accuracy": round(acc, 3), "macro_f1": round(macro, 3),
                        **{f"f1_{n}": round(r[5], 3) for n, r in zip(names, rows)}})
        for seg in sorted({note[t] for t in idx}):
            si = [t for t in idx if note[t] == seg]
            ok = sum(names[int(probs[t].argmax())] == gt[t] for t in si)
            seg_rows.append({"model": m, "segment": seg, "true": gt[si[0]], "frames": len(si),
                             "accuracy": round(ok / len(si), 3),
                             "most_predicted": names[np.bincount([int(probs[t].argmax()) for t in si],
                                                                 minlength=len(names)).argmax()]})

    if summary:
        with open(RESULT_DIR / f"test_summary{sfx}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader(); w.writerows(summary)
        with open(RESULT_DIR / f"test_segments{sfx}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(seg_rows[0].keys()))
            w.writeheader(); w.writerows(seg_rows)
        print("\n=== 모델 비교 (테스트 영상) ===")
        for r in summary:
            print(f"{r['model']:<12} Acc {r['accuracy']:.3f}  Macro F1 {r['macro_f1']:.3f}  " +
                  "  ".join(f"{n} {r['f1_' + n]:.3f}" for n in names))
        print("\n=== 구간별 정확도 ===")
        for r in seg_rows:
            print(f"{r['model']:<12} {r['segment']:<28} {r['true']:<8} {r['frames']:>4}f  "
                  f"acc {r['accuracy']:.3f}  (가장 많이 예측: {r['most_predicted']})")

    if args.demo_model != "none" and args.demo_model in all_probs:
        out = RESULT_DIR / f"demo_{args.demo_model}{sfx}.mp4"
        print(f"\n데모 영상 만드는 중 → {out.relative_to(ROOT)}")
        make_demo(video, out, all_probs[args.demo_model], gt, names, img2d,
                  args.demo_model + (f" (smooth {args.smooth})" if args.smooth else ""))
        print("완료")


if __name__ == "__main__":
    main()
