"""
find_segments.py
런웨이 쇼 영상 한 편 전체에서 walking / pose / turn "후보" 구간을 찾아 CSV로 저장합니다.
여기서 나온 구간은 정답이 아니라 후보예요. 영상을 보면서 시작/끝과 class를 직접 고친 뒤
cut_clips.py로 잘라 쓰면 됩니다.

판단 규칙 (프레임마다)
  1) 사람이 안 잡힘 / 머리~발목이 화면에 다 안 나옴 / 장면 전환 근처  -> 제외
  2) 1초 동안 상체(어깨+골반) 방향이 TURN_NET_DEG 이상 돌아감            -> turn
  3) 두 발목 사이 벡터의 변화 속도가 WALK_FOOT_SPEED 이상               -> walking
  4) 나머지 (발이 거의 고정)                                            -> pose
  그다음 짧은 창으로 다수결 평활을 하고, MIN_LEN보다 짧은 구간은 버립니다.
  발목/어깨 값은 MediaPipe world 좌표(골반 기준, 미터 단위)를 써서 카메라가 따라 움직여도 영향이 적어요.

사용 예 (conda activate runway 후)
  python find_segments.py --video D:/videos/vs2024_show.mp4
  python find_segments.py --video D:/videos/vs2024_show.mp4 --start 5:45 --end 20:00
  python find_segments.py --video D:/videos/vs2024_show.mp4 --preview   # 라벨이 찍힌 확인용 영상도 저장

  처음 실행할 때 MediaPipe 결과를 <이름>_features.npz로 저장해 둬요.
  임계값만 바꿔 다시 돌리면 이 파일을 재사용해서 몇 초 만에 끝납니다.
  (--start/--end를 바꿨거나 처음부터 다시 뽑고 싶으면 --redo)

출력 (--out_dir, 기본 ./segments_out)
  <이름>_segments.csv   : video, year, class, start, end, duration_s, agree, note, keep
                          agree = 구간 안에서 평활 전 프레임 판단이 구간 class와 같은 비율 (낮을수록 애매)
                          keep  = 비워두면 사용, x 를 적으면 cut_clips.py가 건너뜀
  <이름>_features.npz   : MediaPipe 결과 캐시
  <이름>_preview.mp4    : --preview를 줬을 때만
"""
import argparse
import csv
import os
import re

import cv2
import numpy as np

# ===================== 조정 가능한 값 =====================
STEP = 2                 # 몇 프레임마다 한 번 분석할지 (30fps 영상에서 2면 초당 15번)
RESIZE_W = 640           # 분석용으로 줄일 가로 크기 (속도용, 정확도 영향 거의 없음)

CUT_TH = 0.6             # 장면 전환 판정: 이전 분석 프레임과 색 히스토그램 상관이 이 값보다 낮으면 컷
CUT_MARGIN_S = 0.3       # 컷 앞뒤로 이 시간(초)은 버림

VIS_TH = 0.5             # 코·양 발목 visibility 최소값 (하체 잘림 방지)
MIN_BODY_H = 0.25        # 화면 높이 대비 사람 키(코~발목) 최소 비율. 너무 멀리 있는 사람 제외
CENTER_X = (0.2, 0.8)    # 골반 x 위치가 이 범위 안일 때만 사용. 화면 가장자리 관객이 잡히는 것 방지
MIN_LEG = 0.35           # (발목 y - 골반 y) / 사람 키 최소값. 앉아 있는 관객, 상반신 클로즈업 제외

WALK_FOOT_SPEED = 0.35   # 두 발목 사이 벡터의 변화 속도 (m/s). 이보다 크면 walking
TURN_NET_DEG = 60.0      # TURN_WIN_S 동안 어깨+골반 방향이 실제로 돌아간 각도(도). 이 이상이면 turn
TURN_WIN_S = 1.0         # 위 각도를 재는 창 길이(초). 떨림은 +/-로 상쇄되고 진짜 회전만 남음
FLIP_DEG = 100.0         # 한 번에 이보다 크게 바뀌면 MediaPipe 좌우 뒤집힘으로 보고 무시

SMOOTH_S = 0.4           # 속도 값 평활 창 (초)
LABEL_SMOOTH_S = 0.5     # 라벨 다수결 창 (초)
MIN_LEN = {"walking": 1.0, "pose": 1.0, "turn": 0.5}  # 이보다 짧은 후보는 버림 (초)
TURN_CLIP_MIN = 1.5      # 이보다 짧은 turn은 note에 표시
LOW_AGREE = 0.7          # agree가 이보다 낮으면 note에 '애매' 표시
# ==========================================================

CLASSES = ["walking", "pose", "turn"]
L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK, NOSE = 11, 12, 23, 24, 25, 26, 27, 28, 0


# ---------------------------------------------------------------- 시간 변환
def parse_time(s):
    """'5:45', '05:45.2', '1:02:03', '345.2' -> 초"""
    if s is None or str(s).strip() == "":
        return None
    parts = [float(p) for p in str(s).strip().split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def fmt_time(sec):
    m, s = divmod(sec, 60)
    h, m = divmod(int(m), 60)
    return f"{h}:{m:02d}:{s:04.1f}" if h else f"{m:02d}:{s:04.1f}"


# ---------------------------------------------------------------- 1단계: MediaPipe
def extract(video, start_s, end_s, step):
    import mediapipe as mp

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없어요: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(round((start_s or 0) * fps))
    f1 = int(round(end_s * fps)) if end_s else n_total
    if f0 > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                  smooth_landmarks=True, min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)

    T, WORLD, IMG, CUT = [], [], [], []
    prev_hist = None
    fi = f0
    n_steps = max(1, (f1 - f0) // step)
    print(f"[1/2] MediaPipe 분석: {fmt_time(f0 / fps)} ~ {fmt_time(f1 / fps)}, fps={fps:.2f}, 분석 프레임 약 {n_steps}개")
    while fi < f1:
        ok, frame = cap.read()
        if not ok:
            break
        for _ in range(step - 1):        # 건너뛸 프레임은 디코딩만 하고 버림
            cap.grab()
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (RESIZE_W, int(h * RESIZE_W / w)))

        # 장면 전환 감지 (HSV 히스토그램 상관)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        cut = prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) < CUT_TH
        prev_hist = hist

        res = pose.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            world = np.array([[l.x, l.y, l.z] for l in res.pose_world_landmarks.landmark], np.float32)
            img = np.array([[l.x, l.y, l.visibility] for l in res.pose_landmarks.landmark], np.float32)
        else:
            world = np.full((33, 3), np.nan, np.float32)
            img = np.full((33, 3), np.nan, np.float32)

        T.append(fi / fps); WORLD.append(world); IMG.append(img); CUT.append(cut)
        k = len(T)
        if k % 500 == 0:
            print(f"   {k}/{n_steps} ({fmt_time(fi / fps)})")
        fi += step
    cap.release()
    return dict(t=np.array(T), world=np.array(WORLD), img=np.array(IMG),
                cut=np.array(CUT), fps=fps, step=step)


# ---------------------------------------------------------------- 2단계: 규칙
def moving_avg(x, n):
    if n <= 1:
        return x
    x = np.nan_to_num(x, nan=0.0)
    return np.convolve(x, np.ones(n) / n, mode="same")


def mode_filter(labels, n):
    """labels: int 배열 (-1=제외). 유효 프레임끼리만 다수결."""
    out = labels.copy()
    half = n // 2
    for i in range(len(labels)):
        if labels[i] < 0:
            continue
        win = labels[max(0, i - half): i + half + 1]
        win = win[win >= 0]
        out[i] = np.bincount(win, minlength=3).argmax()
    return out


def compute(feat):
    t, world, img, cut = feat["t"], feat["world"], feat["img"], feat["cut"]
    dt = float(feat["step"]) / float(feat["fps"])
    n = len(t)

    # --- 유효 프레임: 검출됨 + 전신 + 컷 근처 아님
    detected = ~np.isnan(world[:, 0, 0])
    vis_ok = np.nan_to_num(img[:, [NOSE, L_ANK, R_ANK], 2]).min(axis=1) >= VIS_TH
    inside = np.all((img[:, [NOSE, L_ANK, R_ANK], :2] > 0.0) & (img[:, [NOSE, L_ANK, R_ANK], :2] < 1.0), axis=(1, 2))
    body_h = img[:, [L_ANK, R_ANK], 1].max(axis=1) - img[:, NOSE, 1]
    big_enough = np.nan_to_num(body_h) >= MIN_BODY_H
    hip_y = img[:, [L_HIP, R_HIP], 1].mean(axis=1)
    hip_x = img[:, [L_HIP, R_HIP], 0].mean(axis=1)
    knee_y = img[:, [L_KNEE, R_KNEE], 1].mean(axis=1)
    ank_y = img[:, [L_ANK, R_ANK], 1].mean(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        standing = ((ank_y - hip_y) / body_h >= MIN_LEG) & (knee_y > hip_y) & (ank_y > knee_y)
    centered = (hip_x >= CENTER_X[0]) & (hip_x <= CENTER_X[1])
    near_cut = np.zeros(n, bool)
    m = max(1, int(round(CUT_MARGIN_S / dt)))
    for i in np.where(cut)[0]:
        near_cut[max(0, i - m): i + m + 1] = True
    valid = detected & vis_ok & inside & big_enough & standing & centered & ~near_cut

    # --- 걷기 신호: 두 발목 사이 벡터가 얼마나 빨리 변하나 (m/s)
    feet = world[:, L_ANK] - world[:, R_ANK]
    foot_speed = np.r_[0, np.linalg.norm(np.diff(feet, axis=0), axis=1) / dt]
    foot_speed[~valid] = 0
    foot_speed[np.r_[False, ~valid[:-1]]] = 0       # 무효 직후 첫 프레임의 점프 제거

    # --- 턴 신호: 어깨+골반 좌우 방향(수평면)이 창 안에서 실제로 돌아간 각도 (도)
    v = (world[:, R_SH] - world[:, L_SH]) + (world[:, R_HIP] - world[:, L_HIP])
    yaw = np.degrees(np.arctan2(v[:, 2], v[:, 0]))
    dyaw = np.r_[0, (np.diff(yaw) + 180) % 360 - 180]
    dyaw[np.abs(dyaw) > FLIP_DEG] = 0                # 좌우 뒤집힘 무시
    dyaw[~valid] = 0
    dyaw[np.r_[False, ~valid[:-1]]] = 0
    cum = np.cumsum(dyaw)
    h = max(1, int(round(TURN_WIN_S / dt / 2)))
    yaw_s = np.zeros(n)
    if n > 2 * h:
        yaw_s[h:n - h] = np.abs(cum[2 * h:] - cum[:n - 2 * h])

    k = max(1, int(round(SMOOTH_S / dt)))
    foot_s = moving_avg(foot_speed, k)

    raw = np.full(n, -1)
    raw[valid] = 1                                   # pose
    raw[valid & (foot_s >= WALK_FOOT_SPEED)] = 0     # walking
    raw[valid & (yaw_s >= TURN_NET_DEG)] = 2       # turn (가장 우선)

    lab = mode_filter(raw, max(1, int(round(LABEL_SMOOTH_S / dt))) | 1)

    # --- 연속 구간 묶기
    segs = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and lab[j + 1] == lab[i] and t[j + 1] - t[j] < 3 * dt:
            j += 1
        if lab[i] >= 0:
            cls = CLASSES[lab[i]]
            s, e = t[i], t[j] + dt
            if e - s >= MIN_LEN[cls]:
                agree = float(np.mean(raw[i:j + 1] == lab[i]))
                notes = []
                if cls == "turn" and e - s < TURN_CLIP_MIN:
                    notes.append(f"{TURN_CLIP_MIN}초 미만 턴")
                if agree < LOW_AGREE:
                    notes.append("판단 애매")
                segs.append(dict(cls=cls, start=s, end=e, agree=agree, note=", ".join(notes)))
        i = j + 1
    return segs, lab, foot_s, yaw_s, valid


# ---------------------------------------------------------------- 확인용 영상
def write_preview(video, feat, lab, foot_s, yaw_s, path):
    cap = cv2.VideoCapture(video)
    fps, step, t = feat["fps"], int(feat["step"]), feat["t"]
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t[0] * fps)))
    out = None
    colors = {-1: (128, 128, 128), 0: (80, 200, 80), 1: (60, 160, 255), 2: (60, 60, 230)}
    names = {-1: "skip", 0: "walking", 1: "pose", 2: "turn"}
    print(f"   확인용 영상 저장 중: {path}")
    for i in range(len(t)):
        ok, frame = cap.read()
        if not ok:
            break
        for _ in range(step - 1):
            cap.grab()
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (RESIZE_W, int(h * RESIZE_W / w)))
        if out is None:
            out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps / step, small.shape[1::-1])
        pts = feat["img"][i]
        if not np.isnan(pts[0, 0]):
            for k in (NOSE, L_SH, R_SH, L_HIP, R_HIP, L_ANK, R_ANK):
                cv2.circle(small, (int(pts[k, 0] * small.shape[1]), int(pts[k, 1] * small.shape[0])), 4, (255, 255, 255), -1)
        c = colors[int(lab[i])]
        cv2.rectangle(small, (0, 0), (small.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(small, f"{fmt_time(t[i])}  {names[int(lab[i])]}  foot={foot_s[i]:.2f}m/s  turn={yaw_s[i]:.0f}deg/1s",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
        out.write(small)
    cap.release()
    if out is not None:
        out.release()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--year", help="생략하면 파일 이름의 20xx를 사용")
    ap.add_argument("--start", help="분석 시작 시각 (예: 5:45)")
    ap.add_argument("--end", help="분석 끝 시각 (예: 20:00)")
    ap.add_argument("--step", type=int, default=STEP)
    ap.add_argument("--out_dir", default="segments_out")
    ap.add_argument("--redo", action="store_true", help="저장된 MediaPipe 결과를 무시하고 다시 뽑기")
    ap.add_argument("--preview", action="store_true", help="라벨이 찍힌 확인용 영상 저장")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(a.video))[0]
    year = a.year or (re.search(r"20\d\d", name).group(0) if re.search(r"20\d\d", name) else "")
    feat_path = os.path.join(a.out_dir, f"{name}_features.npz")

    if os.path.exists(feat_path) and not a.redo:
        print(f"[1/2] 저장된 MediaPipe 결과 사용: {feat_path}  (다시 뽑으려면 --redo)")
        feat = dict(np.load(feat_path))
    else:
        feat = extract(a.video, parse_time(a.start), parse_time(a.end), a.step)
        np.savez_compressed(feat_path, **feat)

    print("[2/2] 규칙으로 후보 구간 찾는 중")
    segs, lab, foot_s, yaw_s, valid = compute(feat)

    csv_path = os.path.join(a.out_dir, f"{name}_segments.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video", "year", "class", "start", "end", "duration_s", "agree", "note", "keep"])
        for s in segs:
            w.writerow([os.path.abspath(a.video), year, s["cls"], fmt_time(s["start"]), fmt_time(s["end"]),
                        f"{s['end'] - s['start']:.1f}", f"{s['agree']:.2f}", s["note"], ""])

    total = len(feat["t"])
    print(f"\n유효 프레임 비율: {valid.mean() * 100:.0f}%  (전신 단독 샷이 아닌 부분은 제외됨)")
    for c in CLASSES:
        ss = [s for s in segs if s["cls"] == c]
        print(f"  {c:8s}: {len(ss):3d}개, 총 {sum(s['end'] - s['start'] for s in ss):6.1f}초")
    print(f"CSV 저장: {csv_path}")

    if a.preview:
        write_preview(a.video, feat, lab, foot_s, yaw_s, os.path.join(a.out_dir, f"{name}_preview.mp4"))
    if total == 0:
        print("분석된 프레임이 없어요. --start/--end를 확인해 주세요.")


if __name__ == "__main__":
    main()
