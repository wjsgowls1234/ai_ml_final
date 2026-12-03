"""
p1_4_body_fix.py  (추가 후처리: 깊이(z) 오차로 생기는 몸 자세 문제 보정)

정면 카메라 한 대로는 깊이(z)를 정확히 알 수 없어서 다음 문제가 생긴다.
  - 팔다리 길이가 프레임마다 늘었다 줄었다 함 (깊이가 흔들리기 때문)
  - 왼쪽/오른쪽 다리를 잠깐 바꿔 잡아서 다리가 꼬임
  - 고개가 뒤로 젖혀짐, 뒤돌아 걸을 때 무릎이 뒤로 꺾임
  - 손이 몸통(골반) 속으로 파고듦
Unity는 관절 '방향'만 따라가므로, 방향을 바로잡으면 캐릭터 자세가 바로잡힌다.

보정 순서 (모두 골반 중심 좌표에서 처리)
  0) 걷는 경로의 좌우 흔들림 줄이기 (런웨이는 일직선)
  1) 좌우 다리 뒤바뀜 바로잡기
  2) z만 강하게 부드럽게 (x, y는 약하게)
  3) 뼈 길이 고정: 길이 = 전체 프레임 중앙값 (방향은 유지. BONE_Z_BLEND로 z 재계산 선택)
  3-0) 두 발의 앞뒤 간격을 영상 속 발 위치(바닥 원근)로 다시 구함 → 놓친 걸음 복원
  3-1) 뒤로 꺾인 무릎을 앞으로 (무릎은 앞으로만 굽는다)
  3-2) 디딘 다리 펴기 (쪼그려 앉은 듯한 자세 방지)
  3-3) 발끝이 뒤를 향하면 앞으로 (뒤돌아 걸을 때 발목 꺾임 방지)
  3-4) 상체 평균 기울기 보정 (카메라 쪽으로 쏠림 방지, 걸을 때 흔들림은 유지)
  4) 고개 각도 제한 (뒤로 젖힘, 앞으로 숙임 모두)
  5) 손이 몸통 안에 들어가면 밖으로 밀어내기
  6) 발 높이 다시 맞추기 (p1_2와 같은 방식)
  7) 걸음 합성: 디딘 발을 땅에 고정, 든 발은 다음 자리로, 골반 높이와 무릎을 다시 계산 → 발 미끄러짐 제거

- 입력: data/processed/{name}_root.npy   (p1_3 결과)
- 출력: data/processed/{name}_fixed.npy, {name}_fixed.png (보정 전 vs 최종 결과 그래프: 뼈 길이, 고개, 손, 발 미끄러짐)
        Unity용 CSV (번호 순서 = Unity의 Select CSV Data 번호):
          {name}_0_raw.csv    MediaPipe 원본 (p1_2의 raw)
          {name}_1_root.csv   앞으로 걷기 (p1_3)
          {name}_2_fixed.csv  보정본 (이 파일)
          {name}_3_lite.csv   가벼운 걸음 합성 (비교용: 원본 걷는 모습은 더 남지만 자세 오차가 남음)
실행: final_project 폴더에서  python scripts/p1_4_body_fix.py [name ...]
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data", "processed")   # p1_2 결과와 같은 폴더 (Unity는 이 폴더 하나만 열면 됨)
KP_DIR = os.path.join(ROOT, "data", "raw_keypoints")
FPS = 23.98

# ---------------- 조절 값 ----------------
SWAP_RATIO = 0.5      # 다리를 바꿨을 때 이전 프레임과의 차이가 이 비율 미만이면 '뒤바뀜'으로 판단
XY_SMOOTH = 5         # x, y 이동평균 창 (프레임)
Z_MEDIAN = 7          # z 중앙값 필터 창
Z_SMOOTH = 9          # z 이동평균 창
BONE_Z_BLEND = 0.0    # 뼈 길이로 z를 다시 계산해 쓸 비율 (0 = 안 씀). 1로 하면 뒤돌아 걸을 때 다리가 앞뒤로 과하게 벌어져서 0을 기본으로 함
Z_CONF = 0.08         # z가 이 값(m)보다 작으면 앞/뒤가 불확실하다고 보고 원래 z를 섞어 씀
SIGN_SMOOTH = 15      # 앞/뒤(z 부호)를 정할 때 쓰는 이동평균 창
MAX_HEAD_BACK = 10    # 고개가 몸통보다 뒤로 젖혀질 수 있는 최대 각도 (도)
MAX_HEAD_FWD = 10     # 고개가 앞으로 숙여질(거북목) 수 있는 최대 각도 (도)
MAX_TORSO_FWD = 4     # 상체가 수직에서 앞으로 기울 수 있는 최대 각도 (도). 런웨이는 거의 꼿꼿함
MAX_TORSO_BACK = 4    # 상체가 수직에서 뒤로 기울 수 있는 최대 각도 (도)
TORSO_WINDOW = 49     # 평균 기울기를 구하는 창 (프레임, 약 2초). 이보다 빠른 흔들림은 그대로 둠
HIP_BODY = 1.8        # 골반 관절 간격 x 이 값 = 골반 높이의 몸 너비
CHEST_BODY = 1.0      # 어깨 관절 간격 x 이 값 = 가슴 높이의 몸 너비
DEPTH_RATIO = 0.75    # 몸 두께 / 몸 너비 (배 앞에 손이 파묻히지 않게 0.65 -> 0.75)
HAND_MARGIN = 0.05    # 손을 몸 표면에서 이만큼 더 띄움 (m). Unity 캐릭터는 몸이 더 두꺼워 0.02 -> 0.04
KNEE_TOL = 0.01       # 무릎이 이만큼(m) 넘게 뒤로 꺾이면 앞으로 뒤집음
STANCE_KNEE_MIN = 170 # 디딘 다리 무릎 각도 최소값 (180 = 완전히 폄). 런웨이에서는 디딘 다리가 거의 펴져 있음
CONTACT_BAND = 0.05   # 가장 낮은 발보다 이 높이(m) 이내인 발 = 디딘 발
FOOT_MIN_FWD = 0.0    # 발끝이 발목보다 최소 이만큼(발 길이 비율) 앞에 있어야 함
IMG_FOOT_DEPTH = 1.0  # 영상 속 발 위치로 구한 '두 발의 앞뒤 간격'을 얼마나 쓸지 (0 = 안 씀, 1 = 전부)
FOV_DEG = 50          # p1_3와 같은 카메라 화각 가정
LATERAL_KEEP = 1.0    # 걷는 경로의 좌우 이동을 이 비율만 남김 (1 = 원본 그대로. 런웨이를 갈 때·올 때 다른 쪽으로 걷는 것도 살림)
GAIT_SYNTH = True     # 걸음 합성: 디딘 발을 땅에 고정하고 다리를 다시 계산 (발 미끄러짐 제거)
WALK_SPEED = 0.35     # 이 속도(m/s)보다 빠르게 이동하는 구간만 걸음 합성
STEP_LEN = 0.45       # 한 걸음 길이 (m). 원본 영상에서 센 걸음 수 기준 약 0.4~0.5
MAX_DROP = 0.06       # 다리가 닿도록 골반을 내릴 수 있는 최대 높이 (m)
FOOT_HALF_W = (0.005, 0.06) # 디딘 발과 몸 중심선 사이 옆 간격 범위 (m). 런웨이는 한 발을 다른 발 앞에 거의 일직선으로 디딤 (원본처럼 다리가 교차해도 됨)
HIP_SWAY = 0.015      # 런웨이 골반 흔들림: 디딘 발 쪽으로 골반이 옆으로 이동하는 거리 (m). 0.035는 원본보다 과해서 줄이고 기울기(HIP_TILT)와 함께 씀
MIN_FOOT_SIDE = -1.0  # 걷는 중 발목이 골반 중심선에서 최소 이만큼(m) 자기 쪽에 있어야 함. -1 = 끔 (캣워크처럼 교차 허용)
LEG_POSE_KEEP = 0.7   # 포즈(걷지 않는) 구간에서 다리 보정(영상 깊이·무릎·디딘 다리·발끝) 전 자세를 살리는 비율
FACE_EDGE = 12        # 몸 방향 맞추기를 턴·포즈 앞뒤 이 프레임 수만큼은 하지 않음 (턴 동작이 돌아가 보이지 않게)
FACE_MAX = 30         # 몸 방향을 맞출 때 최대 회전 (도)
FACE_WALK = 1.0       # 걷는 중 골반(몸)이 걷는 방향을 보도록 돌리는 비율 (0 = 안 함, 1 = 완전히)
SYM_BONES = True      # 왼쪽·오른쪽 뼈 길이를 같게 (데이터에서 허벅지 길이가 좌우 7cm나 달라 절뚝거려 보였음)
MAX_ROOT_SPEED = 0.9  # 몸 전체 이동 속도 상한 (m/s). 넘는 구간은 프레임을 늘려 천천히 걷게 함 (원본 영상보다 조금 길어짐)
                      # 데이터에서 몸 위치가 순간적으로 2.5 m/s로 튀는 구간(15~16초 등)이 있어 걸음이 우다다 몰렸음
SPEED_SMOOTH = 25     # 걷는 구간의 이동 속도를 이 창(프레임, 약 1초)으로 고르게 → 걸음 박자가 일정해짐
MAX_CADENCE = 1.85    # 초당 최대 걸음 수 (원본 영상 모델 약 1.8~1.9). 이보다 빠른 구간은 보폭을 늘려서 종종걸음(우다다)을 막음
STEP_MAX = 0.55       # 보폭 최대값 (m)
MAX_RAISE = 0.06      # 디딘 다리를 펴려고 골반을 올릴 수 있는 최대 높이 (m)
TWIST_FIX = 1.0       # 걷는 중 상체(어깨)가 골반보다 한쪽으로 돌아간 '평균' 비틀림을 없애는 비율 (걸음마다 흔들리는 건 유지)
PATH_SMOOTH = 15      # 걷는 구간에서 골반 경로의 잔떨림을 없애는 이동평균 창 (프레임). 경로가 흔들리면 고정된 발이 반대편으로 넘어가 보임
HIP_YAW = 0           # 골반 회전: 앞으로 나가는 다리 쪽 골반을 앞으로 돌리는 각도 (도). 8도로 넣으면 어깨와 따로 놀아 하체만 비틀려 보여서 0 (원본 회전 그대로)
ARM_SWING = 6         # 팔 흔들기: 걸을 때 팔이 앞뒤로 흔들리는 최대 각도 (도). 다리와 반대로 (14는 원본 팔 떨림과 겹쳐 산만해서 6으로)
ARM_SLOW = 25         # 팔 앞뒤 각도에서 '느린 부분'(포즈)을 구하는 창 (프레임). 이보다 빠른 원본 흔들림은 새 박자로 바꿈
ARM_SMOOTH = 1        # 걷는 중 팔(팔꿈치·손)의 잔떨림을 없애는 이동평균 창 (프레임). 7로 하면 팔이 기계처럼 매끈해져서 1 (끔, 튀는 프레임만 despike_arms로 메움)
TARGETS = ["t1_pants_walk_turn"]   # 처리할 데이터 (이번 과제는 t1만). 실행할 때 이름을 주면 그것만 처리
LITE = False          # '가벼운 걸음 합성' (발 고정·무릎 IK·보폭만). 기본 실행 때 보정본과 함께 {name}_3_lite.csv로 저장 (--lite: lite만)
ARM_REPLACE = True    # 걷는 중 팔 앞뒤 흔들림을 새 다리 박자로 바꿈
LEG_FIX = True        # False(또는 실행할 때 --noleg)면 다리 보정을 모두 빼고 {name}_noleg.csv로 따로 저장 (비교용, 원래 결과는 안 건드림)
FOOT_YAW_FIX = True   # 발끝 좌우 방향을 몸 정면 + TOE_OUT으로 좌우 같게. 데이터에서 오른발 끝이 안쪽 14도(왼발은 바깥 16도)라 오른 발목이 꺾여 보였음
TOE_OUT = 8           # 발끝이 몸 정면에서 바깥으로 벌어지는 각도 (도)
FOOT_YAW_POSE = 0.3   # 걷지 않을 때(포즈) 맞추는 비율 (1 = 완전히, 0 = 원본). 걷는 중에는 1
FOOT_PITCH_SYM = True # 두 발의 앞뒤 기울기(발끝이 내려간 각도)를 같게. 데이터에서 왼발 약 40도, 오른발 15도라 오른 발목이 꺾여 보였음
SWING_LIFT = 0.035    # 든 발을 들어 올리는 높이 (m). 0.07은 무릎을 많이 굽혀 행진처럼 보여서 원본(스윙 무릎 약 137도)에 가깝게 줄임
FOOT_CENTER = 0.035   # 디딘 발이 몸 중심선에서 자기 쪽으로 떨어진 거리 (m). 원본 영상 모델 약 3.5cm (거의 한 줄로 걸음)
FOOT_VAR_KEEP = 0.7   # 걸음마다 원본 발 위치가 달라지는 정도를 살리는 비율 (원본은 걸음의 약 30%에서 발이 중심선을 넘어 교차)
EDGE_FIX = True       # 걷기 시작·끝 첫/마지막 걸음을 원래 발 위치에서 이어서 옮김 (안 그러면 발이 한 프레임에 순간이동)
HIP_TILT = 3.0        # 골반 기울기: 디딘 발 쪽 골반이 올라가는 각도 (도). 캣워크의 엉덩이 실룩임
ARM_AUTO = True       # True면 팔 흔들림 크기를 원본 팔에서 그대로 가져오고 박자만 새 다리에 맞춤 (lite에서 사용)
FOREARM_S = (0.5, 0.7, 0.85, 1.0) # 손 보정 때 검사할 아래팔 위치 (팔꿈치 0 → 손목 1). 손목만 보면 아래팔이 배를 관통하는 경우를 놓침
GAIT_BLEND = 6        # 걷기 구간 시작·끝에서 원래 동작과 섞는 프레임 수

# ---------------- 관절 번호 (MediaPipe) ----------------
HEAD = list(range(0, 11))
L_HAND, R_HAND = [15, 17, 19, 21], [16, 18, 20, 22]
LEG_PAIRS = [(25, 26), (27, 28), (29, 30), (31, 32)]
BONES = [  # (부모, 자식): 위에서 아래 순서
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
]
FOOT_BONES = {(27, 29), (27, 31), (28, 30), (28, 32)}
BONE_NAMES = {(23, 25): "L thigh", (25, 27): "L shin", (24, 26): "R thigh", (26, 28): "R shin",
              (11, 13): "L upper arm", (13, 15): "L forearm", (12, 14): "R upper arm", (14, 16): "R forearm"}


# ---------------- 도구 ----------------
def moving_avg(v, k):
    """v: (T, ...) 시간축 이동평균"""
    if k <= 1:
        return v.copy()
    pad = k // 2
    p = np.pad(v, [(pad, k - 1 - pad)] + [(0, 0)] * (v.ndim - 1), mode="edge")
    c = np.cumsum(p, axis=0)
    c = np.concatenate([np.zeros((1,) + v.shape[1:]), c], axis=0)
    return (c[k:] - c[:-k]) / k


def median_filter(v, k):
    if k <= 1:
        return v.copy()
    pad = k // 2
    p = np.pad(v, [(pad, pad)] + [(0, 0)] * (v.ndim - 1), mode="edge")
    win = np.stack([p[i:i + len(v)] for i in range(k)], axis=0)
    return np.median(win, axis=0)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def body_frame(rel):
    """프레임별 몸통 좌표축: up(위), lr(왼쪽 방향), fwd(앞)"""
    hip = (rel[:, 23] + rel[:, 24]) / 2
    sh = (rel[:, 11] + rel[:, 12]) / 2
    up = unit(sh - hip)
    lr = rel[:, 23] - rel[:, 24]
    lr = unit(lr - np.sum(lr * up, axis=1, keepdims=True) * up)
    fwd = np.cross(up, lr)
    # 코가 향하는 쪽이 앞이 되도록 부호 맞추기 (전체 프레임 다수결)
    face = rel[:, 0] - (rel[:, 7] + rel[:, 8]) / 2
    if np.median(np.sum(face * fwd, axis=1)) < 0:
        fwd = -fwd
    return hip, sh, up, lr, fwd


def head_pitch(rel):
    """목(어깨 중심 → 귀 중심)이 몸통 위쪽에서 앞(+)/뒤(-)로 기운 각도 (도)"""
    hip, sh, up, lr, fwd = body_frame(rel)
    neck = (rel[:, 7] + rel[:, 8]) / 2 - sh
    return np.degrees(np.arctan2(np.sum(neck * fwd, axis=1), np.sum(neck * up, axis=1)))


def bone_lengths(rel):
    return {b: np.linalg.norm(rel[:, b[1]] - rel[:, b[0]], axis=1) for b in BONES}


def hand_inside(rel):
    """손목·아래팔·손가락이 몸통 타원기둥 안에 얼마나 들어갔는지 (0 = 밖, 1 = 중심). (T, 2)"""
    hip, sh, up, lr, fwd = body_frame(rel)
    torso_len = np.linalg.norm(sh - hip, axis=1)
    hip_half = 0.5 * HIP_BODY * np.median(np.linalg.norm(rel[:, 23] - rel[:, 24], axis=1))
    sh_half = 0.5 * CHEST_BODY * np.median(np.linalg.norm(rel[:, 11] - rel[:, 12], axis=1))
    out = np.zeros((len(rel), 2))
    for side, (el, w, tips) in enumerate([(13, 15, [17, 19, 21]), (14, 16, [18, 20, 22])]):
        pts = [rel[:, el] + (rel[:, w] - rel[:, el]) * s_ for s_ in FOREARM_S] + [rel[:, j] for j in tips]
        for p in pts:
            d = p - hip
            h = np.sum(d * up, axis=1)
            s = np.clip(h / torso_len, 0, 1)
            a = (1 - s) * hip_half + s * sh_half
            b = DEPTH_RATIO * a
            u = np.sum(d * lr, axis=1)
            v = np.sum(d * fwd, axis=1)
            e = (u / a) ** 2 + (v / b) ** 2
            in_h = (h > -0.1 * torso_len) & (h < torso_len)
            out[:, side] = np.maximum(out[:, side], np.where(in_h & (e < 1), 1 - np.sqrt(e), 0))
    return out


# ---------------- 보정 단계 ----------------
def image_points(npz):
    """npz의 화면 좌표 → (T, 33, 2), 0~1"""
    img = npz["image"].astype(float)
    frames = np.unique(img[:, 0].astype(int))
    P = np.zeros((len(frames), 33, 2))
    for k, f in enumerate(frames):
        rows = img[img[:, 0].astype(int) == f]
        rows = rows[np.argsort(rows[:, 1])]
        P[k] = rows[:, 2:4]
    return P


def foot_gap_from_image(seq, P):
    """바닥 위의 점은 카메라에서 멀수록 화면에서 위로(지평선 쪽으로) 올라간다.
    화면 y = 지평선 y0 + (초점거리 x 카메라 높이) / 거리   →   거리 = f*h / (y - y0)
    1) 몸통 크기로 구한 거리(p1_3와 같은 방법)로 y0, f*h를 맞춘다 (카메라 높이 자동 추정)
    2) 두 발이 땅에 닿는 점의 화면 y로 각 발까지의 거리를 구한다 (든 발은 3D 높이만큼 보정)
    3) 왼발 거리 - 오른발 거리 = 두 발의 앞뒤 간격 (카메라 깊이 방향, m)"""
    f = 0.5 / np.tan(np.radians(FOV_DEG / 2))
    torso_img = np.abs((P[:, 11, 1] + P[:, 12, 1]) / 2 - (P[:, 23, 1] + P[:, 24, 1]) / 2)
    torso_3d = np.median(np.linalg.norm((seq[:, 11] + seq[:, 12]) / 2 - (seq[:, 23] + seq[:, 24]) / 2, axis=1))
    Z = f * torso_3d / np.maximum(moving_avg(median_filter(torso_img, 15), 9), 1e-3)

    yc = np.stack([P[:, [29, 31], 1].max(axis=1), P[:, [30, 32], 1].max(axis=1)], axis=1)   # 발의 화면 최저점
    fy = np.stack([seq[:, [29, 31], 1].min(axis=1), seq[:, [30, 32], 1].min(axis=1)], axis=1)
    fy = fy - fy.min(axis=1, keepdims=True)                                                 # 발이 들린 높이 (m)

    A = np.column_stack([np.ones(len(Z)), 1 / Z])
    (y0, fh), *_ = np.linalg.lstsq(A, yc.max(axis=1), rcond=None)                           # 디딘 발로 카메라 맞추기
    y_ground = yc + f * fy / Z[:, None]                                                     # 든 발 → 바닥에 내린 위치
    y_ground = moving_avg(median_filter(y_ground, 5), 3)
    Zf = fh / np.maximum(y_ground - y0, 1e-3)
    return Zf[:, 0] - Zf[:, 1], y0, fh / f


def fix_foot_depth(rel, gap_img):
    """두 발의 앞뒤 간격을 영상에서 구한 값으로 바꾼다. 두 발의 가운데 위치는 그대로 두고,
    발목·발은 간격 변화량의 절반씩, 무릎은 그 절반만큼 앞뒤로 옮긴다."""
    out = rel.copy()
    gap_3d = out[:, 27, 2] - out[:, 28, 2]
    half = IMG_FOOT_DEPTH * (gap_img - gap_3d) / 2
    for sign, knee, pts in [(1, 25, [27, 29, 31]), (-1, 26, [28, 30, 32])]:
        out[:, pts, 2] += sign * half[:, None]
        out[:, knee, 2] += sign * half * 0.5
    return out


def count_steps(gap, prom=0.06):
    """두 발 앞뒤 간격이 바뀌는 횟수 = 걸음 수"""
    g = moving_avg(gap, 5)
    up = np.sum((g[1:-1] > g[:-2]) & (g[1:-1] >= g[2:]) & (g[1:-1] - median_filter(g, 25)[1:-1] > prom / 2))
    dn = np.sum((g[1:-1] < g[:-2]) & (g[1:-1] <= g[2:]) & (median_filter(g, 25)[1:-1] - g[1:-1] > prom / 2))
    return int(up + dn)


def straighten_path(seq):
    """런웨이는 일직선이다. 화면 위치로 추정한 좌우 이동(p1_3)은 오차가 커서 무대 밖으로 벗어난다.
    걷는 경로의 주축(가장 길게 움직인 방향)을 찾고, 그 축에서 옆으로 벗어난 거리를 LATERAL_KEEP 배로 줄인다."""
    hip = (seq[:, 23] + seq[:, 24]) / 2
    xz = hip[:, [0, 2]]
    m = xz.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((xz - m).T))
    ax = v[:, 1]
    perp = np.array([ax[1], -ax[0]])
    o = (xz - m) @ perp
    shift = (LATERAL_KEEP * o - o)[:, None] * perp
    out = seq.copy()
    out[:, :, 0] += shift[:, None, 0]
    out[:, :, 2] += shift[:, None, 1]
    return out, (float(np.abs(o).max()), float(np.abs(LATERAL_KEEP * o).max()))


def fix_turn_flips(seq, thr=30.0, big=120.0, n_small=6, n_big=10):
    """몸 방향이 한 프레임에 크게 뒤집히는 곳(MediaPipe가 뒤돌아선 걸 늦게 알아채고 한 번에 바꿈)을
    앞뒤 프레임에 걸쳐 수직축으로 부드럽게 돌려서 이어 줌. 하체(골반·다리)와 상체를 같은 방향으로 돌림
    (그냥 두면 Unity가 가장 짧은 쪽으로 휙 돌리고, 24초 턴에서는 골반·어깨가 서로 반대로 돌아 꽈배기처럼 보임)"""
    out = seq.copy()
    T = len(seq)
    lower = list(range(23, 33))
    upper = list(range(0, 23))

    def yaw(x, a, b):
        l = x[:, a] - x[:, b]
        return np.arctan2(l[:, 2], l[:, 0])

    yp = yaw(seq, 23, 24)
    d = np.angle(np.exp(1j * np.diff(yp)))
    jumps = np.where(np.abs(np.degrees(d)) > thr)[0] + 1      # c-1 -> c 에서 뒤집힘
    info = []
    for c in jumps:
        is_big = abs(np.degrees(d[c - 1])) > big
        N = n_big if is_big else n_small
        if c - N < 1 or c + N >= T:
            continue
        # 회전 방향: 큰 뒤집힘(턴)은 직전 0.5초 동안 몸이 돌던 방향을 따름, 작은 튐은 가까운 쪽
        trend = np.sign(np.sum(np.angle(np.exp(1j * np.diff(yp[c - 12:c])))) ) or np.sign(d[c - 1])
        x = (np.arange(c - N, c + N) - (c - N) + 0.5) / (2 * N)
        x = x * x * (3 - 2 * x)
        for grp, a, b in ((lower, 23, 24), (upper, 11, 12)):
            yg = yaw(seq, a, b)
            dg = np.angle(np.exp(1j * (yg[c] - yg[c - 1])))
            if is_big and np.sign(dg) != trend:
                dg = dg + trend * 2 * np.pi              # 직전에 돌던 방향으로 (반대쪽으로 한 바퀴 덜)
            for i, t in enumerate(range(c - N, c + N)):
                th = dg * x[i] - (dg if t >= c else 0.0)
                hc = (seq[t, 23] + seq[t, 24]) / 2
                r = out[t, grp] - hc
                cs, sn = np.cos(th), np.sin(th)
                xr = r[:, 0] * cs - r[:, 2] * sn
                zr = r[:, 0] * sn + r[:, 2] * cs
                out[t, grp, 0], out[t, grp, 2] = hc[0] + xr, hc[2] + zr
            info.append(f"{c / FPS:.1f}초 {'하체' if a == 23 else '상체'} {np.degrees(dg):+.0f}도")
    return out, info


def fix_leg_swap(rel):
    out = rel.copy()
    Ls = [a for a, b in LEG_PAIRS]
    Rs = [b for a, b in LEG_PAIRS]
    swaps = 0
    for t in range(1, len(out)):
        prev, cur = out[t - 1], out[t]
        keep = np.linalg.norm(cur[Ls] - prev[Ls], axis=1).sum() + np.linalg.norm(cur[Rs] - prev[Rs], axis=1).sum()
        swap = np.linalg.norm(cur[Ls] - prev[Rs], axis=1).sum() + np.linalg.norm(cur[Rs] - prev[Ls], axis=1).sum()
        if swap < SWAP_RATIO * keep:
            tmp = cur[Ls].copy()
            out[t, Ls] = cur[Rs]
            out[t, Rs] = tmp
            swaps += 1
    return out, swaps


def smooth(rel):
    out = rel.copy()
    out[:, :, :2] = moving_avg(rel[:, :, :2], XY_SMOOTH)
    out[:, :, 2] = moving_avg(median_filter(rel[:, :, 2], Z_MEDIAN), Z_SMOOTH)
    return out


def fix_bone_length(rel):
    """뼈 길이를 중앙값으로 고정하고 z를 다시 계산.
    앞/뒤(z 부호)가 애매한 순간에 z가 휙 뒤집히지 않도록
    - 부호는 부드럽게 만든 z로 정하고
    - z가 0 근처(앞인지 뒤인지 불확실)일수록 원래 z를 더 믿는다."""
    target = {b: np.median(l) for b, l in bone_lengths(rel).items()}
    if SYM_BONES:                                       # 왼쪽 뼈와 오른쪽 뼈 길이를 평균으로 같게
        n = len(BONES) // 2
        for bl_, br_ in zip(BONES[:4] + BONES[8:13], BONES[4:8] + BONES[13:18]):
            m = 0.5 * (target[bl_] + target[br_])
            target[bl_] = target[br_] = m
    new = rel.copy()
    for p, c in BONES:
        L = target[(p, c)]
        v = rel[:, c] - rel[:, p]                     # 원래 방향
        if (p, c) in FOOT_BONES:                       # 발은 짧아서 z 부호가 불안정 → 방향은 그대로, 길이만 맞춤
            new[:, c] = new[:, p] + unit(v) * L
            continue
        vz_s = moving_avg(v[:, 2], SIGN_SMOOTH)
        sign = np.where(vz_s >= 0, 1.0, -1.0)
        conf = np.clip(np.abs(vz_s) / Z_CONF, 0, 1) * BONE_Z_BLEND
        xy2 = v[:, 0] ** 2 + v[:, 1] ** 2
        z_new = sign * np.sqrt(np.maximum(L ** 2 - xy2, 0))
        vz = conf * z_new + (1 - conf) * v[:, 2]
        v2 = unit(np.column_stack([v[:, 0], v[:, 1], vz])) * L   # 길이를 정확히 L로
        new[:, c] = new[:, p] + v2                     # 부모의 '새' 위치에서 이어 붙임
    # 다시 계산한 z에 남은 작은 튐 정리
    new[:, :, 2] = moving_avg(median_filter(new[:, :, 2], 5), 5)
    return new


def knee_forward(rel):
    """무릎이 골반-발목 직선에서 앞(+)/뒤(-)로 얼마나 나와 있는지 (m). (T, 2) = 왼, 오른"""
    hip, sh, up, lr, fwd = body_frame(rel)
    out = np.zeros((len(rel), 2))
    for i, (h, k, a) in enumerate([(23, 25, 27), (24, 26, 28)]):
        ha = unit(rel[:, a] - rel[:, h])
        n = unit(fwd - np.sum(fwd * ha, axis=1, keepdims=True) * ha)
        out[:, i] = np.sum((rel[:, k] - rel[:, h]) * n, axis=1)
    return out


def fix_knees(rel):
    """무릎은 앞으로만 굽는다. 뒤로 꺾인 무릎은 골반-발목 직선을 기준으로 앞쪽으로 뒤집는다.
    (거울처럼 뒤집으므로 허벅지·정강이 길이는 그대로)"""
    out = rel.copy()
    hip, sh, up, lr, fwd = body_frame(out)
    fixed = 0
    for h, k, a in [(23, 25, 27), (24, 26, 28)]:
        ha = unit(out[:, a] - out[:, h])
        n = unit(fwd - np.sum(fwd * ha, axis=1, keepdims=True) * ha)   # 다리 직선에 수직인 '앞' 방향
        f = np.sum((out[:, k] - out[:, h]) * n, axis=1)
        bad = f < -KNEE_TOL
        out[bad, k] -= 2 * f[bad, None] * n[bad]
        fixed += int(bad.sum())
    return out, fixed


def knee_angles(rel):
    """무릎 각도 (도, 180 = 완전히 폄). (T, 2) = 왼, 오른"""
    out = np.zeros((len(rel), 2))
    for i, (h, k, a) in enumerate([(23, 25, 27), (24, 26, 28)]):
        u, v = unit(rel[:, h] - rel[:, k]), unit(rel[:, a] - rel[:, k])
        out[:, i] = np.degrees(np.arccos(np.clip(np.sum(u * v, axis=1), -1, 1)))
    return out


def stance_weight(rel):
    """각 발이 디딘 발인 정도 (1 = 가장 낮은 발, 0 = 떠 있음). (T, 2)"""
    fy = np.stack([rel[:, [29, 31], 1].min(axis=1), rel[:, [30, 32], 1].min(axis=1)], axis=1)
    dy = fy - fy.min(axis=1, keepdims=True)
    return np.clip(1 - dy / CONTACT_BAND, 0, 1)


def fix_stance_knee(rel):
    """디딘 다리가 쪼그려 앉은 듯 굽는 문제: 디딘 다리를 STANCE_KNEE_MIN까지 편다.
    골반은 그대로 두고 발목을 골반-발목 방향으로 내려서 다리를 늘린다 (뼈 길이 유지).
    나중에 발 높이를 다시 맞추면 몸 전체가 그만큼 올라간다."""
    out = rel.copy()
    ang = knee_angles(out)
    w = stance_weight(out)
    th_min = np.radians(STANCE_KNEE_MIN)
    changed = 0
    for i, (h, k, a, feet) in enumerate([(23, 25, 27, [29, 31]), (24, 26, 28, [30, 32])]):
        H, K, A = out[:, h], out[:, k], out[:, a]
        la = np.linalg.norm(K - H, axis=1)
        lb = np.linalg.norm(A - K, axis=1)
        cur = np.radians(ang[:, i])
        new = cur + w[:, i] * (np.maximum(cur, th_min) - cur)
        if not np.any(new > cur + 1e-6):
            continue
        D = np.linalg.norm(A - H, axis=1)
        D2 = np.sqrt(la ** 2 + lb ** 2 - 2 * la * lb * np.cos(new))
        dirv = unit(A - H)
        shift = (D2 - D)[:, None] * dirv
        out[:, [a] + feet] += shift[:, None]               # 발목과 발 전체를 같이 내림
        # 무릎을 같은 굽힘 방향으로 다시 놓기
        bend = (K - H) - dirv * np.sum((K - H) * dirv, axis=1, keepdims=True)
        bend = unit(bend)
        cosA = np.clip((la ** 2 + D2 ** 2 - lb ** 2) / (2 * la * D2), -1, 1)
        sinA = np.sqrt(1 - cosA ** 2)
        out[:, k] = H + dirv * (la * cosA)[:, None] + bend * (la * sinA)[:, None]
        changed += int((new > cur + 1e-6).sum())
    return out, changed


def foot_forward(rel):
    """발목→발끝이 몸 앞쪽을 향하는 정도 (+ = 앞). (T, 2)"""
    hip, sh, up, lr, fwd = body_frame(rel)
    f = fwd.copy(); f[:, 1] = 0; f = unit(f)
    return np.stack([np.sum(unit(rel[:, 31] - rel[:, 27]) * f, axis=1),
                     np.sum(unit(rel[:, 32] - rel[:, 28]) * f, axis=1)], axis=1)


def fix_feet(rel):
    """발끝은 발목보다 앞, 뒤꿈치는 발목보다 뒤에 있어야 한다.
    뒤돌아 걸을 때 발끝이 뒤를 향해(발목이 꺾여 보임) 잡히면, 몸 앞뒤 방향으로 거울처럼 뒤집는다 (길이 유지)."""
    out = rel.copy()
    hip, sh, up, lr, fwd = body_frame(out)
    f = fwd.copy(); f[:, 1] = 0; f = unit(f)
    fixed = 0
    for ank, heel, toe in [(27, 29, 31), (28, 30, 32)]:
        A = out[:, ank]
        ct = np.sum((out[:, toe] - A) * f, axis=1)          # 발끝 앞(+)/뒤(-)
        bad = ct < FOOT_MIN_FWD * np.linalg.norm(out[:, toe] - A, axis=1)
        out[bad, toe] -= 2 * ct[bad, None] * f[bad]
        ch = np.sum((out[:, heel] - A) * f, axis=1)         # 뒤꿈치 앞(+)/뒤(-)
        badh = ch > 0
        out[badh, heel] -= 2 * ch[badh, None] * f[badh]
        fixed += int(bad.sum() + badh.sum())
    return out, fixed


def rotate(points, center, axis, ang):
    """points (T,N,3)를 center (T,3) 기준, axis (T,3) 둘레로 ang (T,) 라디안 회전 (로드리게스)"""
    p = points - center[:, None]
    k = axis[:, None]
    c, s = np.cos(ang)[:, None, None], np.sin(ang)[:, None, None]
    kxp = np.cross(np.broadcast_to(k, p.shape), p)
    kdp = np.sum(k * p, axis=2, keepdims=True)
    return center[:, None] + p * c + kxp * s + k * kdp * (1 - c)


def fix_head(rel):
    """MediaPipe는 머리를 카메라 쪽으로 당겨 잡는다.
    카메라를 볼 때는 고개가 앞으로 푹 숙여지고(거북목), 뒤돌면 뒤로 젖혀진다.
    목 각도를 [-MAX_HEAD_BACK, +MAX_HEAD_FWD] 안으로 돌려 넣는다."""
    out = rel.copy()
    pitch = head_pitch(out)
    hip, sh, up, lr, fwd = body_frame(out)
    target = np.clip(pitch, -MAX_HEAD_BACK, MAX_HEAD_FWD)
    need = np.radians(target - pitch)                           # +면 앞으로, -면 뒤로
    axis = unit(np.cross(up, fwd))                              # +각도 = up을 fwd 쪽으로 돌리는 축
    out[:, HEAD] = rotate(out[:, HEAD], sh, axis, need)
    return out, int((np.abs(need) > 1e-6).sum())


def torso_lean(rel):
    """상체(골반 중심 → 어깨 중심)가 수직에서 몸 앞(+)/뒤(-)로 기운 각도 (도, 월드 기준)"""
    hip, sh, up, lr, fwd = body_frame(rel)
    f = fwd.copy(); f[:, 1] = 0; f = unit(f)
    sp = sh - hip
    return np.degrees(np.arctan2(np.sum(sp * f, axis=1), sp[:, 1])), f


def fix_torso(rel):
    """MediaPipe는 상체를 카메라 쪽으로 당겨 잡는다 (카메라 볼 때 앞으로 10~14도, 뒤돌면 뒤로).
    매 프레임 각도를 자르면 걸을 때의 자연스러운 흔들림까지 사라져서 뻣뻣해 보인다.
    → 천천히 변하는 '평균 기울기'(TORSO_WINDOW 프레임 이동평균)만 [-MAX_TORSO_BACK, +MAX_TORSO_FWD] 안으로 옮기고,
      그 위의 흔들림은 그대로 남긴다."""
    out = rel.copy()
    lean, f = torso_lean(out)
    slow = moving_avg(lean, TORSO_WINDOW)
    target = lean - slow + np.clip(slow, -MAX_TORSO_BACK, MAX_TORSO_FWD)
    ang = np.radians(target - lean)                          # +면 앞으로
    hip = (out[:, 23] + out[:, 24]) / 2
    axis = unit(np.cross(np.tile([0.0, 1.0, 0.0], (len(out), 1)), f))   # +각도 = 위쪽을 앞(f)으로 돌리는 축
    upper = list(range(0, 23))
    out[:, upper] = rotate(out[:, upper], hip, axis, ang)
    return out, int((np.abs(ang) > 1e-6).sum())


def _torso_dims(rel):
    hip, sh, up, lr, fwd = body_frame(rel)
    torso_len = np.linalg.norm(sh - hip, axis=1)
    hip_half = 0.5 * HIP_BODY * np.median(np.linalg.norm(rel[:, 23] - rel[:, 24], axis=1))
    sh_half = 0.5 * CHEST_BODY * np.median(np.linalg.norm(rel[:, 11] - rel[:, 12], axis=1))
    return hip, up, lr, fwd, torso_len, hip_half, sh_half


def _push_vec(p, hip, up, lr, fwd, torso_len, hip_half, sh_half, side):
    """점 p(3,)가 몸통 타원기둥 안이면 표면 + HAND_MARGIN 까지 밀어낼 벡터, 밖이면 None"""
    d = p - hip
    h = d @ up
    if not (-0.1 * torso_len < h < torso_len):
        return None
    s = np.clip(h / torso_len, 0, 1)
    a = (1 - s) * hip_half + s * sh_half
    b = DEPTH_RATIO * a
    u, v = d @ lr, d @ fwd
    e = (u / a) ** 2 + (v / b) ** 2
    if e >= (1 + HAND_MARGIN / a) ** 2:
        return None
    if e < 1e-6:                                     # 정중앙이면 자기 쪽 옆으로
        u, v, e = side * a * 0.5, 0.0, 0.25
    k = 1 / np.sqrt(e)
    nu, nv = u * k, v * k
    r = np.hypot(nu, nv)
    nu, nv = nu * (r + HAND_MARGIN) / r, nv * (r + HAND_MARGIN) / r
    return (nu - u) * lr + (nv - v) * fwd


def _hand_pass(out, dims, shifts=None):
    hip, up, lr, fwd, torso_len, hip_half, sh_half = dims
    pushed = 0
    for i, (el, w, hand, side) in enumerate([(13, 15, L_HAND, 1.0), (14, 16, R_HAND, -1.0)]):
        for t in range(len(out)):
            moved = False
            for _ in range(3):                       # 가장 깊이 들어간 점부터 몇 번 반복
                best, best_n = None, 0.0
                cand = [(out[t, el] + (out[t, w] - out[t, el]) * s_, s_) for s_ in FOREARM_S]
                cand += [(out[t, j], 1.1) for j in hand[1:]]          # 손가락 끝
                for p, s_ in cand:
                    v = _push_vec(p, hip[t], up[t], lr[t], fwd[t], torso_len[t], hip_half, sh_half, side)
                    if v is None:
                        continue
                    v = v / s_                       # 아래팔 중간이 걸리면 손목은 더 많이 움직여야 함 (팔꿈치 기준 회전)
                    n = np.linalg.norm(v)
                    if n > best_n:
                        best, best_n = v, n
                if best is None:
                    break
                if best_n > 0.15:
                    best = best * (0.15 / best_n)
                out[t, hand] += best
                if shifts is not None:
                    shifts[t, i] += best
                moved = True
            pushed += moved
    return pushed


def fix_hands(rel):
    """손목·아래팔·손가락이 몸통 타원기둥 안에 들어가면 밖으로 밀어냄 (팔꿈치는 그대로 → 아래팔 방향이 바뀜).
    프레임마다 따로 밀면 경계에서 손이 떨리므로, 민 양을 시간으로 부드럽게 한 뒤 남은 것만 한 번 더 민다."""
    dims = _torso_dims(rel)
    shifts = np.zeros((len(rel), 2, 3))
    pushed = _hand_pass(rel.copy(), dims, shifts)
    sm = moving_avg(shifts, 5)
    out = rel.copy()
    out[:, L_HAND] += sm[:, 0][:, None]
    out[:, R_HAND] += sm[:, 1][:, None]
    _hand_pass(out, dims)                            # 부드럽게 하면서 덜 밀린 곳 마무리
    return out, pushed


def _two_bone(H, K, A, la, lb, fwd):
    """골반 H, 현재 무릎 K, 목표 발목 A (각 (T,3)) → 길이 la, lb를 지키는 새 무릎.
    무릎은 항상 몸 앞(fwd) 쪽으로 굽힌다 (발 위치가 바뀌면 '현재 무릎 쪽'은 뒤가 될 수 있어서)"""
    d_vec = A - H
    D = np.clip(np.linalg.norm(d_vec, axis=1), np.abs(la - lb) + 1e-4, la + lb - 1e-4)
    dirv = unit(d_vec)
    hint = fwd + 0.3 * unit(K - H)                              # 앞쪽 + 원래 무릎의 옆 방향 조금
    bend = unit(hint - dirv * np.sum(hint * dirv, axis=1, keepdims=True))
    cosA = np.clip((la ** 2 + D ** 2 - lb ** 2) / (2 * la * D), -1, 1)
    sinA = np.sqrt(1 - cosA ** 2)
    return H + dirv * (la * cosA)[:, None] + bend * (la * sinA)[:, None], H + dirv * D[:, None]


def synth_gait(seq):
    """걸음 합성 (월드 좌표, 발 높이 맞춘 뒤)
    1) 몸이 걷는 구간에서 골반이 STEP_LEN만큼 갈 때마다 한 걸음 (데이터 다리는 걸음을 놓치므로 박자는 이동 거리로)
    2) 두 발이 번갈아 '디딘 발' → 땅에 고정 (몸이 그 위를 지나가는 한가운데에 놓음)
    3) 든 발은 이전 디딘 자리에서 다음 디딘 자리로 부드럽게 이동 (높이는 원래 데이터)
    4) 다리가 닿도록 골반을 조금 내리고(최대 MAX_DROP), 무릎은 2-bone IK로 다시 계산 (허벅지·정강이 길이 유지)
    5) 런웨이 느낌: 디딘 발 쪽으로 골반 옆 이동(HIP_SWAY), 골반 회전(HIP_YAW), 다리와 반대로 팔 흔들기(ARM_SWING)"""
    T = len(seq)
    out = seq.copy()
    hip = (seq[:, 23] + seq[:, 24]) / 2
    vel = np.gradient(hip[:, [0, 2]], axis=0) * FPS
    vel = moving_avg(vel, 9)
    speed = np.linalg.norm(vel, axis=1)
    walking = moving_avg((speed > WALK_SPEED).astype(float), 7) > 0.5
    if PATH_SMOOTH > 1:                                         # 걷는 구간의 골반 경로 잔떨림 제거 (몸 전체를 옮김)
        ww = moving_avg(walking.astype(float), 2 * GAIT_BLEND + 1)
        dxz = (moving_avg(hip[:, [0, 2]], PATH_SMOOTH) - hip[:, [0, 2]]) * ww[:, None]
        seq = seq.copy()
        seq[:, :, 0] += dxz[:, None, 0]
        seq[:, :, 2] += dxz[:, None, 1]
        out = seq.copy()
        hip = (seq[:, 23] + seq[:, 24]) / 2
        vel = moving_avg(np.gradient(hip[:, [0, 2]], axis=0) * FPS, 9)
        speed = np.linalg.norm(vel, axis=1)
    if SPEED_SMOOTH > 1:                                        # 걷는 속도 고르게 (같은 길 위에서 위치만 앞뒤로 조정)
        seq = seq.copy()
        t = 0
        while t < T:
            if not walking[t]:
                t += 1
                continue
            e = t
            while e + 1 < T and walking[e + 1]:
                e += 1
            if e - t >= 12:
                Pxz = hip[t:e + 1, [0, 2]]
                dd = np.r_[0, np.linalg.norm(np.diff(Pxz, axis=0), axis=1)]
                cum = np.cumsum(dd)
                if cum[-1] > 0.2 and np.all(np.diff(cum) >= 0):
                    vv = moving_avg(dd, SPEED_SMOOTH)
                    cs = np.cumsum(vv)
                    cs = (cs - cs[0]) / max(cs[-1] - cs[0], 1e-6) * cum[-1]
                    cumu = cum + np.arange(len(cum)) * 1e-9            # interp용 증가 수열
                    nx = np.interp(cs, cumu, Pxz[:, 0])
                    nz = np.interp(cs, cumu, Pxz[:, 1])
                    seq[t:e + 1, :, 0] += (nx - Pxz[:, 0])[:, None]
                    seq[t:e + 1, :, 2] += (nz - Pxz[:, 1])[:, None]
            t = e + 1
        out = seq.copy()
        hip = (seq[:, 23] + seq[:, 24]) / 2
        vel = moving_avg(np.gradient(hip[:, [0, 2]], axis=0) * FPS, 9)
        speed = np.linalg.norm(vel, axis=1)
    u = vel / np.maximum(speed[:, None], 1e-6)                 # 걷는 방향 (수평)
    lat = np.stack([-u[:, 1], u[:, 0]], axis=1)                 # 옆 방향

    # 몸 방향 맞추기: 걷는 중에는 골반이 걷는 방향을 보게 (깊이 오차로 골반이 최대 60~80도 돌아가 있으면
    # 발은 걷는 방향 기준으로 제자리에 있어도 몸 기준으로는 반대편에 있어 다리가 꼬여 보임)
    if FACE_WALK > 0:
        _, _, _, lr_b, fwd_b = body_frame(seq - hip[:, None])
        fb = fwd_b[:, [0, 2]]
        fb = fb / np.maximum(np.linalg.norm(fb, axis=1, keepdims=True), 1e-6)
        yaw_err = np.arctan2(fb[:, 0] * u[:, 1] - fb[:, 1] * u[:, 0], np.sum(fb * u, axis=1))   # 몸 앞 → 걷는 방향
        ok = np.abs(yaw_err) < np.radians(110)                  # 거의 반대면 좌우 인식이 뒤집힌 것 → 건드리지 않음
        steady = walking & ok
        if FACE_EDGE > 0:                                       # 턴·포즈 앞뒤 FACE_EDGE 프레임은 빼고 '꾸준히 걷는 구간'만
            er = steady.copy()
            for k in range(1, FACE_EDGE + 1):
                er &= np.roll(steady, k) & np.roll(steady, -k)
            steady = er
        ww = moving_avg(steady.astype(float), 2 * GAIT_BLEND + 1)
        yaw_err = np.clip(yaw_err, -np.radians(FACE_MAX), np.radians(FACE_MAX))
        ang = moving_avg(np.where(ok, yaw_err, 0.0), 9) * ww * FACE_WALK
        upv = np.tile([0.0, 1.0, 0.0], (T, 1))
        c, sn = np.cos(-ang), np.sin(-ang)                     # y축 회전 (x,z 평면)
        rel = seq - hip[:, None]
        x, z = rel[..., 0].copy(), rel[..., 2].copy()
        # 회전 방향은 아래에서 확인해 맞춘다
        for sgn in (1.0, -1.0):
            xr = c[:, None] * x - sgn * sn[:, None] * z
            zr = sgn * sn[:, None] * x + c[:, None] * z
            test = rel.copy(); test[..., 0], test[..., 2] = xr, zr
            _, _, _, _, f2 = body_frame(test)
            f2 = f2[:, [0, 2]]; f2 /= np.maximum(np.linalg.norm(f2, axis=1, keepdims=True), 1e-6)
            if np.mean(np.sum(f2 * u, axis=1)[walking & ok]) >= np.mean(np.sum(fb * u, axis=1)[walking & ok]):
                break
        seq = test + hip[:, None]
        out = seq.copy()
        global _last_face
        _last_face = float(np.degrees(np.median(np.abs(yaw_err[walking & ok])))) if np.any(walking & ok) else 0.0

    # 상체 비틀림 바로잡기: 어깨선이 골반선보다 평균적으로 한쪽으로 돌아가 있으면(깊이 오차) 그만큼 되돌림
    if TWIST_FIX > 0:
        def _yaw(a, b):
            l = seq[:, a, [0, 2]] - seq[:, b, [0, 2]]
            return np.arctan2(l[:, 1], l[:, 0])
        tw = np.angle(np.exp(1j * (_yaw(11, 12) - _yaw(23, 24))))     # 어깨 - 골반 (라디안, -pi~pi)
        tw = np.clip(tw, -np.radians(60), np.radians(60))
        ww2 = moving_avg(walking.astype(float), 2 * GAIT_BLEND + 1)
        bias = moving_avg(tw, 25) * ww2 * TWIST_FIX                     # 느린 평균만 (걸음마다 흔들림은 유지)
        upper = list(range(0, 23))
        rel = seq[:, upper] - hip[:, None]
        c, sn = np.cos(-bias), np.sin(-bias)
        x, z = rel[..., 0].copy(), rel[..., 2].copy()
        # yaw = atan2(z, x) 기준으로 -bias 만큼 회전
        rel[..., 0] = c[:, None] * x - sn[:, None] * z
        rel[..., 2] = sn[:, None] * x + c[:, None] * z
        seq = seq.copy()
        seq[:, upper] = rel + hip[:, None]
        out = seq.copy()
        global _last_twist
        _last_twist = float(np.degrees(np.median(np.abs(moving_avg(tw, 25)[walking])))) if np.any(walking) else 0.0

    ankL, ankR = seq[:, 27, [0, 2]], seq[:, 28, [0, 2]]
    gap = moving_avg(np.sum((ankL - ankR) * u, axis=1), 5)      # +: 왼발이 앞

    # 발 디딜 순간: 걷는 구간마다 골반이 STEP_LEN만큼 갈 때마다 한 걸음 (보폭 일정 = 리듬 일정)
    # 데이터의 다리 앞뒤 움직임은 걸음을 놓치기 때문에, 걸음 박자는 이동 거리로 만든다.
    step_d = np.r_[0, np.linalg.norm(np.diff(hip[:, [0, 2]], axis=0), axis=1)]
    plants = {0: [], 1: []}
    raw_off = {0: [], 1: []}
    hip_line = moving_avg(hip[:, [0, 2]], 25)                    # 걷는 경로 (골반의 걸음마다 좌우 흔들림을 뺀 선) 기준으로 발 위치를 정함
    t = 0
    while t < T:
        if not walking[t]:
            t += 1
            continue
        e = t
        while e + 1 < T and walking[e + 1]:
            e += 1
        if e - t >= 6:
            cum = np.cumsum(step_d[t:e + 1]) - step_d[t]
            seg_speed = cum[-1] / max((e - t) / FPS, 1e-6)
            step_len = float(np.clip(seg_speed / MAX_CADENCE, STEP_LEN, STEP_MAX))   # 빠르면 보폭을 늘려 박자를 늦춤
            n = int(cum[-1] // step_len)
            if n >= 2:
                L = cum[-1] / n                                  # 구간 길이에 맞게 보폭 살짝 조정
                ev = [t + int(np.searchsorted(cum, i * L)) for i in range(n + 1)]
                k = 0 if gap[t] > 0 else 1                       # 시작할 때 앞에 있던 발부터
                for i in range(n):
                    t0, t1 = ev[i], min(ev[i + 1], e)
                    if t1 <= t0:
                        continue
                    tm = (t0 + t1) // 2
                    a = 27 if k == 0 else 28
                    body_left = np.sign(np.dot(seq[tm, 23, [0, 2]] - seq[tm, 24, [0, 2]], lat[tm])) or 1.0
                    own = (body_left if k == 0 else -body_left) * lat[tm]          # 이 발의 '자기 쪽' (수평)
                    off = float(np.dot(seq[tm, a, [0, 2]] - hip[tm, [0, 2]], own))  # + = 자기 쪽, - = 중심선 넘어 교차
                    if FOOT_CENTER is None:                                       # (이전 방식) 자기 쪽에만, 범위 안으로
                        anchor = hip[tm, [0, 2]] + np.clip(abs(off), FOOT_HALF_W[0], FOOT_HALF_W[1]) * own
                        plants[k].append((t0, t1, anchor))
                    else:
                        raw_off[k].append((len(plants[k]), off, hip_line[tm].copy(), own.copy()))
                        plants[k].append((t0, t1, None))
                    k = 1 - k
        t = e + 1
    # 발 위치: 원본 모델처럼 중심선에서 FOOT_CENTER 쪽에 디딤. 걸음마다의 차이(교차 포함)는 원본에서 일부 살림
    # (데이터의 왼발·오른발 평균 위치는 깊이 오차로 좌우가 달라서, 평균은 맞추고 걸음마다 차이만 남김)
    for k in (0, 1):
        if not raw_off[k]:
            continue
        med = np.median([o for _, o, _, _ in raw_off[k]])
        for j, off, hp_, own in raw_off[k]:
            if FOOT_CENTER == "raw":                              # lite: 원본에서 디딘 옆 위치 그대로
                d = float(np.clip(off, -0.10, 0.20))
            else:
                d = float(np.clip(FOOT_CENTER + (off - med) * FOOT_VAR_KEEP, -0.06, 0.12))
            t0, t1, _ = plants[k][j]
            plants[k][j] = (t0, t1, hp_ + d * own)

    # 디딘 발 신호: +1 = 왼발로 디딤, -1 = 오른발로 디딤 (부드럽게)
    stance_sig = np.zeros(T)
    for k in (0, 1):
        for t0, t1, _ in plants[k]:
            stance_sig[t0:t1 + 1] = 1.0 if k == 0 else -1.0
    stance_sig = moving_avg(stance_sig, 7)

    # 발 목표 위치 (수평)
    target = np.stack([ankL, ankR], axis=1).copy()
    weight = np.zeros((T, 2))
    lift = np.zeros((T, 2))
    for k in (0, 1):
        pl = plants[k]
        for j, (t0, t1, anc) in enumerate(pl):
            target[t0:t1 + 1, k] = anc
            weight[t0:t1 + 1, k] = 1
            if j + 1 < len(pl):                                 # 다음 디딤까지 스윙
                n0, n1, nanc = pl[j + 1]
                if n0 - t1 <= 2 * FPS:
                    ts = np.arange(t1 + 1, n0)
                    if len(ts):
                        x = (ts - t1) / (n0 - t1)
                        x = x * x * (3 - 2 * x)                 # 부드럽게 출발·도착
                        target[ts, k] = anc + (nanc - anc) * x[:, None]
                        weight[ts, k] = 1
                        lift[ts, k] = np.sin(np.pi * (ts - t1) / (n0 - t1))
    if EDGE_FIX:                                                # 걷기 시작·끝 첫/마지막 걸음: 원래 발 위치에서 디딤 자리까지 이어서 옮김
        N = 8                                                   # (안 그러면 한 프레임에 발이 10~20cm 순간이동)
        for k in (0, 1):
            raw = np.stack([ankL, ankR], axis=1)[:, k]
            for j, (t0, t1, anc) in enumerate(plants[k]):
                if j == 0 or weight[t0 - 1, k] == 0:            # 앞에 스윙이 없는 디딤 → 들어오는 스윙
                    ts = np.arange(max(t0 - N, 0), t0)
                    ts = ts[weight[ts, k] == 0]
                    if len(ts):
                        x = (ts - ts[0] + 1) / (t0 - ts[0] + 1); x = x * x * (3 - 2 * x)
                        target[ts, k] = raw[ts] + (anc - raw[ts]) * x[:, None]
                        weight[ts, k] = 1
                        lift[ts, k] = np.sin(np.pi * x) * 0.5
                if t1 + 1 < T and weight[t1 + 1, k] == 0:       # 뒤에 스윙이 없는 디딤 → 나가는 스윙
                    ts = np.arange(t1 + 1, min(t1 + 1 + N, T))
                    ts = ts[weight[ts, k] == 0]
                    if len(ts):
                        x = (ts - t1) / (ts[-1] - t1 + 1); x = x * x * (3 - 2 * x)
                        target[ts, k] = anc + (raw[ts] - anc) * x[:, None]
                        weight[ts, k] = 1
                        lift[ts, k] = np.sin(np.pi * x) * 0.5
    w = moving_avg(weight, GAIT_BLEND)                          # 걷기 구간 경계에서 서서히

    for k, (a, pts) in enumerate([(27, [27, 29, 31]), (28, [28, 30, 32])]):
        shift = (target[:, k] - seq[:, a, [0, 2]]) * w[:, k:k + 1]
        out[:, pts, 0] += shift[:, None, 0]
        out[:, pts, 2] += shift[:, None, 1]
        out[:, pts, 1] += (SWING_LIFT * lift[:, k] * w[:, k])[:, None]

    # 런웨이 골반 움직임 (걷는 구간에서만)
    walk_w = np.clip(w.max(axis=1), 0, 1)
    _, _, _, lr0, _ = body_frame(out - ((out[:, 23] + out[:, 24]) / 2)[:, None])
    lr_h = lr0.copy(); lr_h[:, 1] = 0; lr_h = unit(lr_h)                  # 몸 왼쪽 (수평)
    body_pts = [j for j in range(33) if j not in (25, 26, 27, 28, 29, 30, 31, 32)]
    sway = (HIP_SWAY * stance_sig * walk_w)[:, None] * lr_h               # 디딘 발 쪽으로 골반 이동
    out[:, body_pts] += sway[:, None]
    out[:, [25, 26]] += sway[:, None]
    gap_now = np.sum((out[:, 27, [0, 2]] - out[:, 28, [0, 2]]) * u, axis=1)
    phase = np.clip(gap_now / STEP_LEN, -1, 1) * walk_w                   # +1: 왼발이 앞
    pc = (out[:, 23] + out[:, 24]) / 2
    yaw = np.radians(HIP_YAW) * phase                                     # 왼발이 앞이면 왼쪽 골반이 앞으로
    upv = np.tile([0.0, 1.0, 0.0], (T, 1))
    fwd_h = np.zeros((T, 3)); fwd_h[:, 0], fwd_h[:, 2] = u[:, 0], u[:, 1]
    sgn = np.sign(np.sum(np.cross(upv, lr_h) * fwd_h, axis=1))            # 위쪽 축 회전 방향 맞추기
    sgn[sgn == 0] = 1
    out[:, [23, 24]] = rotate(out[:, [23, 24]], pc, upv, -yaw * sgn)
    if HIP_TILT > 0:                                                      # 디딘 발 쪽 골반을 올림 (앞 방향 축 둘레로 회전)
        tilt = np.radians(HIP_TILT) * stance_sig * walk_w
        best = None
        for s_ in (1.0, -1.0):                                            # 회전 방향 확인: 왼발 디딤 → 왼쪽 골반이 위
            cand = rotate(out[:, [23, 24]], pc, fwd_h, s_ * tilt)
            score = np.sum((cand[:, 0, 1] - cand[:, 1, 1]) * stance_sig)
            if best is None or score > best[0]:
                best = (score, cand)
        out[:, [23, 24]] = best[1]

    # 다리 꼬임 방지: 걷는 중 발목이 골반 중심선을 넘어 반대편으로 가지 않게 옆으로 밀어냄
    hipc = (out[:, 23] + out[:, 24]) / 2
    bl = np.sign(np.sum((seq[:, 23, [0, 2]] - seq[:, 24, [0, 2]]) * lat, axis=1))
    bl[bl == 0] = 1
    latb = lat * moving_avg(bl, 9)[:, None]                                # 몸 왼쪽 (수평)
    latb = latb / np.maximum(np.linalg.norm(latb, axis=1, keepdims=True), 1e-6)
    # 디딘 발은 땅에 고정해야 하므로 건드리지 않고, 든 발(스윙)만 민다 (디딘 발을 밀면 다시 미끄러짐)
    stw = np.zeros((T, 2))
    for k in (0, 1):
        for t0, t1, _ in plants[k]:
            stw[t0:t1 + 1, k] = 1
    stw = moving_avg(stw, 5)
    uncross = 0
    for k, (a, pts, sgn_side) in enumerate([(27, [27, 29, 31], 1.0), (28, [28, 30, 32], -1.0)]):
        lo = sgn_side * np.sum((out[:, a, [0, 2]] - hipc[:, [0, 2]]) * latb, axis=1)
        free = 1 - stw[:, k]
        need = np.maximum(MIN_FOOT_SIDE - lo, 0) * free
        need = np.max(np.stack([np.roll(need, j) for j in range(-3, 4)]), axis=0)   # 앞뒤 3프레임까지 넓혀서
        need = moving_avg(need, 7) * walk_w * free                             # 부드럽게 (갑자기 튀지 않게)
        uncross += int((need > 1e-3).sum())
        out[:, pts, 0] += (sgn_side * need * latb[:, 0])[:, None]
        out[:, pts, 2] += (sgn_side * need * latb[:, 1])[:, None]

    # 다리 길이 (데이터 중앙값)
    legs = [(23, 25, 27), (24, 26, 28)]
    la = [np.median(np.linalg.norm(seq[:, kk] - seq[:, h], axis=1)) for h, kk, a in legs]
    lb = [np.median(np.linalg.norm(seq[:, a] - seq[:, kk], axis=1)) for h, kk, a in legs]

    if SYM_BONES:
        la = [0.5 * (la[0] + la[1])] * 2
        lb = [0.5 * (lb[0] + lb[1])] * 2
    # 골반 높이: 디딘 다리가 거의 펴지도록(무릎 STANCE_KNEE_MIN도) 골반을 올리거나 내림 (데이터는 무릎이 굽은 채 걸어서 절뚝거려 보임)
    th = np.radians(STANCE_KNEE_MIN)
    tgt = np.full(T, np.nan)
    for i, (h, kk, a) in enumerate(legs):
        D = np.sqrt(la[i] ** 2 + lb[i] ** 2 - 2 * la[i] * lb[i] * np.cos(th))
        hor2 = np.sum((out[:, a, [0, 2]] - out[:, h, [0, 2]]) ** 2, axis=1)
        dy_i = out[:, a, 1] + np.sqrt(np.maximum(D ** 2 - hor2, (0.5 * D) ** 2)) - out[:, h, 1]
        m = stw[:, i] > 0.5
        tgt[m] = np.where(np.isnan(tgt[m]), dy_i[m], np.minimum(tgt[m], dy_i[m]))
    ok = ~np.isnan(tgt)
    dy = np.interp(np.arange(T), np.where(ok)[0], tgt[ok]) if ok.sum() > 1 else np.zeros(T)
    dy = np.clip(moving_avg(dy, 7), -MAX_DROP, MAX_RAISE) * walk_w
    drop = -dy
    body = [j for j in range(33) if j not in (25, 26, 27, 28, 29, 30, 31, 32)]
    out[:, body, 1] -= drop[:, None]
    out[:, [25, 26], 1] -= drop[:, None]                         # 무릎은 IK가 다시 놓음

    # 무릎 다시 계산 (발목이 다리 길이보다 멀면 발목을 끌어당김)
    _, _, _, _, body_fwd = body_frame(out - ((out[:, 23] + out[:, 24]) / 2)[:, None])
    for i, (h, kk, a) in enumerate(legs):
        newK, newA = _two_bone(out[:, h], out[:, kk], out[:, a], la[i], lb[i], body_fwd)
        pull = newA - out[:, a]
        out[:, kk] = newK
        feet = [27, 29, 31] if i == 0 else [28, 30, 32]
        out[:, feet] += pull[:, None]
    out_arm0 = out.copy()                                                 # 잔떨림 제거 전 팔 (원본 흔들림 크기 재는 용)
    # 걷는 중 팔 잔떨림 줄이기: 어깨 기준·몸 기준 좌표에서 팔꿈치와 손을 부드럽게
    if ARM_SMOOTH > 1:
        hipc = (out[:, 23] + out[:, 24]) / 2
        _, _, upb, lrb, fwdb = body_frame(out - hipc[:, None])
        B = np.stack([lrb, upb, fwdb], axis=1)                            # (T,3,3) 행 = 축
        for sh, chain in [(11, [13, 15, 17, 19, 21]), (12, [14, 16, 18, 20, 22])]:
            d = out[:, chain] - out[:, sh][:, None]
            loc = np.einsum('tij,tnj->tni', B, d)
            sm = moving_avg(loc, ARM_SMOOTH)
            loc = loc + (sm - loc) * walk_w[:, None, None]
            out[:, chain] = out[:, sh][:, None] + np.einsum('tij,tni->tnj', B, loc)

    # 팔 흔들기: 팔이 아래로 내려와 있을 때만 (손을 허리에 얹은 포즈는 그대로)
    hipc = (out[:, 23] + out[:, 24]) / 2
    _, _, upb, lrb, fwdb = body_frame(out - hipc[:, None])
    axis = unit(np.cross(fwdb, upb))                                      # +각도 = 팔을 앞으로
    gap_now = np.sum((out[:, 27, [0, 2]] - out[:, 28, [0, 2]]) * u, axis=1)
    phase = np.clip(gap_now / STEP_LEN, -1, 1)
    for sh, chain, sgn in ([(11, [13, 15, 17, 19, 21], -1.0), (12, [14, 16, 18, 20, 22], 1.0)] if ARM_REPLACE else []):
        elbow, wrist = chain[0], chain[1]
        ea = np.degrees(np.arccos(np.clip(np.sum(unit(out[:, sh] - out[:, elbow]) * unit(out[:, wrist] - out[:, elbow]), axis=1), -1, 1)))
        down = np.sum(unit(out[:, wrist] - out[:, sh]) * -upb, axis=1)  # 팔이 아래를 향하는 정도
        hang = np.clip((ea - 130) / 25, 0, 1) * np.clip((down - 0.7) / 0.2, 0, 1)   # 팔꿈치가 펴져 있고 아래로 내린 팔만
        hang = moving_avg(hang, 5) * walk_w
        # 원본 팔의 앞뒤 흔들림은 옛 걸음 박자를 따라가서 새 다리와 어긋남(같은 쪽 팔다리가 함께 나감)
        # → 팔의 앞뒤 각도에서 느린 부분(팔 위치·포즈)만 남기고, 흔들림은 새 다리 박자의 반대로 다시 넣음
        d = out[:, wrist] - out[:, sh]
        theta = np.arctan2(np.sum(d * fwdb, axis=1), np.sum(d * -upb, axis=1))   # + = 팔이 앞으로
        slow = moving_avg(theta, ARM_SLOW)
        amp = np.radians(ARM_SWING)
        if ARM_AUTO:                                                       # 원본 팔이 흔들리던 크기 그대로 (박자만 새 다리에 맞춤)
            m = hang > 0.5
            d0 = out_arm0[:, wrist] - out_arm0[:, sh]
            th0 = np.arctan2(np.sum(d0 * fwdb, axis=1), np.sum(d0 * -upb, axis=1))
            amp = np.sqrt(2) * np.std((th0 - moving_avg(th0, ARM_SLOW))[m]) if m.sum() > 20 else amp
            amp = np.clip(amp, np.radians(3), np.radians(15))
        target = slow + amp * sgn * phase                                  # 왼발이 앞 → 왼팔은 뒤, 오른팔은 앞
        ang = (target - theta) * hang
        out[:, chain] = rotate(out[:, chain], out[:, sh], axis, ang)

    # 두 발 기울기 맞추기: 각 발의 기울기 분포를 두 발 평균 쪽으로 옮김 (움직임은 유지)
    if FOOT_PITCH_SYM:
        def _pitch(a, he, to):
            return np.arctan2(out[:, to, 1] - out[:, he, 1], np.linalg.norm(out[:, to, [0, 2]] - out[:, he, [0, 2]], axis=1))
        feet = [(27, 29, 31), (28, 30, 32)]
        meds = [np.median(_pitch(*f)) for f in feet]
        target = np.mean(meds)
        global _last_pitch
        _last_pitch = (np.degrees(meds[0]), np.degrees(meds[1]), np.degrees(target))
        for (a, he, to), m in zip(feet, meds):
            dlt = np.full(T, target - m)
            fd = out[:, to] - out[:, he]
            fd[:, 1] = 0
            axis = unit(np.cross(fd, np.tile([0.0, 1.0, 0.0], (T, 1))))       # 발 옆 방향 (수평)
            best = None
            for sgn in (1.0, -1.0):                                            # 회전 방향 확인
                cand = rotate(out[:, [he, to]], out[:, a], axis, sgn * dlt)
                p = np.median(np.arctan2(cand[:, 1, 1] - cand[:, 0, 1], np.linalg.norm(cand[:, 1, [0, 2]] - cand[:, 0, [0, 2]], axis=1)))
                if best is None or abs(p - target) < best[0]:
                    best = (abs(p - target), cand)
            out[:, [he, to]] = best[1]

    # 발끝 좌우 방향 맞추기 (발목 기준으로 뒤꿈치·발끝을 수직축 둘레로 돌림)
    if FOOT_YAW_FIX:
        hipc = (out[:, 23] + out[:, 24]) / 2
        _, _, _, lrb2, fwdb2 = body_frame(out - hipc[:, None])
        fb = unit(fwdb2 * np.array([1.0, 0.0, 1.0]))
        lb_ = unit(lrb2 * np.array([1.0, 0.0, 1.0]))
        blend = walk_w + (1 - walk_w) * FOOT_YAW_POSE
        upv = np.tile([0.0, 1.0, 0.0], (T, 1))
        yaw_before = []
        for a, he, to, side in [(27, 29, 31, 1.0), (28, 30, 32, -1.0)]:
            t_ = np.radians(TOE_OUT)
            tgt = unit(fb * np.cos(t_) + lb_ * (side * np.sin(t_)))
            f = unit((out[:, to] - out[:, a]) * np.array([1.0, 0.0, 1.0]))
            dang = np.arccos(np.clip(np.sum(f * tgt, axis=1), -1, 1))
            sgn_ = np.sign(np.sum(np.cross(f, tgt) * upv, axis=1))
            delta = moving_avg(dang * sgn_, 5) * blend
            yaw_before.append(np.degrees(np.median(-side * np.arctan2(np.sum(np.cross(fb, f) * upv, axis=1), np.sum(fb * f, axis=1)))))
            out[:, [he, to]] = rotate(out[:, [he, to]], out[:, a], upv, delta)
        global _last_yaw
        _last_yaw = yaw_before

    # 팔 흔들기·골반 회전 뒤에 손이 다시 몸에 들어갔을 수 있어 한 번 더 밀어냄
    hipc = (out[:, 23] + out[:, 24]) / 2
    relh, _ = fix_hands(out - hipc[:, None])
    out = relh + hipc[:, None]

    global _last_plants, _last_uncross
    _last_plants = plants
    _last_uncross = uncross
    n_steps = len(plants[0]) + len(plants[1])
    return out, n_steps, float(np.median(drop[drop > 1e-4])) if np.any(drop > 1e-4) else 0.0, w.max(axis=1) > 0.5


def leg_cross(seq, mask):
    """걷는 구간에서 왼발목이 오른발목보다 몸 오른쪽에 있는(다리가 꼬인) 프레임 수 (걷는 방향 기준)"""
    hip = (seq[:, 23] + seq[:, 24]) / 2
    vel = moving_avg(np.gradient(hip[:, [0, 2]], axis=0) * FPS, 9)
    lat = np.stack([-vel[:, 1], vel[:, 0]], axis=1)
    lat /= np.maximum(np.linalg.norm(lat, axis=1, keepdims=True), 1e-6)
    bl = np.sign(np.sum((seq[:, 23, [0, 2]] - seq[:, 24, [0, 2]]) * lat, axis=1))
    g = np.sum((seq[:, 27, [0, 2]] - seq[:, 28, [0, 2]]) * lat, axis=1) * bl
    return int(((g < 0) & mask).sum())


def body_cross(seq, mask):
    """걷는 구간에서 몸(골반) 좌우 기준으로 왼발목이 오른발목보다 오른쪽에 있는 프레임 수"""
    rel = seq - ((seq[:, 23] + seq[:, 24]) / 2)[:, None]
    _, _, _, lr, _ = body_frame(rel)
    lr[:, 1] = 0
    lr = unit(lr)
    g = np.sum((rel[:, 27] - rel[:, 28]) * lr, axis=1)
    return int(((g < 0) & mask).sum())


def foot_slide_curve(seq):
    """프레임별 디딘 발(덜 움직이는 발목)의 수평 속도 (m/s), 부드럽게"""
    v = np.stack([np.linalg.norm(np.gradient(seq[:, a, [0, 2]], axis=0), axis=1) * FPS for a in (27, 28)], axis=1).min(axis=1)
    return moving_avg(v, 5)


def planted_slide(seq, mask=None):
    """디딘 발 미끄러짐: 매 프레임 두 발목 중 덜 움직이는 발(= 디딘 발)의 수평 속도 평균 (m/s)"""
    v = np.stack([np.linalg.norm(np.diff(seq[:, a, [0, 2]], axis=0), axis=1) * FPS for a in (27, 28)], axis=1).min(axis=1)
    if mask is not None:
        v = v[mask[1:] & mask[:-1]]
    return float(v.mean()) if len(v) else 0.0


_last_plants = None
_last_src = None


def despike_arms(seq, thr=70.0, pad=3):
    """팔·손이 한두 프레임만 크게 튀는 곳(원본 데이터 오류)을 앞뒤 프레임으로 메움. 어깨 기준 좌표에서 처리"""
    out = seq.copy()
    n = 0
    for sh, chain in [(11, [13, 15, 17, 19, 21]), (12, [14, 16, 18, 20, 22])]:
        loc = out[:, chain] - out[:, sh][:, None]
        acc = np.linalg.norm(np.diff(loc, 2, axis=0), axis=2).max(axis=1) * FPS ** 2
        bad = np.zeros(len(seq), bool)
        bad[1:-1] = acc > thr
        bad = np.convolve(bad, np.ones(2 * pad + 1), "same") > 0
        good = np.where(~bad)[0]
        if bad.sum() == 0 or len(good) < 2:
            continue
        n += int(bad.sum())
        idx = np.arange(len(seq))
        for j in range(len(chain)):
            for c in range(3):
                loc[:, j, c] = np.interp(idx, good, loc[good, j, c])
        out[:, chain] = out[:, sh][:, None] + loc
    return out, n


def retime(seq):
    """몸 이동이 MAX_ROOT_SPEED보다 빠른 구간을 느리게 다시 샘플링 (프레임 수가 늘어남). 반환: (새 시퀀스, 원래 길이 대비 배율)"""
    T = len(seq)
    hip = (seq[:, 23] + seq[:, 24]) / 2
    v = np.linalg.norm(moving_avg(np.gradient(hip[:, [0, 2]], axis=0) * FPS, 9), axis=1)
    rate = np.maximum(moving_avg(np.maximum(1.0, v / MAX_ROOT_SPEED), 9), 1.0)   # 입력 1프레임이 출력 몇 프레임이 되는지
    tnew = np.r_[0, np.cumsum(rate[:-1])]
    q = np.arange(int(np.floor(tnew[-1])) + 1)
    src = np.interp(q, tnew, np.arange(T))
    i0 = np.floor(src).astype(int)
    f = (src - i0)[:, None, None]
    i1 = np.minimum(i0 + 1, T - 1)
    global _last_src
    _last_src = src                                    # 새 프레임마다 원래 몇 번째 프레임인지 (그래프를 원래 시간에 맞춰 그릴 때 사용)
    return seq[i0] * (1 - f) + seq[i1] * f, len(q) / T


def reground(seq):
    out = seq.copy()
    foot_y = out[:, 29:33, 1].min(axis=1)
    out[:, :, 1] -= foot_y[:, None]
    return out


def save_unity_csv(seq, path):
    T = seq.shape[0]
    arr = np.column_stack([np.repeat(np.arange(T), 33), np.tile(np.arange(33), T),
                           seq.reshape(-1, 3), np.ones(T * 33)])
    np.savetxt(path, arr, delimiter=",", header="frame,landmark,x,y,z,visibility", comments="",
               fmt=["%d", "%d", "%.6f", "%.6f", "%.6f", "%.1f"])


def z_jitter(rel):
    acc = np.diff(rel[:, :, 2], n=2, axis=0)
    return float(np.mean(np.abs(acc)))


# ---------------- 실행 ----------------
def run(name):
    seq = np.load(os.path.join(OUT_DIR, f"{name}_root.npy")).astype(float)
    seq, lat_info = straighten_path(seq)
    seq, turn_info = fix_turn_flips(seq)               # 한 프레임에 몸 방향이 뒤집히는 턴을 부드럽게
    print(f"  몸 방향이 한 프레임에 뒤집힌 곳을 앞뒤 프레임에 걸쳐 같은 방향으로 돌림: {', '.join(turn_info)}")
    hip_c = (seq[:, 23] + seq[:, 24]) / 2              # 걸어가는 경로(루트)는 그대로 보존
    rel0 = seq - hip_c[:, None]

    rel1, swaps = fix_leg_swap(rel0)
    rel2 = smooth(rel1)

    rel3 = fix_bone_length(rel2)
    rel2b = rel3.copy()                                # 다리 보정(깊이·무릎·발) 전 상태 (포즈 구간 되살리기용)

    gap_info = None
    npz_path = os.path.join(KP_DIR, f"{name}.npz")
    if LEG_FIX and IMG_FOOT_DEPTH > 0 and os.path.exists(npz_path):
        npz = np.load(npz_path, allow_pickle=True)
        if "image" in npz.files:
            P = image_points(npz)
            if len(P) == len(seq):
                gap_img, y0, cam_h = foot_gap_from_image(seq, P)
                rel3 = fix_foot_depth(rel3, gap_img)
                gap_info = (y0, cam_h)
            else:
                print(f"  (화면 좌표 프레임 수 {len(P)} != {len(seq)} → 영상 기반 발 깊이 보정 건너뜀)")

    if LEG_FIX:
        rel3, knee_n = fix_knees(rel3)
        rel3, stance_n = fix_stance_knee(rel3)
        rel3, foot_n = fix_feet(rel3)
    elif LITE:                                         # 가벼운 버전도 디딘 다리는 폄 (카메라를 볼 때 무릎이 굽어 엉거주춤해 보임)
        knee_n = 0
        rel3, stance_n = fix_stance_knee(rel3)
        rel3, foot_n = fix_feet(rel3)                  # 발 꺾임: 발끝이 뒤를 향해 발목이 꺾이는 것 바로잡기                  # 발끝이 뒤를 향해 발목이 꺾이는 것 바로잡기
    if LEG_FIX and LEG_POSE_KEEP > 0:                  # 걷지 않는 구간(포즈)은 원래 다리 자세를 더 살림
        v_ = np.linalg.norm(moving_avg(np.gradient(hip_c[:, [0, 2]], axis=0) * FPS, 9), axis=1)
        walk_ = moving_avg((moving_avg((v_ > WALK_SPEED).astype(float), 7) > 0.5).astype(float), 2 * GAIT_BLEND + 1)
        keep = (LEG_POSE_KEEP * (1 - walk_))[:, None, None]
        legj = list(range(25, 33))
        rel3[:, legj] = rel3[:, legj] + (rel2b[:, legj] - rel3[:, legj]) * keep
    rel3, torso_n = fix_torso(rel3)
    rel4, head_n = fix_head(rel3)
    rel5, hand_n = fix_hands(rel4)

    fixed = reground(rel5 + hip_c[:, None])
    if not LEG_FIX and not LITE:                       # 비교용: 다리 보정을 모두 뺀 결과만 따로 저장하고 끝
        path = os.path.join(OUT_DIR, f"{name}_noleg.csv")
        save_unity_csv(fixed, path)
        print(f"[{name}] 다리 보정 없이 저장 (비교용): {os.path.basename(path)}  frames {len(fixed)}")
        print("  뺀 것: 영상 기반 발 깊이, 무릎 꺾임, 디딘 다리 펴기, 발끝 방향, 걸음 합성(발 고정·박자·속도·몸 방향·상체 비틀림·팔 흔들기·발 각도)")
        print("  남긴 것: 다리 좌우 뒤바뀜, 부드럽게, 뼈 길이, 상체 기울기, 고개, 손")
        return
    gait = None
    stretch = 1.0
    pre_world = fixed.copy()                           # 걸음 합성 전 (그래프의 '보정 전' 발 미끄러짐)
    src_t = np.arange(len(fixed), dtype=float)
    if GAIT_SYNTH and MAX_ROOT_SPEED > 0:
        fixed, stretch = retime(fixed)
        src_t = _last_src
    if GAIT_SYNTH:
        before_gait = fixed.copy()
        fixed, n_steps, drop_med, walk_mask = synth_gait(fixed)
        # 걸음 합성(골반 회전·상체 비틀림 보정 등) 뒤에 고개 각도가 다시 제한을 넘을 수 있어 한 번 더 제한
        hc_ = (fixed[:, 23] + fixed[:, 24]) / 2
        relh_, _ = fix_head(fixed - hc_[:, None])
        fixed = reground(relh_ + hc_[:, None])
        hc_ = (fixed[:, 23] + fixed[:, 24]) / 2           # 손이 몸에 들어가지 않게 한 번 더 (걸음 합성 뒤)
        relh_, _ = fix_hands(fixed - hc_[:, None])
        fixed, spike_n = despike_arms(relh_ + hc_[:, None])   # 마지막에 팔·손 튀는 프레임 메움 (원본 24초 부근 손 튐)
        if LITE:                                       # 비교용: 가벼운 걸음 합성 결과만 따로 저장하고 끝
            path = os.path.join(OUT_DIR, f"{name}_3_lite.csv")
            save_unity_csv(fixed, path)
            print(f"[{name}] 가벼운 걸음 합성으로 저장 (비교용): {os.path.basename(path)}  frames {len(fixed)}")
            print(f"  몸 위치가 튀는 구간만 천천히: {len(seq)} -> {len(fixed)} 프레임 ({len(seq)/FPS:.1f}초 -> {len(fixed)/FPS:.1f}초), 좌우 다리 길이 같게: {'O' if SYM_BONES else 'X'}")
            print(f"  디딘 걸음 {n_steps}개, 걷는 구간 디딘 발 미끄러짐 {planted_slide(before_gait, walk_mask):.2f} -> {planted_slide(fixed, walk_mask):.2f} m/s")
            print(f"  디딘 걸음 {n_steps}개, 팔·손이 한 프레임에 튀는 곳 메움: {spike_n} 프레임")
            print("  고친 것: 발 미끄러짐(디딘 발 고정·무릎 IK, 몸 위치가 튀는 구간 천천히, 걷기 시작·끝 발 순간이동 제거), 디딘 다리 펴기,")
            print("           발 꺾임(발끝 방향·기울기 좌우 맞춤), 몸 방향(꾸준히 걷는 구간), 상체 평균 비틀림, 팔 박자(크기는 원본), 팔·손 튀는 프레임,")
            print("           발을 덜 들기, 골반 살짝 이동·기울기")
            print("  원본 그대로: 골반 회전, 발 디딘 옆 위치, 팔 모양·흔들림 크기, 턴·포즈")
            print("  (모든 버전 공통: 다리 좌우 뒤바뀜, 부드럽게, 뼈 길이, 상체 기울기, 고개, 손이 몸통 안)")
            return
        gait = (n_steps, drop_med, walk_mask, before_gait)
    np.save(os.path.join(OUT_DIR, f"{name}_fixed.npy"), fixed)
    save_unity_csv(fixed, os.path.join(OUT_DIR, f"{name}_2_fixed.csv"))
    # Unity에서 단계별로 비교할 수 있게 번호를 붙여 같이 저장 (0 raw → 1 앞으로 걷기 → 2 보정본 → 3 lite)
    raw_path = os.path.join(OUT_DIR, f"{name}_raw.npy")
    if os.path.exists(raw_path):
        save_unity_csv(np.load(raw_path).astype(float), os.path.join(OUT_DIR, f"{name}_0_raw.csv"))
    save_unity_csv(np.load(os.path.join(OUT_DIR, f"{name}_root.npy")).astype(float), os.path.join(OUT_DIR, f"{name}_1_root.csv"))

    # ---- 전후 비교 지표 ----
    bl0, bl5 = bone_lengths(rel0), bone_lengths(rel5)
    std0 = np.mean([bl0[b].std() for b in BONES]) * 100
    std5 = np.mean([bl5[b].std() for b in BONES]) * 100
    p0, p5 = head_pitch(rel0), head_pitch(rel5)
    def stance_knee(r):
        ka, sw = knee_angles(r), stance_weight(r)
        return np.median(np.where(sw[:, 0] >= sw[:, 1], ka[:, 0], ka[:, 1]))
    hin0, hin5 = hand_inside(rel0), hand_inside(rel5)
    T = len(seq)
    print(f"[{name}] frames {T}")
    print(f"  경로 좌우 벗어남(최대): {lat_info[0]*100:.0f} cm -> {lat_info[1]*100:.0f} cm (런웨이 일직선)")
    print(f"  뼈 길이 흔들림(평균 표준편차): {std0:.2f} cm -> {std5:.2f} cm")
    print(f"  z 떨림(평균 가속도):          {z_jitter(rel0)*1000:.2f} -> {z_jitter(rel5)*1000:.2f} (mm/frame^2)")
    j0 = np.abs(np.diff(rel0[:, 25:29, 2], axis=0)).max(axis=1)
    j5 = np.abs(np.diff(rel5[:, 25:29, 2], axis=0)).max(axis=1)
    print(f"  무릎·발목 z가 한 프레임에 8cm 넘게 튐: {int((j0 > 0.08).sum())} -> {int((j5 > 0.08).sum())} 프레임")
    print(f"  좌우 다리 뒤바뀜 바로잡음:    {swaps} 프레임")
    kf0, kf5 = knee_forward(rel0), knee_forward(rel5)
    print(f"  무릎이 뒤로 꺾임(왼/오른):    {int((kf0[:,0] < -KNEE_TOL).sum())}/{int((kf0[:,1] < -KNEE_TOL).sum())}"
          f" -> {int((kf5[:,0] < -KNEE_TOL).sum())}/{int((kf5[:,1] < -KNEE_TOL).sum())} 프레임 (보정 {knee_n})")
    tl0, tl5 = torso_lean(rel0)[0], torso_lean(rel5)[0]
    wob0 = np.std(tl0 - moving_avg(tl0, TORSO_WINDOW)); wob5 = np.std(tl5 - moving_avg(tl5, TORSO_WINDOW))
    print(f"  상체 평균 기울기(2초 평균, 중앙값): {np.median(moving_avg(tl0, TORSO_WINDOW)):.1f}도 -> {np.median(moving_avg(tl5, TORSO_WINDOW)):.1f}도,"
          f" 걸을 때 흔들림 {wob0:.1f}도 -> {wob5:.1f}도 (유지)")
    print(f"  고개 젖힘 {MAX_HEAD_BACK}도 초과:       {int((p0 < -MAX_HEAD_BACK).sum())} -> {int((p5 < -MAX_HEAD_BACK - 0.5).sum())} 프레임")
    print(f"  고개 숙임 {MAX_HEAD_FWD}도 초과:       {int((p0 > MAX_HEAD_FWD).sum())} -> {int((p5 > MAX_HEAD_FWD + 0.5).sum())} 프레임 (머리 보정 합계 {head_n})")
    print(f"  손이 몸통 안:                 {int((hin0 > 0).any(axis=1).sum())} -> {int((hin5 > 0).any(axis=1).sum())} 프레임 (밀어냄 {hand_n})")
    if gap_info:
        g0, g5 = rel0[:, 27, 2] - rel0[:, 28, 2], rel5[:, 27, 2] - rel5[:, 28, 2]
        print(f"  영상 기반 발 깊이: 카메라 높이 추정 {gap_info[1]:.2f} m, 지평선 y {gap_info[0]:.3f}")
        print(f"    두 발 앞뒤 간격(상위10%): {np.percentile(np.abs(g0), 90)*100:.0f} cm -> {np.percentile(np.abs(g5), 90)*100:.0f} cm,"
              f" 걸음 수 {count_steps(g0)} -> {count_steps(g5)}")
    ff0, ff5 = foot_forward(rel0), foot_forward(rel5)
    print(f"  발끝이 뒤를 향함(왼/오른):    {int((ff0[:,0] < 0).sum())}/{int((ff0[:,1] < 0).sum())}"
          f" -> {int((ff5[:,0] < 0).sum())}/{int((ff5[:,1] < 0).sum())} 프레임 (보정 {foot_n})")
    if gait:
        n_steps, drop_med, walk_mask, before_gait = gait
        print(f"  걸음 합성: 디딘 걸음 {n_steps}개, 골반 내림 중앙값 {drop_med*100:.1f} cm")
        print(f"    너무 빠른 이동 구간을 천천히: 전체 길이 {T} -> {len(fixed)} 프레임 ({T/FPS:.1f}초 -> {len(fixed)/FPS:.1f}초)")
        c0, c5 = leg_cross(before_gait, walk_mask), leg_cross(fixed, walk_mask)
        print(f"    걷는 중 발목이 골반 중심선을 넘어 다리가 꼬임: {c0} -> {c5} 프레임 (밀어냄 {_last_uncross})")
        b0, b5 = body_cross(before_gait, walk_mask), body_cross(fixed, walk_mask)
        print(f"    몸 기준 다리 꼬임(걷는 중): {b0} -> {b5} 프레임, 몸이 걷는 방향에서 돌아간 각도(중앙값) {_last_face:.0f}도 -> 맞춤")
        print(f"    상체(어깨) 평균 비틀림(걷는 중, 중앙값): {_last_twist:.0f}도 -> 0도로 맞춤")
        if FOOT_YAW_FIX:
            print(f"    발끝 방향(+ = 바깥, 중앙값): 왼 {_last_yaw[0]:.0f}도 / 오른 {_last_yaw[1]:.0f}도 -> 둘 다 바깥 {TOE_OUT}도 쪽으로")
        if FOOT_PITCH_SYM:
            print(f"    발 기울기(발끝 내려간 각도, 중앙값): 왼 {-_last_pitch[0]:.0f}도 / 오른 {-_last_pitch[1]:.0f}도 -> 둘 다 {-_last_pitch[2]:.0f}도")
        ka5 = knee_angles(fixed - ((fixed[:, 23] + fixed[:, 24]) / 2)[:, None])
        ln = {k: [b - a for a, b, _ in _last_plants[k]] for k in (0, 1)}
        print(f"    디딤 시간(프레임) 평균±편차 왼 {np.mean(ln[0]):.1f}±{np.std(ln[0]):.1f} / 오른 {np.mean(ln[1]):.1f}±{np.std(ln[1]):.1f}")
        kff = knee_forward(fixed - ((fixed[:, 23] + fixed[:, 24]) / 2)[:, None])
        print(f"    합성 후 무릎이 뒤로 꺾임(왼/오른): {int((kff[:,0] < -KNEE_TOL).sum())}/{int((kff[:,1] < -KNEE_TOL).sum())} 프레임")
        print(f"    걷는 구간에서 디딘 발 미끄러짐: {planted_slide(before_gait, walk_mask):.2f} -> {planted_slide(fixed, walk_mask):.2f} m/s"
              f" (전체 {planted_slide(before_gait):.2f} -> {planted_slide(fixed):.2f})")
    print(f"  디딘 다리 무릎 각도(중앙값): {stance_knee(rel0):.0f}도 -> {stance_knee(rel5):.0f}도 (180 = 완전히 폄, 보정 {stance_n})")

    # ---- 그래프: 보정 전(회색) vs 최종 결과(색) ----
    # 최종 결과는 걸음 합성·느리게 하기까지 모두 적용된 것. 느리게 한 구간이 있어 프레임 수가 늘었으므로
    # 각 프레임이 원래 몇 초였는지(src_t)로 가로축을 맞춰 그린다.
    t = np.arange(T) / FPS
    tA = np.asarray(src_t) / FPS
    relF = fixed - ((fixed[:, 23] + fixed[:, 24]) / 2)[:, None]
    blF, pF, hinF = bone_lengths(relF), head_pitch(relF), hand_inside(relF)
    fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    for b, col in [((23, 25), "tab:blue"), ((25, 27), "tab:orange")]:
        ax[0].plot(t, bl0[b] * 100, color=col, alpha=0.35, label=f"{BONE_NAMES[b]} before")
        ax[0].plot(tA, blF[b] * 100, color=col, label=f"{BONE_NAMES[b]} after")
    ax[0].set_ylabel("bone length (cm)")
    ax[0].set_title(f"{name}: before (raw p1_3) vs after (final p1_4)")
    ax[0].legend(ncol=2, fontsize=8)

    ax[1].plot(t, p0, color="gray", alpha=0.6, label="before")
    ax[1].plot(tA, pF, color="tab:red", label="after")
    ax[1].axhline(-MAX_HEAD_BACK, color="k", ls="--", lw=0.8)
    ax[1].axhline(MAX_HEAD_FWD, color="k", ls="--", lw=0.8)
    ax[1].set_ylabel("head pitch (deg)\n+forward / -back")
    ax[1].legend(fontsize=8)

    ax[2].plot(t, hin0.max(axis=1), color="gray", alpha=0.6, label="before")
    ax[2].plot(tA, hinF.max(axis=1), color="tab:green", label="after")
    ax[2].set_ylabel("hand inside torso\n(0 = outside)")
    ax[2].legend(fontsize=8)

    ax[3].plot(t, foot_slide_curve(pre_world), color="gray", alpha=0.6, label="before")
    ax[3].plot(tA, foot_slide_curve(fixed), color="tab:purple", label="after")
    ax[3].set_ylabel("planted foot slide\n(m/s, 0 = no slip)")
    ax[3].set_xlabel("time in original video (s)")
    ax[3].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{name}_fixed.png"), dpi=150)
    plt.close(fig)


def main():
    global LEG_FIX
    args = sys.argv[1:]
    only_lite = "--lite" in args
    args = [a for a in args if a != "--lite"]
    if "--noleg" in args:                              # 비교용: python scripts/p1_4_body_fix.py t1_pants_walk_turn --noleg
        LEG_FIX = False
        args = [a for a in args if a != "--noleg"]
    names = [os.path.basename(p)[:-len("_root.npy")] for p in glob(os.path.join(OUT_DIR, "*_root.npy"))]
    want = args if len(args) > 0 else TARGETS
    names = [n for n in names if n in want]
    for n in sorted(names):
        if not only_lite:
            run(n)                                     # 보정본 (+ 0 raw, 1 root CSV)
        if LEG_FIX:                                    # lite도 같이 만들어 비교용 3번으로 저장
            saved = {k: globals()[k] for k in LITE_KEYS}
            set_lite()
            run(n)
            globals().update(saved)


LITE_KEYS = ["LITE", "LEG_FIX", "HIP_SWAY", "HIP_YAW", "ARM_SWING", "ARM_SMOOTH", "ARM_REPLACE", "FACE_WALK", "TWIST_FIX",
             "SPEED_SMOOTH", "PATH_SMOOTH", "FOOT_YAW_FIX", "FOOT_PITCH_SYM", "MAX_HEAD_FWD", "MIN_FOOT_SIDE", "FOOT_HALF_W",
             "MAX_CADENCE", "STEP_MAX", "HIP_TILT", "ARM_AUTO", "SWING_LIFT", "FOOT_CENTER", "MAX_RAISE"]


def set_lite():
    """lite: 원본 워킹 모션을 살리고 미끄러짐·발 꺾임·팔 박자 등 거슬리는 것만 고침"""
    global LITE, LEG_FIX, HIP_SWAY, HIP_YAW, ARM_SWING, ARM_SMOOTH, ARM_REPLACE, FACE_WALK, TWIST_FIX, SPEED_SMOOTH
    global PATH_SMOOTH, FOOT_YAW_FIX, FOOT_PITCH_SYM, MAX_HEAD_FWD, MIN_FOOT_SIDE, FOOT_HALF_W, MAX_CADENCE, STEP_MAX
    global HIP_TILT, ARM_AUTO, SWING_LIFT, FOOT_CENTER, MAX_RAISE
    LITE, LEG_FIX = True, False
    HIP_YAW, ARM_SMOOTH = 0.0, 1                       # 골반 회전·팔 모양은 원본 그대로
    ARM_REPLACE, ARM_AUTO = True, True                 # 팔: 원본 흔들림 크기는 그대로, 박자만 새 다리와 반대로 (걸음을 새로 계산하면 팔만 옛 박자라 같은 쪽 팔다리가 함께 나감)
    SWING_LIFT = 0.035                                 # 발을 덜 들어 행진 느낌 줄임 (원본처럼 무릎을 덜 굽힘)
    HIP_SWAY, HIP_TILT = 0.015, 3.0                    # 모델 워킹: 디딘 발 쪽으로 골반 살짝 이동·기울기 (원본보다 조금만 더)
    FACE_WALK, TWIST_FIX, SPEED_SMOOTH, PATH_SMOOTH = 1.0, 1.0, 1, 1   # 몸 방향(꾸준히 걷는 구간만)·상체 평균 비틀림은 바로잡음 (턴·포즈와 걸음마다 흔들림은 원본)
    FOOT_YAW_FIX, FOOT_PITCH_SYM = True, True          # 발목 각도는 보정본과 같게 (발끝 좌우 방향·내려간 각도 좌우 맞춤)
    MAX_HEAD_FWD, MAX_RAISE = 10, 0.06
    MIN_FOOT_SIDE, FOOT_HALF_W, FOOT_CENTER = -1.0, (0.0, 0.3), None   # 발 디딘 옆 위치는 데이터 그대로 (자기 쪽, 최대 30cm)
    MAX_CADENCE, STEP_MAX = 1.5, 0.6

if __name__ == "__main__":
    main()
