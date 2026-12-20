"""
add_root_motion_for_unity.py  (Unity 영상 표시용: 제자리걸음 → 실제로 걸어가기)

분류에는 쓰지 않는다. fix_knees_for_unity.py 결과(v3)를 받아 화면용 관절 CSV(v4)를 새로 만든다 (프레임 수·번호는 그대로).
문제: MediaPipe 3D 좌표는 골반이 항상 원점이라 캐릭터가 제자리에서 걷는다.
해결 (과제 3의 p1_3 거리 추정 + p1_4 '디딘 발 고정' 방식):
  1) 카메라가 고정이므로 화면에서 멈춰 있는 발 = 디딘 발. 디딘 구간(L_HOLD, R_HOLD)은 발의 화면 속도로 찾은 값
  2) 카메라까지 거리 = 초점거리 x 몸통 길이 / 화면 속 몸통 길이 (p1_3). 디딘 발의 화면 높이로 발마다 바닥 위치를 구함
  3) 디딘 발은 그 자리에 고정, 든 발은 다음 자리로 이동, 골반은 두 발의 가운데 + 화면에서 본 좌우 흔들림
  4) 무릎은 Unity 캐릭터(Mia)의 다리 길이로 2-bone IK. 상체·팔·머리·몸 방향은 v3 그대로
실행: python scripts/add_root_motion_for_unity.py <입력 csv> <test_video.npz> <bones.csv> <출력 csv>
      bones.csv = results/unity/mia_bones_v3.csv: v3를 재생할 때 PredictionCapture가 저장하는 Mia의 뼈 위치 (다리 길이와 골반 회전을 읽는 데만 씀)
"""
import csv
import sys
import numpy as np
from p1_4_body_fix import image_points, median_filter, moving_avg, unit, TOE_OUT
from fix_knees_for_unity import body_axes, load

FOV_DEG = 65           # 세로로 찍은 휴대폰 동영상의 세로 화각 가정 (이동 거리는 이 값에 따라 달라짐)
UNITY_SCALE = 5.0      # BlazeDataExtraction.human_size_scale
L_HOLD = [(0, 26), (43, 63), (79, 102), (117, 139), (150, 261), (275, 299), (315, 337), (351, 375), (388, 415)]
R_HOLD = [(0, 8), (20, 43), (60, 82), (97, 116), (131, 234), (253, 278), (296, 317), (334, 353), (367, 395), (409, 415)]
FOOT_PITCH = 56        # 디딘 발의 발목→발끝 내려간 각도 (도). 구두를 신은 Mia의 기본 자세 기준
MAX_TWIST = 35         # 디딘 발과 몸 정면의 최대 각도 (도). 턴에서 넘으면 발끝을 축으로 발이 돎
LIFT = 0.05            # 든 발 높이 (m)
HEEL_UP = 12           # 든 발의 발끝이 더 내려가는 각도 (도)
KNEE = 172             # 디딘 다리 무릎 각도 최대값 (도)
ANKLE_BACK = 0.04      # 두 발목의 가운데가 골반보다 뒤에 있는 거리 (m)
HIP_SMOOTH = 15        # 골반 경로 이동평균 창 (프레임)
FLIP = np.array([-1.0, 1.0, -1.0])   # 데이터 좌표 ↔ Unity 좌표


def read_bones(path):
    B = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if int(r["frame"]) >= 0:
                B.setdefault(r["bone"], []).append([float(r[k]) for k in ("x", "y", "z", "qx", "qy", "qz", "qw")])
    return {k: np.array(v) for k, v in B.items()}


def rotate_q(q, v):
    """쿼터니언 q (T,4: x,y,z,w)로 벡터 v 회전"""
    u, w = q[:, :3], q[:, 3:4]
    v = np.broadcast_to(v, u.shape)
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def ease(n):
    x = np.arange(1, n + 1) / (n + 1)
    return x * x * (3 - 2 * x)


def fill(holds, value, T):
    """디딘 구간은 value[i], 사이(스윙)는 부드럽게 이어 줌"""
    value = np.asarray(value, float)
    out = np.zeros((T,) + value.shape[1:])
    for i, (a, b) in enumerate(holds):
        out[a:b + 1] = value[i]
        if i + 1 < len(holds):
            n = holds[i + 1][0] - b - 1
            s = ease(n).reshape((n,) + (1,) * (value.ndim - 1))
            out[b + 1:b + 1 + n] = value[i] + (value[i + 1] - value[i]) * s
    return out


def unblur(y):
    """Unity 쪽 CSV 로더의 5프레임 이동평균(앞 두 프레임은 이미 평균된 값)을 거친 뒤 y가 되는 입력을 구함"""
    T = len(y)
    S = np.eye(T)
    for k in range(T):
        S[k] = S[max(0, k - 2):min(T, k + 3)].mean(axis=0)
    D = np.diff(np.eye(T), 2, axis=0)
    flat = y.reshape(T, -1)
    x = np.linalg.solve(S.T @ S + 0.02 * D.T @ D, S.T @ flat)
    return x.reshape(y.shape), np.abs(S @ x - flat).max()


def main(src, npz_path, bones_path, dst):
    v3, vis = load(src)
    T = len(v3)
    npz = np.load(npz_path, allow_pickle=True)
    P = image_points(npz)
    aspect = npz["size"][0] / npz["size"][1]
    holds = [L_HOLD, R_HOLD]
    feet = [[27, 29, 31], [28, 30, 32]]
    B = read_bones(bones_path)

    # ---- 1) 카메라까지 거리와 디딘 발의 바닥 위치 (실제 m) ----
    f = 0.5 / np.tan(np.radians(FOV_DEG / 2))
    mid = lambda X, a, b: (X[:, a] + X[:, b]) / 2
    torso = np.median(np.linalg.norm(mid(v3, 11, 12) - mid(v3, 23, 24), axis=1))
    torso_img = np.abs(mid(P, 11, 12)[:, 1] - mid(P, 23, 24)[:, 1])
    Z = f * torso / moving_avg(median_filter(torso_img, 15), 9)
    low = np.stack([P[:, p, 1].max(axis=1) for p in feet], axis=1)
    on = np.zeros((T, 2), bool)
    for k in (0, 1):
        for a, b in holds[k]:
            on[a:b + 1, k] = True
    tt, kk = np.where(on)
    (y0, fh), *_ = np.linalg.lstsq(np.column_stack([np.ones(len(tt)), 1 / Z[tt]]), low[tt, kk], rcond=None)
    spots = []
    for k in (0, 1):
        s = []
        for a, b in holds[k]:
            z = fh / (np.median(low[a:b + 1, k]) - y0)
            s.append([(np.median(P[a:b + 1, feet[k][0], 0]) - 0.5) * aspect * z / f, z])
        spots.append(np.array(s))
    real = [spots[0].copy(), spots[1].copy()]

    # 영상의 사람 → Mia 다리 길이 비율로 줄임 (보폭과 다리 길이의 비율 유지)
    length = lambda a, b: np.median(np.linalg.norm(B[a][:, :3] - B[b][:, :3], axis=1)) / UNITY_SCALE
    la, lb, lf = length("LeftUpperLeg", "LeftLowerLeg"), length("LeftLowerLeg", "LeftFoot"), length("LeftFoot", "LeftToes")
    leg = np.median(np.linalg.norm(v3[:, 25] - v3[:, 23], axis=1) + np.linalg.norm(v3[:, 27] - v3[:, 25], axis=1))
    ratio = (la + lb) / leg

    # ---- 2) 발 방향, 디딘 발끝 고정 ----
    _, fwd = body_axes(v3)
    body_yaw = np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2]))
    ankle, foot_dir = [], []
    for k, side in ((0, 1.0), (1, -1.0)):
        out_yaw = body_yaw + side * np.radians(TOE_OUT)     # 왼쪽 = 정면에서 +yaw (데이터 좌표)
        yaw_h = np.array([np.median(out_yaw[a:min(b, 240) + 1] if a < 240 else out_yaw[a:b + 1]) for a, b in holds[k]])
        yaw = fill(holds[k], yaw_h, T)
        tw = np.radians(MAX_TWIST)
        yaw = moving_avg(np.clip(yaw, out_yaw - tw, out_yaw + tw), 5)
        swing = np.zeros(T)
        for (a, b), (c, _) in zip(holds[k][:-1], holds[k][1:]):
            swing[b + 1:c] = np.sin(np.pi * np.arange(1, c - b) / (c - b)) ** 2
        pitch = np.radians(FOOT_PITCH + HEEL_UP * swing)
        flat = np.column_stack([np.sin(yaw), np.zeros(T), np.cos(yaw)])
        direction = flat * np.cos(pitch)[:, None] - np.array([0, 1.0, 0]) * np.sin(pitch)[:, None]
        # 디딤마다 발끝 위치를 고정하고 발목은 발끝에서 거꾸로 구함 (턴에서 발끝을 축으로 돌게)
        toe_h = [real[k][i] * ratio + lf * np.median(direction[a:b + 1][:, [0, 2]], axis=0) for i, (a, b) in enumerate(holds[k])]
        toe_xz = fill(holds[k], toe_h, T)
        toe = np.column_stack([toe_xz[:, 0], LIFT * swing, toe_xz[:, 1]])
        ankle.append(toe - direction * lf)
        foot_dir.append(direction)

    # ---- 3) 골반 경로: 두 발의 가운데(부드럽게) + 화면에서 본 좌우 흔들림 ----
    centre = (ankle[0] + ankle[1]) / 2
    sway = (mid(P, 23, 24)[:, 0] - mid(P, 27, 28)[:, 0]) * aspect * Z / f * ratio
    hip = moving_avg(centre, HIP_SMOOTH) + ANKLE_BACK * moving_avg(fwd, HIP_SMOOTH)
    hip[:, 0] += moving_avg(median_filter(sway, 5), 11)

    # ---- 4) Mia의 다리로 골반 높이와 무릎 ----
    q = B["Hips"][:, 3:7]
    qi = q * np.array([-1, -1, -1, 1])
    joints = []
    for n in ("LeftUpperLeg", "RightUpperLeg"):
        loc = np.median(rotate_q(qi, B[n][:, :3] - B["Hips"][:, :3]), axis=0) / UNITY_SCALE
        joints.append(rotate_q(q, loc) * FLIP)
    reach = np.sqrt(la ** 2 + lb ** 2 - 2 * la * lb * np.cos(np.radians(KNEE)))
    limit = np.full((T, 2), np.inf)
    for k in (0, 1):
        hor2 = np.sum((hip + joints[k] - ankle[k])[:, [0, 2]] ** 2, axis=1)
        h = ankle[k][:, 1] + np.sqrt(np.maximum(reach ** 2 - hor2, 0.01)) - joints[k][:, 1]
        limit[on[:, k], k] = h[on[:, k]]
    top = limit.min(axis=1)
    ok = np.isfinite(top)
    top = np.interp(np.arange(T), np.where(ok)[0], top[ok])
    top = np.pad(top, 4, mode="edge")
    hip[:, 1] = moving_avg(np.array([top[t:t + 9].min() for t in range(T)]), 9)

    want = v3 - mid(v3, 23, 24)[:, None] + hip[:, None]
    short = np.zeros(2)
    for k, (h, kn, an, heel, toe) in enumerate([(23, 25, 27, 29, 31), (24, 26, 28, 30, 32)]):
        H = hip + joints[k]
        d = ankle[k] - H
        dist = np.linalg.norm(d, axis=1)
        short[k] = np.maximum(dist - reach, 0)[on[:, k]].max()
        D = np.clip(dist, abs(la - lb) + 1e-3, la + lb - 1e-4)
        u = unit(d)
        front = fwd + unit(foot_dir[k] * np.array([1.0, 0, 1.0]))
        bend = unit(front - np.sum(front * u, axis=1, keepdims=True) * u)
        c = (la ** 2 + D ** 2 - lb ** 2) / (2 * la * D)
        K = H + la * (u * c[:, None] + bend * np.sqrt(1 - c ** 2)[:, None])
        A = H + u * D[:, None]
        # Unity는 관절 방향만 쓰므로 데이터의 뼈 길이로 같은 방향을 저장
        L1 = np.median(np.linalg.norm(v3[:, kn] - v3[:, h], axis=1))
        L2 = np.median(np.linalg.norm(v3[:, an] - v3[:, kn], axis=1))
        L3 = np.median(np.linalg.norm(v3[:, toe] - v3[:, an], axis=1))
        want[:, kn] = want[:, h] + L1 * unit(K - H)
        want[:, an] = want[:, kn] + L2 * unit(A - K)
        want[:, toe] = want[:, an] + L3 * foot_dir[k]
        want[:, heel] = want[:, an] - L3 * (0.35 * unit(foot_dir[k] * np.array([1.0, 0, 1.0])) + np.array([0, 0.3, 0]))

    want[:, :, 0] -= (hip[:, 0].min() + hip[:, 0].max()) / 2
    want[:, :, 2] -= hip[0, 2]
    out = v3 - mid(v3, 23, 24)[:, None] + unblur((want - v3 + mid(v3, 23, 24)[:, None])[:, 0])[0][:, None]   # 상체 = v3 + 이동
    out[:, 25:33], err = unblur(want[:, 25:33])
    out[:, :, 1] -= out[:, 27:33, 1].min()

    print(f"화각 {FOV_DEG}도 가정, 카메라 높이 추정 {fh / f:.2f} m, 사람→Mia 비율 {ratio:.3f}")
    for k in (0, 1):
        print("디딘 발", "LR"[k], " ".join(f"{a}-{b}:{z:.2f}m" for (a, b), (_, z) in zip(holds[k], real[k])))
    print(f"디딘 다리가 닿지 않는 거리 최대 {short.max() * 100:.1f} cm, 로더 평활 되돌리기 오차 최대 {err * 100:.1f} cm")
    with open(dst, "w", newline="") as fo:
        fo.write("frame,landmark,x,y,z,visibility\n")
        for t in range(T):
            for j in range(33):
                fo.write("%d,%d,%.6f,%.6f,%.6f,%.6f\n" % (t, j, *out[t, j], vis[t, j]))


if __name__ == "__main__":
    main(*sys.argv[1:5])
