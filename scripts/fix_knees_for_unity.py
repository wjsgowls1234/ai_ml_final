"""
fix_knees_for_unity.py  (Unity 영상 표시용: 오다리 보정)

분류에는 쓰지 않는다. fix_feet_for_unity.py 결과(v2)를 받아 화면용 관절 CSV(v3)를 새로 만든다 (프레임 수·번호는 그대로).
문제: 무릎(25/26)이 골반-발목 직선에서 옆으로 나가 있어, 뼈 방향만 따라가는 Unity 캐릭터가 오다리로 걸음.
해결: 무릎이 굽은 정도는 (3프레임 평균으로만 다듬고) 두고 굽는 방향만 몸 정면으로 돌림. 골반·발목·발은 변하지 않음
실행: python scripts/fix_knees_for_unity.py <입력 csv> <출력 csv>
"""
import sys
import numpy as np
from p1_4_body_fix import moving_avg, unit

LEGS = [(23, 25, 27), (24, 26, 28)]   # 골반, 무릎, 발목
FLAT = np.array([1.0, 0.0, 1.0])
UP = np.array([0.0, 1.0, 0.0])


def load(path):
    d = np.genfromtxt(path, delimiter=",", skip_header=1)
    T = len(d) // 33
    return d[:, 2:5].reshape(T, 33, 3), d[:, 5].reshape(T, 33)


def body_axes(seq):
    """몸의 왼쪽, 정면 방향 (Unity 골반 회전과 같이 어깨선 기준)"""
    left = unit(moving_avg((seq[:, 11] - seq[:, 12]) * FLAT, 5))
    fwd = np.cross(left, UP)
    if np.median(np.sum((seq[:, 0] - (seq[:, 7] + seq[:, 8]) / 2) * fwd, axis=1)) < 0:
        fwd = -fwd
    return left, fwd


def main(src, dst):
    seq, vis = load(src)
    _, fwd = body_axes(seq)
    out = seq.copy()
    for h, k, a in LEGS:
        axis = unit(seq[:, a] - seq[:, h])
        thigh = seq[:, k] - seq[:, h]
        along = np.sum(thigh * axis, axis=1, keepdims=True)
        bend = moving_avg(np.linalg.norm(thigh - along * axis, axis=1, keepdims=True), 3)
        front = unit(fwd - np.sum(fwd * axis, axis=1, keepdims=True) * axis)   # 다리 직선에 수직인 정면
        out[:, k] = seq[:, h] + along * axis + bend * front
    with open(dst, "w", newline="") as f:
        f.write("frame,landmark,x,y,z,visibility\n")
        for t in range(len(out)):
            for j in range(33):
                f.write("%d,%d,%.6f,%.6f,%.6f,%.6f\n" % (t, j, *out[t, j], vis[t, j]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
