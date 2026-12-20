"""
fix_feet_for_unity.py  (Unity 영상 표시용: 테스트 영상 발목 꺾임 보정)

분류에는 쓰지 않는다. 화면용 관절 CSV만 새로 만든다 (프레임 수·번호는 그대로).
문제: 뒤돌아 걸을 때 발목(27/28)과 발끝(31/32)이 거의 겹쳐 잡혀서, 그 방향으로 정하는 Unity 발 회전이 프레임마다 뒤집힘.
  1) 좌우 다리 뒤바뀜, 뒤를 향한 발끝 바로잡기 (p1_4_body_fix 함수 재사용)
  2) 발 방향을 '몸 정면 기준 좌우 각도 + 위아래 각도'로 바꾸고, 발이 짧게 잡혔거나 visibility가 낮은 프레임은 덜 믿고 앞뒤 프레임으로 메움
  3) 각도를 사람 발목 범위로 제한하고, 발 길이는 중앙값으로 고정
실행: python scripts/fix_feet_for_unity.py <입력 csv> <출력 csv>
"""
import sys
import numpy as np
from p1_4_body_fix import fix_leg_swap, fix_feet, moving_avg, median_filter, unit, TOE_OUT

SIGMA = 4.0            # 발 방향을 부드럽게 하는 가우시안 폭 (프레임)
YAW_RANGE = 6          # 발끝 좌우 방향: TOE_OUT 기준 ± 이 각도 (도)
ANKLE = (95, 135)      # 정강이와 발 사이 각도 범위 (도)
PRIOR = 0.05           # 믿을 프레임이 없을 때 기본 자세로 돌아가는 정도
LEGS = [(25, 27, 29, 31, 1.0), (26, 28, 30, 32, -1.0)]   # 무릎, 발목, 뒤꿈치, 발끝, 바깥쪽 부호
FLAT = np.array([1.0, 0.0, 1.0])
UP = np.array([0.0, 1.0, 0.0])


def weighted_smooth(v, w, prior):
    t = np.arange(len(v))
    k = np.exp(-0.5 * ((t[:, None] - t[None]) / SIGMA) ** 2)
    k /= k.sum(axis=1, keepdims=True)
    return (k @ (v * w) + PRIOR * prior) / (k @ w + PRIOR)


def main(src, dst):
    d = np.genfromtxt(src, delimiter=",", skip_header=1)
    T = len(d) // 33
    seq, vis = d[:, 2:5].reshape(T, 33, 3), d[:, 5].reshape(T, 33)
    hip = (seq[:, [23]] + seq[:, [24]]) / 2
    rel, swaps = fix_leg_swap(seq - hip)
    rel, flipped = fix_feet(rel)

    # 몸 정면 (Unity 골반 회전과 같이 어깨선 기준)
    left = unit(moving_avg((rel[:, 11] - rel[:, 12]) * FLAT, 5))
    fwd = np.cross(left, UP)
    if np.median(np.sum((rel[:, 0] - (rel[:, 7] + rel[:, 8]) / 2) * fwd, axis=1)) < 0:
        fwd = -fwd

    out = rel.copy()
    for knee, ank, heel, toe, side in LEGS:
        foot = rel[:, toe] - rel[:, ank]
        n = np.linalg.norm(foot, axis=1)
        size = np.median(n)
        w = np.clip(n / size - 0.4, 0, 0.6) / 0.6 * np.clip((np.minimum(vis[:, ank], vis[:, toe]) - 0.3) / 0.5, 0, 1)
        yaw = np.degrees(np.arctan2(side * np.sum(foot * left, axis=1), np.sum(foot * fwd, axis=1)))
        yaw = weighted_smooth(np.clip(yaw, TOE_OUT - YAW_RANGE, TOE_OUT + YAW_RANGE), w, TOE_OUT)
        pitch = np.degrees(np.arctan2(foot[:, 1], np.linalg.norm(foot * FLAT, axis=1)))
        good = np.median(pitch[w > 0.5])
        pitch = weighted_smooth(median_filter(pitch, 5), w, good)

        y, p = np.radians(yaw), np.radians(pitch)
        flat = fwd * np.cos(y)[:, None] + left * (side * np.sin(y))[:, None]
        # 정강이와 이루는 각도가 범위를 벗어나면 위아래 각도만 조절
        shin = unit(moving_avg(rel[:, knee] - rel[:, ank], 5))
        grid = np.radians(np.arange(-89, 60))
        dirs = flat[:, None] * np.cos(grid)[None, :, None] + UP * np.sin(grid)[None, :, None]
        ang = np.degrees(np.arccos(np.clip(np.einsum("tgi,ti->tg", dirs, shin), -1, 1)))
        over = np.maximum(ANKLE[0] - ang, 0) + np.maximum(ang - ANKLE[1], 0)
        cost = over * 1000 + np.abs(np.degrees(grid)[None] - pitch[:, None])
        p = moving_avg(grid[cost.argmin(axis=1)], 5)
        direction = unit(flat * np.cos(p)[:, None] + UP * np.sin(p)[:, None])
        out[:, toe] = out[:, ank] + direction * size
        out[:, heel] = out[:, ank] - flat * size * 0.35 - UP * size * 0.3
        print(f"발끝 {toe}: 발 길이 {n.min()*100:.1f}~{n.max()*100:.1f} cm -> {size*100:.1f} cm, 덜 믿은 프레임 {(w < 0.3).sum()}")
    print(f"프레임 {T}, 다리 뒤바뀜 {swaps}, 뒤를 향한 발끝·뒤꿈치 {flipped}")

    out += hip
    out[:, :, 1] -= out[:, :, 1].min(axis=1, keepdims=True)
    with open(dst, "w", newline="") as f:
        f.write("frame,landmark,x,y,z,visibility\n")
        for t in range(T):
            for j in range(33):
                f.write("%d,%d,%.6f,%.6f,%.6f,%.6f\n" % (t, j, *out[t, j], vis[t, j]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
