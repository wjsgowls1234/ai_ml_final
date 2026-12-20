"""
p1_3_root_motion.py  (추가 후처리: 제자리걸음 해결)
MediaPipe 3D 좌표는 골반이 항상 원점이라 캐릭터가 앞으로 걸어가지 않는다.
화면 속 몸통 길이(가까울수록 커짐)와 골반의 화면 x 위치로 카메라와의 거리와 좌우 위치를 추정해
몸 전체를 이동시킨다 (핀홀 카메라: 거리 = 초점거리 x 실제 몸통 길이 / 화면 속 몸통 길이).

- 입력: data/processed/{name}_target.npy (p1_2 결과)
        data/raw_keypoints/{name}.npz  ("image" 키 필요: p1에서 화면 좌표도 저장하도록 수정한 뒤 다시 추출)
- 출력: data/processed/{name}_root.npy, {name}_root.png (비교 그래프). Unity용 CSV는 p1_4이 {name}_1_root.csv로 저장
실행: final_project 폴더에서  python scripts/p1_3_root_motion.py [name ...]
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KP_DIR = os.path.join(ROOT, "data", "raw_keypoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "data", "processed")   # p1_2 결과와 같은 폴더 (Unity는 이 폴더 하나만 열면 됨)
os.makedirs(OUT_DIR, exist_ok=True)

FOV_DEG = 50     # 카메라 세로 화각 가정 (모르면 40~60 사이. 클수록 이동 거리가 짧아짐)
SMOOTH = 9       # 거리 추정값 이동평균 창 (프레임)
FPS = 23.98
ROOT_SCALE = 1.0  # Unity에서 캐릭터가 화면 밖으로 나가면 0.5 등으로 줄이기
MEDIAN = 15       # 몸통 길이가 순간적으로 튀는 값을 없애는 중앙값 필터 창 (프레임)
MAX_SPEED = 2.5   # 이동 속도 상한 (m/s). 사람이 걷는 속도는 보통 1~2 m/s


def moving_avg(v, k):
    pad = k // 2
    return np.convolve(np.pad(v, (pad, pad), mode="edge"), np.ones(k) / k, mode="valid")


def median_filter(v, k):
    pad = k // 2
    p = np.pad(v, (pad, pad), mode="edge")
    return np.array([np.median(p[i:i + k]) for i in range(len(v))])


def clamp_speed(off):
    """프레임 간 이동량이 MAX_SPEED를 넘으면 잘라서 순간이동을 막는다"""
    out = off.copy()
    lim = MAX_SPEED / FPS
    for t in range(1, len(out)):
        d = out[t] - out[t - 1]
        n = np.linalg.norm(d[[0, 2]])
        if n > lim:
            d *= lim / n
        out[t] = out[t - 1] + d
    return out


def foot_lock_offset(seq):
    """(비교용) 발 고정 방식: 디딘 발이 미끄러지지 않는다고 보고 몸을 옮김"""
    L = (seq[:, 29] + seq[:, 31]) / 2
    R = (seq[:, 30] + seq[:, 32]) / 2
    off = np.zeros((len(seq), 3))
    for t in range(1, len(seq)):
        st = L if L[t, 1] <= R[t, 1] else R
        d = st[t - 1] - st[t]
        off[t] = off[t - 1] + [d[0], 0, d[2]]
    return off


def image_scale_offset(seq, img, size):
    """화면 속 몸통 크기로 거리(z), 골반 화면 위치로 좌우(x)를 추정"""
    W, H = size
    aspect = W / H
    frames = np.unique(img[:, 0].astype(int))
    pts = np.zeros((len(frames), 33, 2))
    for k, f in enumerate(frames):
        rows = img[img[:, 0].astype(int) == f]
        rows = rows[np.argsort(rows[:, 1])]
        pts[k] = rows[:, 2:4]                      # 화면 x, y (0~1)
    sh = (pts[:, 11] + pts[:, 12]) / 2
    hp = (pts[:, 23] + pts[:, 24]) / 2
    torso_img = np.abs(sh[:, 1] - hp[:, 1])        # 화면 높이 대비 몸통 길이
    torso_3d = np.median(np.linalg.norm((seq[:, 11] + seq[:, 12]) / 2 - (seq[:, 23] + seq[:, 24]) / 2, axis=1))
    f = 0.5 / np.tan(np.radians(FOV_DEG / 2))      # 초점거리 (화면 높이 단위)
    torso_f = moving_avg(median_filter(torso_img, MEDIAN), SMOOTH)   # 튀는 값 제거 후 평균
    dist = f * torso_3d / np.maximum(torso_f, 1e-3)
    lateral = (moving_avg(hp[:, 0], SMOOTH) - 0.5) * aspect * dist / f
    off = np.zeros((len(seq), 3))
    off[:, 0] = lateral * ROOT_SCALE               # MediaPipe x = 화면 오른쪽
    off[:, 2] = (dist - dist[0]) * ROOT_SCALE      # MediaPipe z = 카메라에서 멀어지는 쪽
    off = clamp_speed(off)
    return off, torso_img, dist


def save_unity_csv(seq, path):
    T = seq.shape[0]
    arr = np.column_stack([np.repeat(np.arange(T), 33), np.tile(np.arange(33), T),
                           seq.reshape(-1, 3), np.ones(T * 33)])
    np.savetxt(path, arr, delimiter=",", header="frame,landmark,x,y,z,visibility", comments="",
               fmt=["%d", "%d", "%.6f", "%.6f", "%.6f", "%.1f"])


def run(name):
    seq = np.load(os.path.join(PROC_DIR, f"{name}_target.npy")).astype(float)
    npz = np.load(os.path.join(KP_DIR, f"{name}.npz"), allow_pickle=True)
    if "image" not in npz.files:
        print(f"[{name}] 화면 좌표('image')가 없어요. p1을 수정한 뒤 다시 추출하세요.")
        return
    off, torso_img, dist = image_scale_offset(seq, npz["image"].astype(float), npz["size"])
    fl = foot_lock_offset(seq)

    moved = seq.copy()
    moved[:, :, 0] += off[:, None, 0]
    moved[:, :, 2] += off[:, None, 2]
    np.save(os.path.join(OUT_DIR, f"{name}_root.npy"), moved)
    # Unity용 CSV는 p1_4이 번호를 붙여 {name}_1_root.csv로 저장 (Unity 번호 순서를 맞추기 위해 여기서는 저장 안 함)

    t = np.arange(len(seq)) / FPS
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(t, torso_img, color="gray")
    ax[0].set_ylabel("torso size in image")
    ax[0].set_title(f"{name}: larger = closer to camera")
    ax[1].plot(t, dist, color="tab:blue")
    ax[1].set_ylabel("estimated distance (m)")
    ax[1].set_title(f"image-scale method (FOV {FOV_DEG} deg assumed)")
    ax[2].plot(t, off[:, 2], label="image-scale z", color="tab:blue")
    ax[2].plot(t, fl[:, 2], label="foot-lock z", color="tab:red")
    ax[2].set_ylabel("forward/back offset (m)")
    ax[2].set_xlabel("time (s)")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{name}_root.png"), dpi=150)
    plt.close(fig)
    print(f"[{name}] distance {dist.min():.1f}~{dist.max():.1f} m, lateral {off[:,0].min():.2f}~{off[:,0].max():.2f} m"
          f" | foot-lock z range {fl[:,2].min():.2f}~{fl[:,2].max():.2f} m")


TARGETS = ["t1_pants_walk_turn"]   # 처리할 데이터 (이번 과제는 t1만). 실행할 때 이름을 주면 그것만 처리


def main():
    names = [os.path.basename(p)[:-len("_target.npy")] for p in glob(os.path.join(PROC_DIR, "*_target.npy"))]
    want = sys.argv[1:] if len(sys.argv) > 1 else TARGETS
    names = [n for n in names if n in want]
    for n in sorted(names):
        run(n)


if __name__ == "__main__":
    main()
