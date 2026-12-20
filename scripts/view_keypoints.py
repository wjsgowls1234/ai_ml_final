# view_keypoints.py
# 추출한 키포인트(data/raw_keypoints/<class>/*.npz)를 브라우저에서 3D 스켈레톤으로 재생하는 뷰어.
# 파일을 읽기만 하고 아무것도 저장하지 않음.
#
# 실행 (final_project 폴더에서, runway 환경):
#   python scripts/view_keypoints.py
#   → 브라우저에서 http://localhost:8080 열기 (주소는 터미널에 출력됨)
#
# 화면 오른쪽 패널:
#   Clip        : 모든 클래스의 클립 목록 (예: walking/2025_walking_04)
#   Play        : 재생/정지
#   Frame       : 프레임 슬라이더 (드래그하면 정지 상태로 한 프레임씩 볼 수 있음)
#   Speed       : 재생 속도 (0.25 = 4배 느리게)
#   Flip Y      : 기본 꺼짐. p1_1이 저장할 때 이미 y를 뒤집어(y = -lm.y) 위쪽이 +y라서 그대로 보면 됨
#   영상        : data/raw_videos/<class>/<clip>.mp4 의 같은 프레임 위에 MediaPipe 2D 스켈레톤을 겹쳐 그림
#   Show video / Show MediaPipe : 영상과 겹친 스켈레톤을 각각 켜고 끄기
#   정보창      : 클래스(정답 라벨), 현재 시간, 이 프레임이 속한 30프레임 구간(win) 번호, val 클립이면 틀린 구간 표시
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import viser

ROOT = Path(__file__).resolve().parent.parent
KP_DIR = ROOT / "data" / "raw_keypoints"
VIDEO_DIR = ROOT / "data" / "raw_videos"
VIDEO_HEIGHT = 360  # 패널에 띄울 영상 높이(px)
FPS = 30
SEQ_LENGTH, STRIDE = 30, 15

# WCE 기준 val에서 틀린 구간 (clip: [(시작프레임, 끝프레임, "정답→예측"), ...])
WRONG = {
    "2025_pose_05": [(0, 29, "pose→walking (모든 모델)")],
    "2025_turn_02": [(0, 29, "turn→pose (모든 모델)")],
    "2025_walking_04": [(0, 29, "walking→turn (모든 모델)"), (30, 59, "walking→pose (CE 제외)")],
}

CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
    (0, 11), (0, 12),  # 머리-어깨 (방향 확인용)
]
LEFT = {11, 13, 15, 23, 25, 27, 29, 31}


def load(path):
    data = np.load(path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    frames, seq = [], []
    for f, g in df.groupby("frame"):
        frames.append(int(f))
        seq.append(g.sort_values("landmark")[["x", "y", "z"]].values.astype(np.float32))
    # 2D 이미지 좌표 (p1_1이 "image"로 저장: frame, landmark, x, y, visibility, 0~1 정규화)
    img2d = {}
    z = np.load(path, allow_pickle=True)
    if "image" in z.files and len(z["image"]):
        im = np.asarray(z["image"], dtype=np.float64)
        for f in np.unique(im[:, 0]).astype(int):
            r = im[im[:, 0] == f]
            r = r[np.argsort(r[:, 1])]
            img2d[f] = r[:, 2:5]  # (33, 3): x, y, visibility
    return np.stack(seq), frames, img2d


def load_video(path):
    """mp4 전체 프레임을 RGB로 읽어 리스트로 반환 (클립이 짧아서 메모리에 올려도 됨)"""
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        fr = cv2.resize(fr, (int(w * VIDEO_HEIGHT / h), VIDEO_HEIGHT))
        out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def main():
    clips = {f"{p.parent.name}/{p.stem}": p for p in sorted(KP_DIR.glob("*/*.npz"))}
    if not clips:
        raise SystemExit(f"키포인트 파일이 없어요: {KP_DIR}")
    cache = {}

    server = viser.ViserServer()
    server.scene.set_up_direction("+y")

    @server.on_client_connect
    def _(client):
        # 처음 열 때 정면(영상 카메라와 같은 쪽)에서 보도록 카메라 배치
        client.camera.position = (0.0, 0.2, 3.0)
        client.camera.look_at = (0.0, 0.0, 0.0)
        client.camera.up_direction = (0.0, 1.0, 0.0)

    gui_clip = server.gui.add_dropdown("Clip", options=list(clips.keys()))
    gui_play = server.gui.add_checkbox("Play", initial_value=True)
    gui_frame = server.gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0)
    gui_speed = server.gui.add_slider("Speed", min=0.1, max=2.0, step=0.05, initial_value=1.0)
    gui_flip = server.gui.add_checkbox("Flip Y", initial_value=False)
    gui_show_video = server.gui.add_checkbox("Show video", initial_value=True)
    gui_show_mp = server.gui.add_checkbox("Show MediaPipe", initial_value=True)
    gui_info = server.gui.add_markdown("")
    gui_video = server.gui.add_image(np.zeros((VIDEO_HEIGHT, 640, 3), np.uint8), label="원본 영상", format="jpeg")

    pts_handle = server.scene.add_point_cloud(
        "/joints", points=np.zeros((33, 3)), colors=np.full((33, 3), 0.6), point_size=0.03)
    seg_colors = np.array([[[0.2, 0.6, 1.0]] * 2 if (a in LEFT and b in LEFT) else
                           [[1.0, 0.5, 0.2]] * 2 if (a not in LEFT and b not in LEFT and a >= 11) else
                           [[0.8, 0.8, 0.8]] * 2 for a, b in CONNECTIONS])
    line_handle = server.scene.add_line_segments(
        "/bones", points=np.zeros((len(CONNECTIONS), 2, 3)), colors=seg_colors, line_width=4.0)

    state = {"motion": None, "name": None, "frames": None, "video": [], "img2d": {}}

    def compose(vf):
        """원본 프레임 + MediaPipe 2D 스켈레톤 합성"""
        vid = state["video"]
        if vid and vf < len(vid):
            base = vid[vf]
        else:
            base = np.zeros((VIDEO_HEIGHT, 640, 3), np.uint8)
        img = base.copy() if gui_show_video.value else np.zeros_like(base)
        lm = state["img2d"].get(vf)
        if gui_show_mp.value and lm is not None:
            h, w = img.shape[:2]
            px = [(int(x * w), int(y * h)) for x, y, _ in lm]
            for a, b in CONNECTIONS:
                col = (60, 150, 255) if (a in LEFT and b in LEFT) else \
                      (255, 130, 50) if (a not in LEFT and b not in LEFT and a >= 11) else (220, 220, 220)
                cv2.line(img, px[a], px[b], col, 2, cv2.LINE_AA)
            for i, (x, y) in enumerate(px):
                cv2.circle(img, (x, y), 3, (255, 255, 0) if lm[i, 2] >= 0.5 else (255, 0, 0), -1, cv2.LINE_AA)
        elif gui_show_mp.value:
            cv2.putText(img, "no detection", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        return img
    vcache = {}

    def get_motion():
        name = gui_clip.value
        if name not in cache:
            cache[name] = load(clips[name])
        m, frames, img2d = cache[name]
        state["img2d"] = img2d
        m = m.copy()
        # 화면 표시용: z도 뒤집음. p1_1은 y만 뒤집어서(-lm.y) 좌표가 거울상이 되고,
        # 사람이 카메라 반대쪽(-z)을 보게 됨. y와 z를 함께 뒤집으면 x축 180도 회전과 같아서
        # 거울상이 아닌 원래 몸이 되고, 카메라 쪽(+z)을 바라봄. (학습 데이터는 그대로)
        m[..., 2] *= -1
        if gui_flip.value:
            m[..., 1] *= -1
        return name, m, frames

    def draw_ground(m):
        g = float(m[:, :, 1].min())
        xs = np.arange(-2, 2.01, 0.25)
        lines = [[[x, g, -2], [x, g, 2]] for x in xs] + [[[-2, g, z], [2, g, z]] for z in xs]
        server.scene.add_line_segments(
            "/ground", points=np.array(lines), colors=np.full((len(lines), 2, 3), 0.85), line_width=1.0)

    def reload(_=None):
        name, m, frames = get_motion()
        state["motion"], state["name"], state["frames"] = m, name, frames
        if name not in vcache:
            vpath = VIDEO_DIR / f"{name}.mp4"
            vcache[name] = load_video(vpath) if vpath.exists() else []
            if not vcache[name]:
                print(f"[영상 없음] {vpath}")
        state["video"] = vcache[name]
        state["shown"] = None
        gui_frame.max = len(m) - 1
        gui_frame.value = 0
        draw_ground(m)

    gui_clip.on_update(reload)
    gui_flip.on_update(reload)
    reload()

    def update_info(t):
        name = state["name"]
        stem = name.split("/")[1]
        T = len(state["motion"])
        wins = [i for i, s in enumerate(range(0, T - SEQ_LENGTH + 1, STRIDE)) if s <= t < s + SEQ_LENGTH]
        cls = name.split("/")[0]
        lines = [f"## 정답 라벨: {cls.upper()}", f"**{name}**", f"frame {t} / {T - 1}  ({t / FPS:.2f}s / {(T - 1) / FPS:.2f}s)",
                 f"이 클립 안 구간 번호: {wins if wins else '없음 (끝 자투리)'}"]
        for a, b, why in WRONG.get(stem, []):
            mark = "🔴" if a <= t <= b else "⚪"
            lines.append(f"{mark} 틀린 구간 {a}-{b} ({a / FPS:.1f}s–{(b + 1) / FPS:.1f}s): {why}")
        gui_info.content = "  \n".join(lines)

    print("브라우저에서 열기 → http://localhost:8080  (Ctrl+C로 종료)")
    last = time.time()
    acc = 0.0
    while True:
        m = state["motion"]
        now = time.time()
        if gui_play.value:
            acc += (now - last) * FPS * gui_speed.value
            step = int(acc)
            if step:
                acc -= step
                gui_frame.value = (int(gui_frame.value) + step) % len(m)
        last = now
        t = min(int(gui_frame.value), len(m) - 1)
        p = m[t]
        pts_handle.points = p
        line_handle.points = np.array([[p[a], p[b]] for a, b in CONNECTIONS])
        update_info(t)
        vf = state["frames"][t]
        key = (vf, gui_show_video.value, gui_show_mp.value)
        if key != state.get("shown"):
            gui_video.image = compose(vf)
            state["shown"] = key
        time.sleep(1 / 60)


if __name__ == "__main__":
    main()
