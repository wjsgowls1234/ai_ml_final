"""
p1_1_create_raw_keypoints.py  (1단계: 클래스별 클립 폴더 → MediaPipe 3D 좌표)

data/raw_videos/<class>/*.mp4 클립을 모두 돌면서
템플릿 p1_1과 똑같은 형식의 .npz를
data/raw_keypoints/<class>/<같은 이름>.npz 로 저장합니다.
p2가 폴더 이름(walking/pose/turn)을 라벨로 쓰기 때문에 클래스 폴더 구조를 그대로 유지해요.

사용 (scripts 폴더에서):
  python p1_1_create_raw_keypoints.py
"""
import os

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
CLASSES = ["walking", "pose", "turn"]


def extract_3d_keypoints(video_path, out_path):
    # p1_1과 같은 설정. 클립마다 새로 만들어서 이전 클립의 추적이 이어지지 않게 함
    pose_model = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                        enable_segmentation=False, min_detection_confidence=0.5,
                                        min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(video_path)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    pose_rows, img_rows = [], []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        res = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({"frame": frame_idx, "landmark": i, "x": lm.x, "y": -lm.y,
                                  "z": lm.z, "visibility": lm.visibility})
            for i, lm in enumerate(res.pose_landmarks.landmark):
                img_rows.append([frame_idx, i, lm.x, lm.y, lm.visibility])
        frame_idx += 1
    cap.release()
    pose_model.close()
    df = pd.DataFrame(pose_rows)
    np.savez(out_path, data=df.to_numpy(), image=np.array(img_rows), size=np.array([W, H]))


def main():
    for cls in CLASSES:
        src = os.path.join(RAW_VIDEO_DIR, cls)
        if not os.path.isdir(src):
            print(f"[건너뜀] 폴더 없음: {src}")
            continue
        dst = os.path.join(RAW_KEYPOINT_DIR, cls)
        os.makedirs(dst, exist_ok=True)
        for f in sorted(os.listdir(src)):
            if not f.lower().endswith(".mp4"):
                continue
            out = os.path.join(dst, f[:-4] + ".npz")
            extract_3d_keypoints(os.path.join(src, f), out)
    print(f"\n완료 -> {RAW_KEYPOINT_DIR}")


if __name__ == "__main__":
    main()
