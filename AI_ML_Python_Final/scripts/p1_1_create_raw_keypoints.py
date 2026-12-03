# scripts/p1_1_create_raw_keypoints.py  (1단계: 영상 → MediaPipe 3D 좌표 + 화면 좌표)

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def download_youtube(url):
    yt = YouTube(url, 'MWEB')
    name = "".join(c if (c.isascii() and (c.isalnum() or c in "-_")) else "_" for c in yt.title)
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []
    img_rows = []
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

            for i, lm in enumerate(res.pose_landmarks.landmark):
                img_rows.append([frame_idx, i, lm.x, lm.y, lm.visibility])

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy(), image=np.array(img_rows), size=np.array([W, H]))
    print(f"📌 Saved 3D keypoints → {out_path}")

def main():
    # url_list=["https://youtube.com/shorts/fNvA0dU5fZM?si=FFBbj_IprAQ4S_fs",
    # "https://youtube.com/shorts/rCECyHdKGnA?si=CQ_qbTmh2p0k3oJ3",
    # "https://youtube.com/shorts/GX6Tl9KtQgE?si=hNApdx7ZNOY_U0su",
    # 'https://youtube.com/shorts/Xuzazm0VAik?si=2ugZmNk6XtKHCkxe',
    # "https://youtube.com/shorts/Z5IKezdRTKU?si=n7hRZHvkP2Z809hy",
    # "https://youtube.com/shorts/-XgnHvuScP8?si=yxnOz7JfpsjHnv7q"]
    # url_list = ["https://youtube.com/shorts/vl8sBA0oIYU?si=4qZn3gt-5u2hs2YY",
    #             "https://youtube.com/shorts/xXNFSn_GU7Y?si=xh9T-XFXJxbsSA5I",
    #             "https://youtube.com/shorts/cakv_6_PTBA?si=gqxtP8QKsfpJGsoY",
    #             "https://youtube.com/shorts/N62KmR7zN0A?si=vstkCnOmTsC60D1x",
    #             "https://youtube.com/shorts/3tvVRaFbKKE?si=afZR4ymGQJWGhvRQ"
    #             ]
    #url_list=["https://youtube.com/shorts/ogufY7Ak7dU?si=QnjmZOwAR0nAhRn-"]
    # url_list=["https://youtube.com/shorts/-5LhNSMBrEs?si=2QPPzJ2rRr5jDduz",
    #           "https://youtube.com/shorts/bT2iY8IjEU0?si=oeAC9nITvjEihN4N",
    #           "https://youtube.com/shorts/pILmKQe5V94?si=NxizuiMq1_wAk0oW"]
    # url_list=["https://youtube.com/shorts/636IhyuvN-4?si=mbA9cwv1UcDXlG-_",
    #           "https://youtube.com/shorts/4Ntle88WdKU?si=CaS2ZVKJzPsHAEHr",
    #           "https://youtube.com/shorts/p8eMhRdeX4g?si=Rn84gSdaR0aLualY",]
    #url_list=["https://youtube.com/shorts/ATYX9LAbpdY?si=ZYhnxaaltSJROsCA"]
    #url_list=["https://youtube.com/shorts/ogufY7Ak7dU"]
    
    import subprocess, imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    # (URL, 시작, 끝, 저장 이름)
    clips = [
        ("https://www.youtube.com/watch?v=bSCY9E4ezmE", "00:00:25", "00:01:13", "t1_pants_walk_turn"),
        # ("https://www.youtube.com/watch?v=TItszbHodDI", "00:01:40", "00:02:04", "t4_gown_turn"),  # 이번 과제에서는 t4 사용 안 함
    ]

    # for url, start, end, name in clips:
    #     video_path, _ = download_youtube(url)
    #     cut_path = os.path.join(RAW_VIDEO_DIR, f"{name}.mp4")
    #     subprocess.run([ffmpeg, "-y", "-ss", start, "-to", end,
    #                     "-i", video_path, "-an", cut_path], check=True)
    #     print("✂️ Cut →", cut_path)
    #     extract_3d_keypoints(cut_path, RAW_KEYPOINT_DIR, name)

    # for url in url_list:
    #     video_path, name = download_youtube(url)
    #     extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
    #     # Optional : Diverse Types of Data

    for url, start, end, name in clips:
        cut_path = os.path.join(RAW_VIDEO_DIR, f"{name}.mp4")
        extract_3d_keypoints(cut_path, RAW_KEYPOINT_DIR, name)

if __name__ == "__main__":
    main()
