"""
cut_clips.py
find_segments.py가 만든 CSV를 직접 고친 뒤, 그 CSV대로 영상을 잘라 30fps 클립으로 저장합니다.

CSV에서 고칠 것
  class : walking / pose / turn 중 하나로 수정
  start, end : '분:초.소수' 형식 (예: 05:43.2, 1:02:03.5). 초 숫자만 써도 됨 (예: 343.2)
  keep  : 쓰지 않을 행은 x (또는 n) 를 적거나 행을 지우면 됨
  행을 새로 추가해도 돼요. video, year, class, start, end만 채우면 됩니다.
  ※ 엑셀로 열면 05:43.2 같은 값이 시간 형식으로 바뀌어 저장될 수 있어요.
     메모장, VS Code, 구글 시트로 고치는 걸 추천해요.

사용 예
  python cut_clips.py --csv segments_out/vs2024_show_segments.csv --out_dir clips
  python cut_clips.py --csv a.csv b.csv c.csv --out_dir clips      # 여러 개 한 번에
  python cut_clips.py --csv a.csv --out_dir clips --dry_run        # 자르지 않고 목록만 확인

결과
  clips/walking/2024_walking_01.mp4, clips/turn/2025_turn_03.mp4 ...
  (연도_클래스_번호. 이미 있는 번호 다음부터 이어서 매김)
  클래스별 폴더로 나눠 두었으니 p1_1로 키포인트를 뽑을 때 같은 폴더 구조로 저장하면
  p2_create_dataset.py가 폴더 이름을 라벨로 바로 씁니다.
"""
import argparse
import csv
import os
import re
import shutil
import subprocess

CLASSES = ["walking", "pose", "turn"]
FPS = 30
MIN_CLIP_S = 1.0          # 이보다 짧으면 p2에서 시퀀스(30프레임)가 안 만들어지므로 건너뜀


def parse_time(s):
    parts = [float(p) for p in str(s).strip().split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg를 찾을 수 없어요. conda install ffmpeg 또는 pip install imageio-ffmpeg")


def next_number(folder, prefix):
    nums = [int(m.group(1)) for f in os.listdir(folder)
            if (m := re.fullmatch(re.escape(prefix) + r"_(\d+)\.mp4", f))]
    return max(nums, default=0) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--out_dir", default="clips")
    ap.add_argument("--video_dir", help="CSV의 video 경로 대신 이 폴더에서 같은 파일 이름을 찾음")
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()

    ffmpeg = find_ffmpeg()
    rows = []
    for path in a.csv:
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)

    done, skipped = 0, 0
    counters = {}
    for r in rows:
        keep = (r.get("keep") or "").strip().lower()
        if keep in ("x", "n", "no"):
            continue
        cls = (r.get("class") or "").strip().lower()
        if cls not in CLASSES:
            print(f"  건너뜀 (class 오류 '{cls}'): {r}")
            skipped += 1
            continue
        try:
            s, e = parse_time(r["start"]), parse_time(r["end"])
        except (ValueError, KeyError):
            print(f"  건너뜀 (시간 형식 오류): {r.get('start')} ~ {r.get('end')}")
            skipped += 1
            continue
        if e - s < MIN_CLIP_S:
            print(f"  건너뜀 ({e - s:.1f}초, {MIN_CLIP_S}초 미만): {cls} {r['start']}")
            skipped += 1
            continue

        video = r["video"].strip()
        if a.video_dir:
            video = os.path.join(a.video_dir, os.path.basename(video.replace("\\", "/")))
        if not os.path.exists(video):
            print(f"  건너뜀 (영상 없음): {video}")
            skipped += 1
            continue
        year = (r.get("year") or "").strip()
        if not year:
            m = re.search(r"20\d\d", os.path.basename(video))
            year = m.group(0) if m else "unknown"

        folder = os.path.join(a.out_dir, cls)
        os.makedirs(folder, exist_ok=True)
        prefix = f"{year}_{cls}"
        if prefix not in counters:
            counters[prefix] = next_number(folder, prefix)
        out = os.path.join(folder, f"{prefix}_{counters[prefix]:02d}.mp4")
        counters[prefix] += 1
        print(f"  {os.path.basename(out)}  <- {os.path.basename(video)} {r['start']} ~ {r['end']} ({e - s:.1f}초)")
        if a.dry_run:
            continue
        cmd = [ffmpeg, "-v", "error", "-y", "-ss", f"{s:.3f}", "-i", video, "-t", f"{e - s:.3f}",
               "-an", "-vf", f"fps={a.fps}", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", out]
        subprocess.run(cmd, check=True)
        done += 1

    print(f"\n완료: {done}개 저장, {skipped}개 건너뜀 -> {a.out_dir}")


if __name__ == "__main__":
    main()
