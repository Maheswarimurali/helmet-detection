import sys
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
from ultralytics import YOLO

MODEL_PATH = "models/best.pt"
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

model = YOLO(MODEL_PATH)


def detect_image(path):
    img = cv2.imread(str(path))
    result = model.predict(img, conf=0.25, verbose=False)[0]
    annotated = result.plot()          # draws boxes + labels
    out_path = OUT_DIR / f"det_{Path(path).name}"
    cv2.imwrite(str(out_path), annotated)
    names = [model.names[int(c)] for c in result.boxes.cls]
    print(f"{path}: helmet={names.count('helmet')}, "
          f"no_helmet={names.count('no_helmet')} -> {out_path}")


def detect_video(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # shrink large videos to max width 960 so CPU processing stays fast
    scale = min(1.0, 960 / w)
    out_w, out_h = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2

    raw_path = OUT_DIR / "_raw.mp4"
    out_path = OUT_DIR / f"det_{Path(path).stem}.mp4"
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (out_w, out_h))

    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (out_w, out_h))
        result = model.predict(frame, conf=0.25, verbose=False)[0]
        writer.write(result.plot())
        count += 1
        if count % 30 == 0:
            print(f"Processed {count} frames...")
    cap.release()
    writer.release()

    # re-encode to H.264 so Windows players and browsers can play it
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ffmpeg, "-y", "-i", str(raw_path), "-vcodec", "libx264",
         "-pix_fmt", "yuv420p", str(out_path)],
        check=True, capture_output=True,
    )
    raw_path.unlink()
    print(f"Saved video -> {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detect.py <image | video | folder>")
        sys.exit(1)

    target = Path(sys.argv[1])
    if not target.exists():
        print(f"Path not found: {target}")
        sys.exit(1)

    if target.is_dir():
        for p in sorted(target.glob("*.png"))[:10]:
            detect_image(p)
    elif target.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        detect_image(target)
    else:
        detect_video(target)