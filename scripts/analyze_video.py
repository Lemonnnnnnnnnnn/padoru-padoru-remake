import json
import subprocess
from pathlib import Path
import numpy as np

VIDEO = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru !原版.mp4")
WORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\video_work")
WORK.mkdir(parents=True, exist_ok=True)


def save_png(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    pix = "rgba" if c == 4 else "rgb24"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-i", "-",
            "-frames:v", "1", str(path),
        ],
        input=arr.tobytes(),
        check=True,
    )


def main() -> None:
    probe = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
            "-of", "json", str(VIDEO),
        ],
        text=True,
    )
    info = json.loads(probe)["streams"][0]
    w, h = info["width"], info["height"]
    print("Video info:", info)

    # Extract all frames to raw rgb24
    raw_path = WORK / "frames_rgb24.raw"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(VIDEO),
            "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw_path),
        ],
        check=True,
    )
    data = np.fromfile(raw_path, dtype=np.uint8)
    n = data.size // (h * w * 3)
    frames = data.reshape((n, h, w, 3))
    print(f"Loaded {n} frames ({w}x{h})")

    # Check hallway staticness: compare frames 160..280 in top window band (y=0..180)
    top_diffs = []
    ref_top = frames[200, :180, :, :].astype(np.float32)
    for i in range(100, n):
        d = np.abs(frames[i, :180, :, :].astype(np.float32) - ref_top).mean()
        top_diffs.append((i, round(float(d), 2)))
    stable_idx = [i for i, d in top_diffs if d < 2.0]
    print(f"Frames matching hallway top band (diff < 2.0): {stable_idx[0]}..{stable_idx[-1]} (count={len(stable_idx)})")
    print("Top diff around transition (100..165):")
    for i, d in top_diffs[:65:5]:
        print(f"  frame {i:3d} (t={i/30:.2f}s): diff={d}")
    print("Top diff around end (280..end):")
    for i, d in top_diffs[180::5]:
        print(f"  frame {i:3d} (t={i/30:.2f}s): diff={d}")

    # Median background from stable hallway frames (every 4th frame for speed & accuracy)
    sample_idx = stable_idx[::4]
    bg = np.median(frames[sample_idx], axis=0).astype(np.uint8)
    bg_path = WORK / "hallway_clean_bg.png"
    save_png(bg, bg_path)
    print(f"Saved clean background plate: {bg_path} (from {len(sample_idx)} frames)")

    # Check where Nero exists on every frame from 120..n (y=180..620)
    bg_f = bg.astype(np.float32)
    # Also check top band (y=0..200) for floating musical notes or fade
    active = []
    for i in range(100, n):
        f = frames[i].astype(np.float32)
        diff_all = np.abs(f - bg_f).max(axis=2)
        top_mean = np.abs(f[:180] - bg_f[:180]).mean()
        # Foreground where max channel diff > 40 in hallway region (y=180..620)
        # Note: during transition (top_mean > 5), ignore bg diff threshold
        fg = diff_all[180:620, :] > 45
        cnt = int(fg.sum())
        if cnt > 200 and top_mean < 10.0:
            ys, xs = np.where(fg)
            ys = ys + 180
            active.append((i, cnt, int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()), round(float(top_mean), 2)))
        elif top_mean >= 10.0 and i >= 120 and i <= 165:
            active.append((i, -1, -1, -1, -1, -1, round(float(top_mean), 2)))
        elif cnt > 50 and top_mean < 10.0:
            ys, xs = np.where(fg)
            ys = ys + 180
            active.append((i, cnt, int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()), round(float(top_mean), 2)))

    print(f"Active frames summary (first 25 & last 15 & transitions):")
    for row in active[:25]:
        print(" ", row)
    print("  ...")
    for row in active[-15:]:
        print(" ", row)

    # Save contact sheet of entry frames (125..155) and exit frames (270..305)
    for label, start, end in [("entry", 125, 160), ("exit", 270, 305)]:
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-i", str(VIDEO),
                "-vf", f"select='between(n,{start},{end})*not(mod(n-{start},3))',scale=320:180,tile=4x3",
                "-vsync", "vfr", "-frames:v", "1", str(WORK / f"{label}_check.png"),
            ],
            check=True,
        )

    # Also check for non-character objects (like floating red music notes) by looking at red/orange pixels above y=360 during stable frames
    note_frames = []
    for i in stable_idx:
        f = frames[i].astype(np.int16)
        # Check above hat level or far from main body
        diff = np.abs(f.astype(np.float32) - bg_f).max(axis=2)
        upper_fg = int((diff[:260, :] > 60).sum())
        if upper_fg > 30:
            note_frames.append((i, upper_fg))
    print(f"Frames with foreground above y=260: {note_frames[:20]} (total={len(note_frames)})")

    # Check if there's an audio/visual ending fade or black frames
    means = [round(float(frames[i].mean()), 1) for i in range(n - 30, n)]
    print("Last 30 frames brightness:", means)

    # Save frames summary
    stats = {"width": w, "height": h, "n_frames": n, "stable_range": [stable_idx[0], stable_idx[-1]]}
    (WORK / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
