import json
import subprocess
from pathlib import Path
import numpy as np

OUT_ROOT = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili")
TWORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\trilogy_work")
ALL3 = OUT_ROOT / "Padoru Padoru_全明星三段合集.mp4"

FILES = [
    "Padoru Padoru_紫蓝双人版.mp4",
    "Padoru Padoru_紫蓝双人版_低分辨率360p.mp4",
    "Padoru Padoru_真人换头反转版.mp4",
    "Padoru Padoru_真人换头反转版_低分辨率360p.mp4",
    "Padoru Padoru_橙女xQc反转版.mp4",
    "Padoru Padoru_橙女xQc反转版_低分辨率360p.mp4",
    "Padoru Padoru_全明星三段合集.mp4",
    "Padoru Padoru_全明星三段合集_低分辨率360p.mp4",
]

print("=== FFPROBE CHECK ===")
for name in FILES:
    p = OUT_ROOT / name
    info = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error",
         "-show_entries", "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,sample_rate,channels",
         "-of", "json", str(p)], text=True
    ))
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    print(f"{name}: {v['width']}x{v['height']} {v['r_frame_rate']} nb={v.get('nb_frames')} | {a['codec_name']} {a['sample_rate']}Hz {a['channels']}ch | dur={float(info['format']['duration']):.3f}s size={p.stat().st_size}")

def get_frame(video: Path, idx: int) -> np.ndarray:
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select=eq(n\\,{idx})", "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape((720, 1280, 3)).copy()

def window_shift(f_start: np.ndarray, f_end: np.ndarray) -> float:
    """Measure horizontal displacement (dx) of the upper hallway band (y=60..140) from f_start to f_end via normalized diff."""
    a = f_start[60:140, :, :].mean(axis=(0, 2))
    b = f_end[60:140, :, :].mean(axis=(0, 2))
    best_dx, best_err = 0, 1e9
    for dx in range(-80, 81):
        xs0 = max(100, 100 - dx)
        xs1 = min(1180, 1180 - dx)
        err = float(np.abs(a[xs0:xs1] - b[xs0 + dx:xs1 + dx]).mean())
        if err < best_err:
            best_err = err
            best_dx = dx
    return float(best_dx)

print("\n=== HALLWAY PAN DIRECTION CHECK (negative dx = scrolls LEFT, positive dx = scrolls RIGHT) ===")
GAP = 60
p1a_s, p1a_e = 160, 339
p1b_s, p1b_e = 340 + GAP + (140 - 36), 340 + GAP + (339 - 36)
p2a_s, p2a_e = 340 + GAP + 304 + GAP + (140 - 36), 340 + GAP + 304 + GAP + (339 - 36)
p2b_s, p2b_e = p2a_e + 1 + GAP + (140 - 36), p2a_e + 1 + GAP + (339 - 36)
p3a_s, p3a_e = p2b_e + 1 + GAP + (140 - 36), p2b_e + 1 + GAP + (339 - 36)
p3b_s, p3b_e = p3a_e + 1 + GAP + (140 - 36), p3a_e + 1 + GAP + (339 - 36)

for label, st, en in [
    ("Pass 1A (L->R, orig)", p1a_s, p1a_e),
    ("Pass 1B (R->L, rev) ", p1b_s, p1b_e),
    ("Pass 2A (L->R, fwd) ", p2a_s, p2a_e),
    ("Pass 2B (R->L, rev) ", p2b_s, p2b_e),
    ("Pass 3A (L->R, fwd) ", p3a_s, p3a_e),
    ("Pass 3B (R->L, rev) ", p3b_s, p3b_e),
]:
    fs = get_frame(ALL3, st)
    fe = get_frame(ALL3, en)
    dx = window_shift(fs, fe)
    print(f"  {label} [{st:4d}->{en:4d}]: hallway_dx={dx:+.0f} px")

print("\n=== ALL3 SEAM TOP-BAND DIFF CHECK ===")
seams = [340, 400, 704, 764, 1068, 1128, 1432, 1492, 1796, 1856, 2160]
for s in seams:
    fp = get_frame(ALL3, s - 1).astype(np.float32)
    fn = get_frame(ALL3, s).astype(np.float32)
    print(f"  {s-1}->{s} ({s/30.0:5.2f}s): top_diff={np.abs(fp[:180]-fn[:180]).mean():.4f} full_diff={np.abs(fp-fn).mean():.4f}")

# Check edge smearing at bg_min (frame 720) and bg_max (frame 1080)
f_min = get_frame(ALL3, 720).astype(float)
f_max = get_frame(ALL3, 1080).astype(float)
print("\n=== EDGE CLAMP CHECK ===")
print("  bg_min left  coldiff x=0..10:", np.round(np.abs(np.diff(f_min[:, :11], axis=1)).mean(axis=(0, 2)), 2))
print("  bg_max right coldiff x=1269..1279:", np.round(np.abs(np.diff(f_max[:, 1269:], axis=1)).mean(axis=(0, 2)), 2))
