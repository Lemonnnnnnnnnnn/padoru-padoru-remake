import json
import subprocess
from pathlib import Path
import numpy as np

OUT_ROOT = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili")
TWORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\trilogy_work")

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
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,sample_rate,channels",
            "-of", "json", str(p),
        ],
        text=True,
    )
    info = json.loads(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    dur = float(info["format"]["duration"])
    print(f"{name}: {v['width']}x{v['height']} {v['r_frame_rate']} nb={v.get('nb_frames')} {v['codec_name']} | {a['codec_name']} {a['sample_rate']}Hz {a['channels']}ch | dur={dur:.3f}s size={p.stat().st_size}")

def get_frame(video: Path, idx: int) -> np.ndarray:
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select=eq(n\\,{idx})", "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape((720, 1280, 3)).copy()

def save_png(arr: np.ndarray, path: Path) -> None:
    h, w, _ = arr.shape
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-", "-frames:v", "1", str(path)],
        input=arr.tobytes(), check=True,
    )

print("\n=== SEAM TOP-BAND DIFF CHECK (all3 720p) ===")
all3 = OUT_ROOT / "Padoru Padoru_全明星三段合集.mp4"
for seam in [340, 644, 948, 1252, 1556, 1860]:
    f_prev = get_frame(all3, seam - 1).astype(np.float32)
    f_next = get_frame(all3, seam).astype(np.float32)
    top_diff = float(np.abs(f_prev[:180] - f_next[:180]).mean())
    full_diff = float(np.abs(f_prev - f_next).mean())
    print(f"seam {seam-1}->{seam} ({seam/30.0:.2f}s): top_diff={top_diff:.4f}, full_diff={full_diff:.4f}")

# Check s2 entry frames (Pass 2A: orig fi=148,152,156 -> frame idx = fi - 36 = 112,116,120)
s2 = OUT_ROOT / "Padoru Padoru_真人换头反转版.mp4"
s3 = OUT_ROOT / "Padoru Padoru_橙女xQc反转版.mp4"
s1 = OUT_ROOT / "Padoru Padoru_紫蓝双人版.mp4"

# Build detailed pose verification grid:
# Row 0: s1 purple right (f215) & front (f219) & blue left (340+215-36=519) & blue right (340+223-36=527)
# Wait pose map: 201-204 front, 205-208 left, 209-212 back, 213-216 right
# Row 1: s2 Pass 2A entry fi=152 (idx 116), fi=158 (idx 122), Pass 2A right (idx 215-36=179), Pass 2B back (304+210-36=478)
# Row 2: s3 Pass 3B (start=304): front(202->470), left(206->474), back(210->478), right(214->482)
# NOTE mirror on Pass 3B: orig front->front, orig left->right, orig back->back, orig right->left!
def crop_char(fr: np.ndarray, mode: str) -> np.ndarray:
    # Resize 1280x720 crop y=220..520 by selecting horizontal center of activity or simple 2x downsample
    return fr[210:530, ::2]

r0 = np.concatenate([crop_char(get_frame(s1, 214), ""), np.full((320, 3, 3), 255, dtype=np.uint8), crop_char(get_frame(s1, 340 + 214 - 36), "")], axis=1)
r1 = np.concatenate([crop_char(get_frame(s2, 152 - 36), ""), np.full((320, 3, 3), 255, dtype=np.uint8), crop_char(get_frame(s2, 160 - 36), "")], axis=1)
r2 = np.concatenate([crop_char(get_frame(s3, 304 + 214 - 36), ""), np.full((320, 3, 3), 255, dtype=np.uint8), crop_char(get_frame(s3, 304 + 202 - 36), "")], axis=1)
r3 = np.concatenate([crop_char(get_frame(s3, 304 + 206 - 36), ""), np.full((320, 3, 3), 255, dtype=np.uint8), crop_char(get_frame(s3, 304 + 210 - 36), "")], axis=1)
sep = np.full((3, r0.shape[1], 3), 255, dtype=np.uint8)
grid = np.concatenate([r0, sep, r1, sep, r2, sep, r3], axis=0)
save_png(grid, TWORK / "verify_poses.png")
print("Saved verify_poses.png")

# Also check if s2 Pass 2A f140..158 has any audio-video sync or edge artifacts by checking zoomed entry
r_zoom = np.concatenate([
    get_frame(s2, 148 - 36)[220:520, :360],
    np.full((300, 3, 3), 255, dtype=np.uint8),
    get_frame(s2, 152 - 36)[220:520, :360],
    np.full((300, 3, 3), 255, dtype=np.uint8),
    get_frame(s2, 156 - 36)[220:520, :360],
], axis=1)
save_png(r_zoom, TWORK / "verify_s2_entry.png")
print("Saved verify_s2_entry.png")
