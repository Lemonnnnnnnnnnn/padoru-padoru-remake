import collections
import subprocess
from pathlib import Path
import numpy as np

OUT_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\orange_xqc_sprites")
OWORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\orange_work")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OWORK.mkdir(parents=True, exist_ok=True)

XQC_SRC = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\.user_uploaded\media_1798128487513_1f33a217.jpg")


def load_rgba(path: Path) -> np.ndarray:
    d = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
        text=True,
    ).strip()
    w, h = map(int, d.split("x"))
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
    return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4)).copy()


def save_rgba(arr: np.ndarray, path: Path) -> None:
    h, w, _ = arr.shape
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-i", "-",
            "-frames:v", "1", str(path),
        ],
        input=arr.tobytes(),
        check=True,
    )


def box_blur_2d(arr: np.ndarray, r: int = 1) -> np.ndarray:
    out = arr.astype(np.float32)
    for _ in range(2):
        pad = np.pad(out, ((0, 0), (r, r)), mode="edge")
        csum = np.cumsum(pad, axis=1)
        out = (csum[:, 2 * r:] - np.pad(csum[:, :-2 * r - 1], ((0, 0), (1, 0)))) / (2 * r + 1)
        pad = np.pad(out, ((r, r), (0, 0)), mode="edge")
        csum = np.cumsum(pad, axis=0)
        out = (csum[2 * r:, :] - np.pad(csum[:-2 * r - 1, :], ((1, 0), (0, 0)))) / (2 * r + 1)
    return out


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    vis = np.zeros((h, w), dtype=bool)
    best = []
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not vis[y, x]:
                q = collections.deque([(y, x)])
                vis[y, x] = True
                pts = []
                while q:
                    cy, cx = q.popleft()
                    pts.append((cy, cx))
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
                            vis[ny, nx] = True; q.append((ny, nx))
                if len(pts) > len(best):
                    best = pts
    out = np.zeros((h, w), dtype=bool)
    for y, x in best:
        out[y, x] = True
    return out


def main():
    img = load_rgba(XQC_SRC)
    # Crop tightly around xQc head + headphones (from xqc_grid.png: x=290..660, y=20..410)
    crop = img[20:415, 290:660].copy()
    h, w, _ = crop.shape
    rgb = crop[:, :, :3].astype(np.float32)
    # Wall color sampled from left top corner (bright warm cream) & right edge (above/around nose!)
    wall_samples = np.concatenate([
        rgb[:60, :35].reshape(-1, 3),
        rgb[100:220, :20].reshape(-1, 3),
        rgb[:35, w - 50:w - 10].reshape(-1, 3),
        rgb[120:200, w - 35:].reshape(-1, 3),
    ], axis=0)
    wall_med = np.median(wall_samples, axis=0)
    print(f"xQc wall RGB median = {wall_med}")
    dist = np.linalg.norm(rgb - wall_med[None, None, :], axis=2)

    # Also remove white t-shirt bottom & gray framed wall edge on far left/right (xx < 30 & y > 230; xx > 335 & y < 120)
    # Background flood-fill from borders where wall-like bright beige/cream OR bright white shirt at bottom!
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    yy, xx = np.indices((h, w))

    # Strict wall/gray-door/pink-poster background detection (preserving full iconic nose tip!)
    face_protect = (((xx - 235.0) / 86.0) ** 2 + ((yy - 220.0) / 108.0) ** 2) <= 1.0
    is_gray_wall = (sat < 30) & (lum > 132)
    is_pink_poster = (r > 195) & (g < 155) & (b < 165) & (xx > 318) & (yy > 180)
    is_right_wall = (xx > 324) & (yy > 110) & ((dist < 62.0) | is_gray_wall | (lum < 145))
    is_top_gray = (yy < 100) & (xx < 120) & (sat < 36) & (lum > 115)
    is_top_right_wall = (yy < 80) & (xx > 215) & (sat < 38) & (lum > 135)
    is_dark_poster = (xx > 328) & (lum < 140)
    cand = ((dist < 44.0) | is_gray_wall | is_pink_poster | is_right_wall | is_top_gray | is_top_right_wall | is_dark_poster) & (~face_protect)
    # Remove tiny pink poster pixel sliver right under nose tip (crop x=318..340, y=260..320)
    cand |= (r > 185) & (r - g > 48) & (xx > 306) & (yy > 265)
    cand |= (xx > 332) & (yy > 120)
    # Trim blue chair peeking at far bottom-left (x<75, y>305)
    cand |= (xx < 75) & (yy > 305)
    # Trim bottom white tee below chin cleanly!
    chin_ell = (((xx - 220.0) / 105.0) ** 2 + ((yy - 210.0) / 165.0) ** 2) <= 1.0
    is_white_tee = (yy > 305) & (lum > 165) & (sat < 30) & (~face_protect)
    cand |= is_white_tee | ((yy > 312) & (~chin_ell))
    # Trim bottom-left gray frame & dark headphone tip sticking down on far left
    cand |= (xx < 42) & (yy > 205)
    cand |= (xx < 125) & (yy > 318)
    cand |= (yy > 368)

    vis = np.zeros((h, w), dtype=bool)
    q = collections.deque()
    for x in range(w):
        for y in (0, h - 1):
            if cand[y, x] and not vis[y, x]:
                vis[y, x] = True; q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if cand[y, x] and not vis[y, x]:
                vis[y, x] = True; q.append((y, x))
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and not vis[ny, nx] and cand[ny, nx]:
                vis[ny, nx] = True; q.append((ny, nx))

    fg = keep_largest_component(~vis)
    alpha = np.clip(box_blur_2d(fg.astype(np.float32), r=1) * 1.2 - 0.1, 0.0, 1.0)
    alpha[~fg] = 0.0
    crop[:, :, 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    ys, xs = np.where(crop[:, :, 3] > 20)
    head = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    save_rgba(head, OUT_DIR / "xqc_head.png")

    # Preview on blue checkerboard
    hh, hw, _ = head.shape
    yy2, xx2 = np.indices((hh, hw))
    chk = ((yy2 // 20) + (xx2 // 20)) % 2
    bg = np.zeros((hh, hw, 4), dtype=np.uint8)
    bg[:, :, 0] = np.where(chk == 0, 42, 70)
    bg[:, :, 1] = np.where(chk == 0, 82, 115)
    bg[:, :, 2] = np.where(chk == 0, 140, 175)
    bg[:, :, 3] = 255
    a = head[:, :, 3:4].astype(np.float32) / 255.0
    bg[:, :, :3] = np.clip(np.round(head[:, :, :3].astype(np.float32) * a + bg[:, :, :3].astype(np.float32) * (1.0 - a)), 0, 255).astype(np.uint8)
    save_rgba(bg, OWORK / "xqc_head_preview.png")
    print(f"Saved xqc_head.png ({hw}x{hh}) and preview.")


if __name__ == "__main__":
    main()
