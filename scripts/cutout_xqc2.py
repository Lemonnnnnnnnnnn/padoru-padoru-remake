import collections
import subprocess
from pathlib import Path
import numpy as np

OUT_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\orange_xqc_sprites")
OWORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\orange_work")
XQC2_SRC = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\.user_uploaded\media_1798129362431_4fed14e6.jpg")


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
    img = load_rgba(XQC2_SRC)
    # Crop tightly around head + headphones + blonde hair (from xqc2_grid.png: x=60..325, y=8..282)
    crop = img[8:284, 60:325].copy()
    h, w, _ = crop.shape
    rgb = crop[:, :, :3].astype(np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    yy, xx = np.indices((h, w))

    # In crop coords (x_orig - 60, y_orig - 8):
    #   Head center ≈ (130, 140)
    #   Top of head/headphones ≈ y=6
    #   Chin bottom ≈ y=264 (orig 272)
    #   Left hair/headphones outer edge ≈ x=12 (orig 72)
    #   Right hair/headphones outer edge ≈ x=248 (orig 308)
    #   Blonde hair is warm golden-tan (r > b + 15), skin is warm peach (r > b + 20)
    #   Walls & poster frame are cool/neutral bright gray-white (sat < 26, lum > 140)
    #   Shirt below y=195 is dark black (lum < 58)
    face_protect = (((xx - 130.0) / 76.0) ** 2 + ((yy - 145.0) / 108.0) ** 2) <= 1.0
    is_neutral_wall = (sat < 28) & (lum > 145)
    is_black_shirt = (yy > 188) & (lum < 62) & ((xx < 75) | (xx > 182) | (yy > 246))
    # Remove colorful poster frame inside x < 55 (orig < 115) & y < 195
    is_left_poster = (xx < 32) | ((xx < 52) & (yy < 105) & (sat < 35))
    is_left_poster_frame = (xx < 58) & (yy < 185) & (lum < 75) & (~(((xx - 130.0) / 96.0) ** 2 + ((yy - 125.0) / 102.0) ** 2 <= 1.0))
    # Remove the orange Claude icon + white arrow at bottom-right (orig x>253, y>190 -> crop x>193, y>182)
    is_orange_icon = (xx > 192) & (yy > 182)
    is_white_arrow = (xx > 218) & (yy > 140) & (lum > 180) & (sat < 38)
    # Tight head+hair oval envelope to cleanly exclude far-right wall/door & bottom-left black shoulder
    head_ell = (((xx - 130.0) / 118.0) ** 2 + ((yy - 126.0) / 122.0) ** 2) <= 1.0
    chin_ell = (((xx - 128.0) / 68.0) ** 2 + ((yy - 160.0) / 105.0) ** 2) <= 1.0
    hair_low_l = (xx >= 24) & (xx <= 88) & (yy >= 180) & (yy <= 248) & (r - b > 18) & (lum > 75)
    hair_low_r = (xx >= 176) & (xx <= 220) & (yy >= 180) & (yy <= 245) & (r - b > 18) & (lum > 75)

    cand = (
        is_neutral_wall | is_black_shirt | is_left_poster | is_left_poster_frame
        | is_orange_icon | is_white_arrow | (~(head_ell | chin_ell | hair_low_l | hair_low_r))
    ) & (~face_protect)

    # Specifically shave away the tiny poster/door sliver outside the left/right edges of black headphones!
    # Left headphone starts around x=24..60, y=120..200; white/gray frame below y=185 outside blonde hair
    cand |= (xx < 20)
    cand |= (xx > 246)
    cand |= (yy > 266)
    # Also remove tiny white arrow curve inside (crop x=220..255, y=140..180)
    cand |= (xx > 218) & (yy > 145) & (lum > 175) & (sat < 40)
    # Protect lower chin tip nicely
    chin_tip = (((xx - 128.0) / 56.0) ** 2 + ((yy - 210.0) / 56.0) ** 2) <= 1.0
    cand &= ~chin_tip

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
    save_rgba(bg, OWORK / "xqc2_head_preview.png")
    print(f"Saved new xqc_head.png ({hw}x{hh}) and preview.")


if __name__ == "__main__":
    main()
