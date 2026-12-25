import collections
import subprocess
from pathlib import Path
import numpy as np

OUT_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\real_padoru_stickers")
WORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\real_work")
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)

MAIN_SRC = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\.user_uploaded\media_1798125525811_112c4a41.jpg")
BAG_SRC = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\.user_uploaded\media_1798125650449_0fa46327.jpg")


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


def cutout_bag_person(rgba: np.ndarray) -> np.ndarray:
    """Cleanly remove uniform warm tan studio backdrop from media_1798125650449_0fa46327.jpg."""
    h, w, _ = rgba.shape
    rgb = rgba[:, :, :3].astype(np.float32)
    # Sample backdrop color from top corners
    samples = np.concatenate([rgb[:25, :25].reshape(-1, 3), rgb[:25, w - 25:].reshape(-1, 3), rgb[100:140, :20].reshape(-1, 3)], axis=0)
    bg_med = np.median(samples, axis=0)
    print(f"Bag backdrop RGB median = {bg_med}")
    dist = np.linalg.norm(rgb - bg_med[None, None, :], axis=2)
    # Flood fill from edges where dist < 34 (keeps curly brown hair & peach face intact!)
    cand = dist < 34.0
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

    out = rgba.copy()
    alpha = (~vis).astype(np.float32)
    # Gentle edge feather
    alpha = np.clip(box_blur_2d(alpha, r=1) * 1.15 - 0.1, 0.0, 1.0)
    # Set alpha 0 strictly on solid bg
    alpha[vis] = 0.0
    # Slight color despill on semi-transparent boundary pixels
    out[:, :, 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    return out


def make_grid_overlay(rgba: np.ndarray, path: Path) -> None:
    """Save image with faint 50px/100px coordinate lines for accurate foreground masking."""
    out = rgba[:, :, :3].copy()
    h, w, _ = out.shape
    for x in range(0, w, 50):
        col = (0, 255, 0) if x % 100 == 0 else (0, 160, 0)
        out[:, x:x + 1, :] = col
    for y in range(0, h, 50):
        col = (0, 255, 0) if y % 100 == 0 else (0, 160, 0)
        out[y:y + 1, :, :] = col
    rgba_out = np.dstack([out, np.full((h, w), 255, dtype=np.uint8)])
    save_rgba(rgba_out, path)


def cutout_blue_suit_preview(rgba: np.ndarray) -> np.ndarray:
    """Segment the royal-blue suit flexing man from the dark warm night street!"""
    h, w, _ = rgba.shape
    rgb = rgba[:, :, :3].astype(np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    # Background is dark brown/black/warm orange street: B is always LOW relative to R/G, or very dark!
    # Subject parts:
    # 1. Royal blue suit jacket/pants/sleeve: B > R + 18 and B > 55
    is_blue_suit = (b > r + 15) & (b > 50)
    # 2. Bright white dress shirt & collar & cuff & glasses glint: high lum & low warm bias (R - B < 45)
    is_white_shirt = (lum > 145) & (np.abs(r - b) < 55) & (g > 130)
    # 3. Skin (face, neck, ears, hands/fists): warm & bright (lum > 85, r > 110, r > g + 8, g > b - 10)
    is_skin = (r > 105) & (g > 70) & (lum > 82) & (r > g + 5) & (b < r - 5)

    # Restrict skin/white to rough human envelope so street lights/crosswalk aren't kept!
    yy, xx = np.indices((h, w))
    # Crosswalk / bottom pavement is warm yellow-brown at bottom right (x>450, y>450)
    in_body = (
        # Head + hair + ears
        ((xx >= 285) & (xx <= 465) & (yy >= 75) & (yy <= 290))
        # Left arm (viewer left) + fist
        | ((xx >= 0) & (xx <= 290) & (yy >= 165) & (yy <= 520))
        # Right arm (viewer right) + fist
        | ((xx >= 455) & (xx <= 670) & (yy >= 170) & (yy <= 460))
        # Torso + flared open suit jacket + pants
        | ((xx >= 115) & (xx <= 580) & (yy >= 245) & (yy <= h))
    )
    # Hair sits tightly inside x=295..450, y=80..220 (dark black, NOT dark warm street sky!)
    # Notice sky behind his hair has B ≈ R ≈ G ≈ 8..18, whereas hair has neat silhouette!
    # Wait: use bright subject seed + keep black hair region conservatively via inspection!
    fg = is_blue_suit | ((is_white_shirt | is_skin) & in_body)
    # Also exclude bright crosswalk/streetlights in far top-left/right
    fg &= ~((xx < 120) & (yy < 165))
    fg &= ~((xx > 655) & (yy < 300))
    # Keep his black hair ellipse tightly (we'll refine after reading grid overlay!)
    fg_u8 = fg.astype(np.float32)

    out = rgba.copy()
    out[:, :, 3] = np.clip(np.round(fg_u8 * 255.0), 0, 255).astype(np.uint8)
    return out


def main():
    bag = load_rgba(BAG_SRC)
    bag_cut = cutout_bag_person(bag)
    save_rgba(bag_cut, OUT_DIR / "bag_person_raw.png")

    main_img = load_rgba(MAIN_SRC)
    make_grid_overlay(main_img, WORK / "main_grid.png")
    main_cut = cutout_blue_suit_preview(main_img)

    # Preview both on checkerboard
    def preview(rgba: np.ndarray, path: Path):
        h, w, _ = rgba.shape
        yy, xx = np.indices((h, w))
        chk = ((yy // 24) + (xx // 24)) % 2
        bg = np.zeros((h, w, 4), dtype=np.uint8)
        bg[:, :, 0] = np.where(chk == 0, 42, 70)
        bg[:, :, 1] = np.where(chk == 0, 82, 115)
        bg[:, :, 2] = np.where(chk == 0, 140, 175)
        bg[:, :, 3] = 255
        a = rgba[:, :, 3:4].astype(np.float32) / 255.0
        comp = bg.copy()
        comp[:, :, :3] = np.clip(np.round(rgba[:, :, :3].astype(np.float32) * a + bg[:, :, :3].astype(np.float32) * (1.0 - a)), 0, 255).astype(np.uint8)
        save_rgba(comp, path)

    preview(bag_cut, WORK / "bag_preview.png")
    preview(main_cut, WORK / "main_preview.png")
    print("Saved previews.")


if __name__ == "__main__":
    main()
