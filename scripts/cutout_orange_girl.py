import collections
import subprocess
from pathlib import Path
import numpy as np

ART_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7")
OUT_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\orange_xqc_sprites")
OWORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\orange_work")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OWORK.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "right": ART_DIR / "orange_girl_padoru_hero_1798128583628.jpg",
    "front": ART_DIR / "orange_girl_padoru_front_1798128729987.jpg",
    "back": ART_DIR / "orange_girl_padoru_back_1798128812175.jpg",
}


def load_rgba(path: Path) -> np.ndarray:
    d = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
        text=True,
    ).strip()
    w, h = map(int, d.split("x"))
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
    return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4)).copy()


def save_rgba(img: np.ndarray, path: Path) -> None:
    h, w, _ = img.shape
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-i", "-",
            "-frames:v", "1", str(path),
        ],
        input=img.tobytes(),
        check=True,
    )


EXTRA_SEEDS = {
    "right": [(282, 410), (765, 567), (774, 637), (262, 639)],
    "front": [(292, 419), (295, 525), (278, 638), (801, 640)],
    "back": [(774, 636), (259, 643)],
}


def flood_fill_white_bg(rgba: np.ndarray, extra_seeds=None, threshold: int = 238, sat_max: int = 22) -> np.ndarray:
    h, w, _ = rgba.shape
    rgb = rgba[:, :, :3].astype(np.int16)
    is_bg_cand = (rgb.min(axis=2) >= threshold) & ((rgb.max(axis=2) - rgb.min(axis=2)) <= sat_max)
    vis = np.zeros((h, w), dtype=bool)
    q = collections.deque()
    for sx, sy in extra_seeds or []:
        if 0 <= sy < h and 0 <= sx < w and is_bg_cand[sy, sx] and not vis[sy, sx]:
            vis[sy, sx] = True; q.append((sy, sx))
    for x in range(w):
        for y in (0, h - 1):
            if is_bg_cand[y, x] and not vis[y, x]:
                vis[y, x] = True; q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_bg_cand[y, x] and not vis[y, x]:
                vis[y, x] = True; q.append((y, x))
    while q:
        y, x = q.popleft()
        if y > 0 and not vis[y - 1, x] and is_bg_cand[y - 1, x]:
            vis[y - 1, x] = True; q.append((y - 1, x))
        if y + 1 < h and not vis[y + 1, x] and is_bg_cand[y + 1, x]:
            vis[y + 1, x] = True; q.append((y + 1, x))
        if x > 0 and not vis[y, x - 1] and is_bg_cand[y, x - 1]:
            vis[y, x - 1] = True; q.append((y, x - 1))
        if x + 1 < w and not vis[y, x + 1] and is_bg_cand[y, x + 1]:
            vis[y, x + 1] = True; q.append((y, x + 1))

    out = rgba.copy()
    out[vis, 3] = 0
    adj = np.zeros((h, w), dtype=bool)
    adj[1:, :] |= vis[:-1, :]; adj[:-1, :] |= vis[1:, :]
    adj[:, 1:] |= vis[:, :-1]; adj[:, :-1] |= vis[:, 1:]
    fy, fx = np.where(adj & (~vis))
    for y, x in zip(fy, fx):
        r, g, b = out[y, x, :3].astype(np.float32)
        sat = max(r, g, b) - min(r, g, b)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        if lum > 110 and sat < 35:
            alpha = np.clip((255.0 - min(r, g, b)) / 205.0, 0.0, 1.0)
            if alpha > 0.02:
                out[y, x, 0] = int(round(np.clip((r - 255.0 * (1.0 - alpha)) / alpha, 0, 255)))
                out[y, x, 1] = int(round(np.clip((g - 255.0 * (1.0 - alpha)) / alpha, 0, 255)))
                out[y, x, 2] = int(round(np.clip((b - 255.0 * (1.0 - alpha)) / alpha, 0, 255)))
                out[y, x, 3] = int(round(alpha * 255.0))
            else:
                out[y, x, 3] = 0
    return out


def main():
    sprites = {}
    for name, src in SOURCES.items():
        cut = flood_fill_white_bg(load_rgba(src), extra_seeds=EXTRA_SEEDS.get(name))
        sprites[name] = cut
        save_rgba(cut, OUT_DIR / f"orange_girl_{name}.png")
    sprites["left"] = sprites["right"][:, ::-1, :].copy()
    save_rgba(sprites["left"], OUT_DIR / "orange_girl_left.png")

    tiles = []
    for k in ["right", "front", "left", "back"]:
        arr = sprites[k]
        h, w, _ = arr.shape
        nh, nw = h // 2, w // 2
        sm = arr[:nh * 2, :nw * 2].reshape(nh, 2, nw, 2, 4).astype(np.float32)
        a = sm[:, :, :, :, 3:4] / 255.0
        a_avg = a.mean(axis=(1, 3))
        rgb_avg = np.where(a_avg > 1e-4, (sm[:, :, :, :, :3] * a).mean(axis=(1, 3)) / np.maximum(a_avg, 1e-4), 0.0)
        tile = np.zeros((nh, nw, 4), dtype=np.uint8)
        tile[:, :, :3] = np.clip(np.round(rgb_avg), 0, 255).astype(np.uint8)
        tile[:, :, 3] = np.clip(np.round(a_avg[:, :, 0] * 255.0), 0, 255).astype(np.uint8)
        tiles.append(tile)
    strip = np.concatenate(tiles, axis=1)
    sh, sw, _ = strip.shape
    yy, xx = np.indices((sh, sw))
    chk = ((yy // 32) + (xx // 32)) % 2
    bg = np.zeros((sh, sw, 4), dtype=np.uint8)
    bg[:, :, 0] = np.where(chk == 0, 42, 54)
    bg[:, :, 1] = np.where(chk == 0, 82, 98)
    bg[:, :, 2] = np.where(chk == 0, 140, 158)
    bg[:, :, 3] = 255
    alpha = strip[:, :, 3:4].astype(np.float32) / 255.0
    bg[:, :, :3] = np.clip(np.round(strip[:, :, :3].astype(np.float32) * alpha + bg[:, :, :3].astype(np.float32) * (1.0 - alpha)), 0, 255).astype(np.uint8)
    save_rgba(bg, ART_DIR / "orange_girl_turnaround_preview.png")
    print("Saved all 4 orange girl sprites and preview.")


if __name__ == "__main__":
    main()
