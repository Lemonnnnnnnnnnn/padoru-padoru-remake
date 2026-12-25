import collections
import subprocess
from pathlib import Path
import numpy as np

ART_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7")
OUT_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\purple_cat_padoru_sprites")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "right": ART_DIR / "purple_cat_padoru_hero_1798124781856.jpg",
    "front": ART_DIR / "purple_cat_padoru_front_1798124965542.jpg",
    "back": ART_DIR / "purple_cat_padoru_back_1798125044842.jpg",
}


def load_rgba_ffmpeg(path: Path) -> np.ndarray:
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
        text=True,
    ).strip()
    w, h = map(int, probe.split("x"))
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
    return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4)).copy()


def save_rgba_ffmpeg(img: np.ndarray, path: Path) -> None:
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
    "right": [(263, 639), (774, 636)],
    "front": [(278, 637), (798, 637)],
    "back": [(261, 640), (774, 636)],
}


def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    v = maxc
    deltac = maxc - minc
    s = np.where(maxc > 1e-6, deltac / np.maximum(maxc, 1e-6), 0.0)
    h = np.zeros_like(v)
    m = deltac > 1e-6
    rm = m & (maxc == r)
    gm = m & (maxc == g)
    bm = m & (maxc == b)
    h[rm] = ((g[rm] - b[rm]) / deltac[rm]) % 6.0
    h[gm] = ((b[gm] - r[gm]) / deltac[gm]) + 2.0
    h[bm] = ((r[bm] - g[bm]) / deltac[bm]) + 4.0
    h = h * 60.0
    return h, s, v


def hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    c = v * s
    x = c * (1.0 - np.abs(((h / 60.0) % 2.0) - 1.0))
    m = v - c
    hp = (h % 360.0) / 60.0
    r = np.zeros_like(v); g = np.zeros_like(v); b = np.zeros_like(v)
    for k, (rv, gv, bv) in enumerate([(c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x)]):
        sel = (hp >= k) & (hp < k + 1)
        r = np.where(sel, rv, r)
        g = np.where(sel, gv, g)
        b = np.where(sel, bv, b)
    return np.stack([r + m, g + m, b + m], axis=-1)


def fix_left_heterochromia(left_rgba: np.ndarray) -> np.ndarray:
    """In horizontally flipped left sprite, viewer's LEFT eye is amber-gold and RIGHT eye is rose-pink.
    Rotate iris hues cleanly so viewer's LEFT stays rose-pink and viewer's RIGHT stays amber-gold."""
    out = left_rgba.copy()
    rgb = out[:, :, :3].astype(np.float32) / 255.0
    h, s, v = rgb_to_hsv(rgb)
    # Only touch exact iris interiors (excludes red bow on far right & soft cheek blush below!)
    yy, xx = np.indices((out.shape[0], out.shape[1]))
    in_y = (yy >= 454) & (yy <= 550)
    # Viewer's LEFT eye (currently amber-gold: hue 12..65, sat >= 0.35, val >= 0.20)
    left_gold = in_y & (xx >= 295) & (xx <= 406) & (s >= 0.35) & (v >= 0.20) & (h >= 12.0) & (h <= 65.0)
    # Viewer's RIGHT eye (currently rose-pink/magenta: hue 300..359 or 0..8, sat >= 0.35)
    right_pink = in_y & (xx >= 470) & (xx <= 582) & (s >= 0.35) & (v >= 0.20) & ((h >= 300.0) | (h <= 8.0))
    if left_gold.any() and right_pink.any():
        h_new = h.copy()
        s_new = s.copy()
        v_new = v.copy()
        # Shift amber-gold (~36°) -> rose-pink (~332°), slightly boost brightness to match pink glow
        h_new[left_gold] = (h[left_gold] - 36.0 + 332.0) % 360.0
        # Shift rose-pink (~332°) -> amber-gold (~36°)
        h_new[right_pink] = (h[right_pink] - 332.0 + 36.0) % 360.0
        rgb_new = hsv_to_rgb(h_new, s_new, v_new)
        changed = left_gold | right_pink
        out[changed, :3] = np.clip(np.round(rgb_new[changed] * 255.0), 0, 255).astype(np.uint8)
        print(f"Swapped heterochromia iris hues cleanly: left_gold={int(left_gold.sum())}px, right_pink={int(right_pink.sum())}px")
    else:
        print(f"[warn] iris masks small: left_gold={int(left_gold.sum())}, right_pink={int(right_pink.sum())}")
    return out


def flood_fill_white_bg(rgba: np.ndarray, extra_seeds=None, threshold: int = 238, sat_max: int = 22) -> np.ndarray:
    h, w, _ = rgba.shape
    rgb = rgba[:, :, :3].astype(np.int16)
    maxc = rgb.max(axis=2)
    minc = rgb.min(axis=2)
    is_bg_cand = (minc >= threshold) & ((maxc - minc) <= sat_max)
    visited = np.zeros((h, w), dtype=bool)
    q = collections.deque()

    for sx, sy in extra_seeds or []:
        if 0 <= sy < h and 0 <= sx < w and is_bg_cand[sy, sx] and not visited[sy, sx]:
            visited[sy, sx] = True; q.append((sy, sx))

    for x in range(w):
        if is_bg_cand[0, x] and not visited[0, x]:
            visited[0, x] = True; q.append((0, x))
        if is_bg_cand[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True; q.append((h - 1, x))
    for y in range(h):
        if is_bg_cand[y, 0] and not visited[y, 0]:
            visited[y, 0] = True; q.append((y, 0))
        if is_bg_cand[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True; q.append((y, w - 1))

    while q:
        y, x = q.popleft()
        if y > 0 and not visited[y - 1, x] and is_bg_cand[y - 1, x]:
            visited[y - 1, x] = True; q.append((y - 1, x))
        if y + 1 < h and not visited[y + 1, x] and is_bg_cand[y + 1, x]:
            visited[y + 1, x] = True; q.append((y + 1, x))
        if x > 0 and not visited[y, x - 1] and is_bg_cand[y, x - 1]:
            visited[y, x - 1] = True; q.append((y, x - 1))
        if x + 1 < w and not visited[y, x + 1] and is_bg_cand[y, x + 1]:
            visited[y, x + 1] = True; q.append((y, x + 1))

    out = rgba.copy()
    out[visited, 3] = 0

    adj = np.zeros((h, w), dtype=bool)
    adj[1:, :] |= visited[:-1, :]
    adj[:-1, :] |= visited[1:, :]
    adj[:, 1:] |= visited[:, :-1]
    adj[:, :-1] |= visited[:, 1:]
    fy, fx = np.where(adj & (~visited))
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


def main() -> None:
    sprites = {}
    for name, src in SOURCES.items():
        img = load_rgba_ffmpeg(src)
        cut = flood_fill_white_bg(img, extra_seeds=EXTRA_SEEDS.get(name))
        sprites[name] = cut
        out_path = OUT_DIR / f"purple_cat_padoru_{name}.png"
        save_rgba_ffmpeg(cut, out_path)
        print(f"Saved: {out_path}")

    sprites["left"] = fix_left_heterochromia(sprites["right"][:, ::-1, :].copy())
    save_rgba_ffmpeg(sprites["left"], OUT_DIR / "purple_cat_padoru_left.png")

    tiles = []
    for k in ["right", "front", "left", "back"]:
        arr = sprites[k]
        h, w, _ = arr.shape
        nh, nw = h // 2, w // 2
        small = arr[:nh * 2, :nw * 2].reshape(nh, 2, nw, 2, 4).astype(np.float32)
        a = small[:, :, :, :, 3:4] / 255.0
        a_avg = a.mean(axis=(1, 3))
        rgb_avg = np.where(a_avg > 1e-4, (small[:, :, :, :, :3] * a).mean(axis=(1, 3)) / np.maximum(a_avg, 1e-4), 0.0)
        tile = np.zeros((nh, nw, 4), dtype=np.uint8)
        tile[:, :, :3] = np.clip(np.round(rgb_avg), 0, 255).astype(np.uint8)
        tile[:, :, 3] = np.clip(np.round(a_avg[:, :, 0] * 255.0), 0, 255).astype(np.uint8)
        tiles.append(tile)

    strip = np.concatenate(tiles, axis=1)
    save_rgba_ffmpeg(strip, OUT_DIR / "purple_cat_padoru_sheet_rgba.png")
    sh, sw, _ = strip.shape
    yy, xx = np.indices((sh, sw))
    chk = ((yy // 32) + (xx // 32)) % 2
    bg = np.zeros((sh, sw, 4), dtype=np.uint8)
    bg[:, :, 0] = np.where(chk == 0, 42, 54)
    bg[:, :, 1] = np.where(chk == 0, 82, 98)
    bg[:, :, 2] = np.where(chk == 0, 140, 158)
    bg[:, :, 3] = 255
    alpha = strip[:, :, 3:4].astype(np.float32) / 255.0
    comp = bg.copy()
    comp[:, :, :3] = np.clip(np.round(strip[:, :, :3].astype(np.float32) * alpha + bg[:, :, :3].astype(np.float32) * (1.0 - alpha)), 0, 255).astype(np.uint8)
    save_rgba_ffmpeg(comp, ART_DIR / "purple_cat_padoru_turnaround_preview.png")
    print("Saved preview & sheet.")


if __name__ == "__main__":
    main()
