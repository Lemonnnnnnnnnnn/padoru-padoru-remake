import collections
import subprocess
from pathlib import Path
import numpy as np

ART_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7")
OUT_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\whale_padoru_sprites")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "right": ART_DIR / "whale_padoru_hero_1798122806466.jpg",
    "front": ART_DIR / "whale_padoru_front_1798122996313.jpg",
    "back": ART_DIR / "whale_padoru_back_1798122884451.jpg",
}


def load_rgba_ffmpeg(path: Path) -> np.ndarray:
    probe = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path),
        ],
        text=True,
    ).strip()
    w, h = map(int, probe.split("x"))
    raw = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-f", "rawvideo", "-pix_fmt", "rgba", "-",
        ]
    )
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
    "right": [(266, 635), (772, 635)],
    "front": [(280, 635), (796, 635)],
    "back": [(266, 635), (772, 635)],
}


def flood_fill_white_bg(
    rgba: np.ndarray,
    extra_seeds: list[tuple[int, int]] | None = None,
    threshold: int = 238,
    sat_max: int = 22,
) -> np.ndarray:
    h, w, _ = rgba.shape
    rgb = rgba[:, :, :3].astype(np.int16)
    maxc = rgb.max(axis=2)
    minc = rgb.min(axis=2)
    is_bg_cand = (minc >= threshold) & ((maxc - minc) <= sat_max)

    visited = np.zeros((h, w), dtype=bool)
    q = collections.deque()

    for sx, sy in extra_seeds or []:
        if 0 <= sy < h and 0 <= sx < w and is_bg_cand[sy, sx] and not visited[sy, sx]:
            visited[sy, sx] = True
            q.append((sy, sx))

    for x in range(w):
        if is_bg_cand[0, x] and not visited[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if is_bg_cand[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if is_bg_cand[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if is_bg_cand[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        y, x = q.popleft()
        if y > 0 and not visited[y - 1, x] and is_bg_cand[y - 1, x]:
            visited[y - 1, x] = True
            q.append((y - 1, x))
        if y + 1 < h and not visited[y + 1, x] and is_bg_cand[y + 1, x]:
            visited[y + 1, x] = True
            q.append((y + 1, x))
        if x > 0 and not visited[y, x - 1] and is_bg_cand[y, x - 1]:
            visited[y, x - 1] = True
            q.append((y, x - 1))
        if x + 1 < w and not visited[y, x + 1] and is_bg_cand[y, x + 1]:
            visited[y, x + 1] = True
            q.append((y, x + 1))

    out = rgba.copy()
    out[visited, 3] = 0

    # Gentle anti-aliased fringe unmixing on pixels strictly adjacent to removed background
    adj = np.zeros((h, w), dtype=bool)
    adj[1:, :] |= visited[:-1, :]
    adj[:-1, :] |= visited[1:, :]
    adj[:, 1:] |= visited[:, :-1]
    adj[:, :-1] |= visited[:, 1:]
    fringe = adj & (~visited)

    fy, fx = np.where(fringe)
    for y, x in zip(fy, fx):
        r, g, b = out[y, x, :3].astype(np.float32)
        sat = max(r, g, b) - min(r, g, b)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        # Only unmix whitish halo pixels (not already solid dark outline)
        if lum > 110 and sat < 35:
            # Assume composited over pure white (255,255,255) with dark outline (~35,35,60)
            # Alpha = how far from white
            dist = 255.0 - min(r, g, b)
            alpha = np.clip(dist / 205.0, 0.0, 1.0)
            if alpha > 0.02:
                nr = np.clip((r - 255.0 * (1.0 - alpha)) / alpha, 0.0, 255.0)
                ng = np.clip((g - 255.0 * (1.0 - alpha)) / alpha, 0.0, 255.0)
                nb = np.clip((b - 255.0 * (1.0 - alpha)) / alpha, 0.0, 255.0)
                out[y, x, 0] = int(round(nr))
                out[y, x, 1] = int(round(ng))
                out[y, x, 2] = int(round(nb))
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
        out_path = OUT_DIR / f"whale_padoru_{name}.png"
        save_rgba_ffmpeg(cut, out_path)
        print(f"Saved cutout: {out_path} ({cut.shape[1]}x{cut.shape[0]})")

    # Horizontally flip 3/4 right to make 3/4 left
    sprites["left"] = sprites["right"][:, ::-1, :].copy()
    left_path = OUT_DIR / "whale_padoru_left.png"
    save_rgba_ffmpeg(sprites["left"], left_path)
    print(f"Saved cutout: {left_path} ({sprites['left'].shape[1]}x{sprites['left'].shape[0]})")

    # Build a 4-pose turnaround preview on a dark blue-slate background to verify zero white halos
    # Downsample 2x via simple slicing/averaging so output is a crisp 2048x512 strip
    order = ["right", "front", "left", "back"]
    tiles = []
    for k in order:
        arr = sprites[k]
        h, w, _ = arr.shape
        # 2x2 box downsample for crisp preview
        nh, nw = h // 2, w // 2
        small = arr[: nh * 2, : nw * 2].reshape(nh, 2, nw, 2, 4).astype(np.float32)
        # Premultiplied alpha downsample
        a = small[:, :, :, :, 3:4] / 255.0
        rgb_pm = small[:, :, :, :, :3] * a
        a_avg = a.mean(axis=(1, 3))
        rgb_pm_avg = rgb_pm.mean(axis=(1, 3))
        rgb_avg = np.where(a_avg > 1e-4, rgb_pm_avg / np.maximum(a_avg, 1e-4), 0.0)
        tile = np.zeros((nh, nw, 4), dtype=np.uint8)
        tile[:, :, :3] = np.clip(np.round(rgb_avg), 0, 255).astype(np.uint8)
        tile[:, :, 3] = np.clip(np.round(a_avg[:, :, 0] * 255.0), 0, 255).astype(np.uint8)
        tiles.append(tile)

    strip_rgba = np.concatenate(tiles, axis=1)
    sh, sw, _ = strip_rgba.shape
    # Transparent sprite sheet
    sheet_rgba_path = OUT_DIR / "whale_padoru_sheet_rgba.png"
    save_rgba_ffmpeg(strip_rgba, sheet_rgba_path)

    # Preview on dark blue hallway-like color (#28508A) with subtle check grid
    bg = np.zeros((sh, sw, 4), dtype=np.uint8)
    yy, xx = np.indices((sh, sw))
    chk = ((yy // 32) + (xx // 32)) % 2
    bg[:, :, 0] = np.where(chk == 0, 42, 54)
    bg[:, :, 1] = np.where(chk == 0, 82, 98)
    bg[:, :, 2] = np.where(chk == 0, 140, 158)
    bg[:, :, 3] = 255

    alpha = strip_rgba[:, :, 3:4].astype(np.float32) / 255.0
    comp = bg.copy()
    comp[:, :, :3] = np.clip(
        np.round(strip_rgba[:, :, :3].astype(np.float32) * alpha + bg[:, :, :3].astype(np.float32) * (1.0 - alpha)),
        0,
        255,
    ).astype(np.uint8)
    preview_path = ART_DIR / "whale_padoru_turnaround_preview.png"
    save_rgba_ffmpeg(comp, preview_path)
    print(f"Saved sheet: {sheet_rgba_path}")
    print(f"Saved preview: {preview_path}")


if __name__ == "__main__":
    main()
