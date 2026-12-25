import collections
import subprocess
from pathlib import Path
import numpy as np

OUT_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\real_padoru_stickers")
WORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\real_work")
ART_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7")
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)

MAIN_SRC = ART_DIR / ".user_uploaded" / "media_1798125525811_112c4a41.jpg"
BAG_SRC = ART_DIR / ".user_uploaded" / "media_1798125650449_0fa46327.jpg"
HAT_SRC = ART_DIR / "chad_padoru_hero_1798125639333.jpg"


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
                    if cy > 0 and mask[cy - 1, cx] and not vis[cy - 1, cx]:
                        vis[cy - 1, cx] = True; q.append((cy - 1, cx))
                    if cy + 1 < h and mask[cy + 1, cx] and not vis[cy + 1, cx]:
                        vis[cy + 1, cx] = True; q.append((cy + 1, cx))
                    if cx > 0 and mask[cy, cx - 1] and not vis[cy, cx - 1]:
                        vis[cy, cx - 1] = True; q.append((cy, cx - 1))
                    if cx + 1 < w and mask[cy, cx + 1] and not vis[cy, cx + 1]:
                        vis[cy, cx + 1] = True; q.append((cy, cx + 1))
                if len(pts) > len(best):
                    best = pts
    out = np.zeros((h, w), dtype=bool)
    for y, x in best:
        out[y, x] = True
    return out


def fill_interior_holes(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    inv = ~mask
    vis = np.zeros((h, w), dtype=bool)
    q = collections.deque()
    for x in range(w):
        for y in (0, h - 1):
            if inv[y, x] and not vis[y, x]:
                vis[y, x] = True; q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if inv[y, x] and not vis[y, x]:
                vis[y, x] = True; q.append((y, x))
    while q:
        y, x = q.popleft()
        if y > 0 and inv[y - 1, x] and not vis[y - 1, x]:
            vis[y - 1, x] = True; q.append((y - 1, x))
        if y + 1 < h and inv[y + 1, x] and not vis[y + 1, x]:
            vis[y + 1, x] = True; q.append((y + 1, x))
        if x > 0 and inv[y, x - 1] and not vis[y, x - 1]:
            vis[y, x - 1] = True; q.append((y, x - 1))
        if x + 1 < w and inv[y, x + 1] and not vis[y, x + 1]:
            vis[y, x + 1] = True; q.append((y, x + 1))
    return ~vis


def cutout_bag_person(rgba: np.ndarray) -> np.ndarray:
    h, w, _ = rgba.shape
    rgb = rgba[:, :, :3].astype(np.float32)
    # Handle horizontal tan gradient cleanly: fit linear RGB(x) using top strip y=0..18!
    xs_fit = np.arange(w, dtype=np.float32)
    bg_row = np.zeros((w, 3), dtype=np.float32)
    for c in range(3):
        vals = np.median(rgb[:20, :, c], axis=0)
        # Smooth linear fit across width
        p = np.polyfit(xs_fit, vals, 1)
        bg_row[:, c] = p[0] * xs_fit + p[1]
    # Also slightly darker downward: sample left/right margin column colors where clean
    left_c = np.median(rgb[20:260, :18, :], axis=1)
    right_c = np.median(rgb[20:260, w - 18:, :], axis=1)
    bg_field = bg_row[None, :, :].repeat(h, axis=0)
    # Adjust vertical gradient softly from top->bottom using left/right strips (y=20..260)
    for c in range(3):
        t_left = np.polyfit(np.arange(20, 260), left_c[:, c], 1)
        t_right = np.polyfit(np.arange(20, 260), right_c[:, c], 1)
        yy = np.arange(h, dtype=np.float32)[:, None]
        fx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        bg_field[:, :, c] = (t_left[0] * yy + t_left[1]) * (1.0 - fx) + (t_right[0] * yy + t_right[1]) * fx

    dist = np.linalg.norm(rgb - bg_field, axis=2)
    # Note: his skin inside face is surrounded by hair/glasses/ears, so edge flood-fill stops cleanly at hair/ear/hoodie!
    cand = dist < 34.0
    # Slightly more generous on pure background side outside x>305 and y<300 (where right-side tan sits!)
    yy, xx = np.indices((h, w))
    cand |= (dist < 46.0) & ((xx < 110) | (xx > 295) | (yy < 40))
    # Protect face/ears/neck cleanly so tan backdrop color never eats the cheek or nose!
    face_protect = (((xx - 208.0) / 76.0) ** 2 + ((yy - 165.0) / 96.0) ** 2) <= 1.0
    cand &= ~face_protect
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
        if y > 0 and not vis[y - 1, x] and cand[y - 1, x]:
            vis[y - 1, x] = True; q.append((y - 1, x))
        if y + 1 < h and not vis[y + 1, x] and cand[y + 1, x]:
            vis[y + 1, x] = True; q.append((y + 1, x))
        if x > 0 and not vis[y, x - 1] and cand[y, x - 1]:
            vis[y, x - 1] = True; q.append((y, x - 1))
        if x + 1 < w and not vis[y, x + 1] and cand[y, x + 1]:
            vis[y, x + 1] = True; q.append((y, x + 1))

    fg = keep_largest_component(~vis)
    alpha = np.clip(box_blur_2d(fg.astype(np.float32), r=1) * 1.2 - 0.1, 0.0, 1.0)
    alpha[~fg] = 0.0
    out = rgba.copy()
    out[:, :, 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    # Trim empty transparent border cleanly!
    ys, xs = np.where(out[:, :, 3] > 20)
    return out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def cutout_main_person(rgba: np.ndarray) -> np.ndarray:
    """Cleanly segment the royal-blue suit flexing man using verified grid coordinates from main_grid.png."""
    h, w, _ = rgba.shape
    rgb = rgba[:, :, :3].astype(np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    yy, xx = np.indices((h, w))

    # 1. Royal blue suit (jacket, sleeves, trousers, inner dark blue lining!)
    is_blue = (b > r + 15) & (b > 48)
    # 2. White dress shirt, cuffs, collar
    is_white = (lum > 142) & (np.abs(r - b) < 58) & (g > 125)
    # 3. Skin (face, neck, ears, fists, wrists) — strictly warm bright tones
    is_skin = (r > 105) & (g > 72) & (lum > 80) & (r > g + 5) & (b < r - 5)

    # Precise envelopes read directly from 50px/100px main_grid.png!
    # Left fist (viewer's left): x=50..180, y=108..205
    in_left_fist = (xx >= 50) & (xx <= 180) & (yy >= 108) & (yy <= 210)
    # Right fist + wrist + black watch (viewer's right): x=495..620, y=155..270
    in_right_fist = (xx >= 495) & (xx <= 622) & (yy >= 155) & (yy <= 275)
    # Head + face + ears (viewer center): x=292..455, y=120..295
    in_head = (xx >= 292) & (xx <= 455) & (yy >= 120) & (yy <= 295)
    # Torso / shirt / jacket tails (above pants line y=680): x=170..520, y=245..690
    in_torso = (xx >= 170) & (xx <= 520) & (yy >= 245) & (yy <= 690)
    # Left cuff: x=40..105, y=170..205
    in_cuff = (xx >= 35) & (xx <= 115) & (yy >= 170) & (yy <= 210)

    fg = is_blue | (is_white & (in_torso | in_cuff | in_head)) | (is_skin & (in_left_fist | in_right_fist | in_head | in_torso))

    # Include his black watch band & wrist gap (x=558..618, y=218..255)
    watch_zone = (xx >= 556) & (xx <= 616) & (yy >= 218) & (yy <= 258) & (lum < 90)
    fg |= watch_zone

    # Include his sleek black hair dome tightly (x=305..440, y=75..180) — Santa hat will sit on top of y=75..135!
    # Check elliptical hair dome matching main_grid.png: center (372, 138), rx=66, ry=64
    hair_ell = (((xx - 372.0) / 64.0) ** 2 + ((yy - 140.0) / 63.0) ** 2) <= 1.0
    # Exclude bright sky spots? Sky is darker/grayer; keep inside dome & forehead!
    fg |= hair_ell & (yy >= 75) & (yy <= 190)

    # Remove stray lamppost stick above left forearm without touching skin
    fg &= ~((xx < 66) & (yy < 155))
    fg &= ~((xx < 6) & (yy < 150))
    fg &= ~((xx > 650) & (yy < 280))
    # Remove any stray bottom-left pavement specks (keep only royal-blue jacket tail x=115..230, y=680..750)
    fg &= ~((xx < 210) & (yy > 750))
    fg &= ~((xx < 210) & (yy > 640) & (~is_blue))

    # Fill interior holes (eyebrows, pupils, glasses, shirt buttons, black watch, dark blue inner lining folds!)
    fg = keep_largest_component(fg)
    fg = fill_interior_holes(fg)

    # Soft anti-aliased edge feather (very light 1px so photo edges look crisp, not blurry!)
    alpha = np.clip(box_blur_2d(fg.astype(np.float32), r=1) * 1.25 - 0.12, 0.0, 1.0)
    alpha[~fg] = 0.0
    out = rgba.copy()
    out[:, :, 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    ys, xs = np.where(out[:, :, 3] > 20)
    return out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def extract_santa_hat() -> np.ndarray:
    """Extract clean cartoon Padoru red-and-white Santa hat directly from chad_padoru_hero_1798125639333.jpg."""
    w = load_rgba(HAT_SRC)
    # First flood-fill pure white outer background from borders
    rgb_full = w[:, :, :3].astype(np.int16)
    is_bg = (rgb_full.min(axis=2) >= 240) & ((rgb_full.max(axis=2) - rgb_full.min(axis=2)) <= 16)
    h_f, w_f = is_bg.shape
    vis = np.zeros((h_f, w_f), dtype=bool)
    q = collections.deque()
    for x in range(w_f):
        for y in (0, h_f - 1):
            if is_bg[y, x] and not vis[y, x]:
                vis[y, x] = True; q.append((y, x))
    for y in range(h_f):
        for x in (0, w_f - 1):
            if is_bg[y, x] and not vis[y, x]:
                vis[y, x] = True; q.append((y, x))
    while q:
        y, x = q.popleft()
        if y > 0 and is_bg[y - 1, x] and not vis[y - 1, x]:
            vis[y - 1, x] = True; q.append((y - 1, x))
        if y + 1 < h_f and is_bg[y + 1, x] and not vis[y + 1, x]:
            vis[y + 1, x] = True; q.append((y + 1, x))
        if x > 0 and is_bg[y, x - 1] and not vis[y, x - 1]:
            vis[y, x - 1] = True; q.append((y, x - 1))
        if x + 1 < w_f and is_bg[y, x + 1] and not vis[y, x + 1]:
            vis[y, x + 1] = True; q.append((y, x + 1))

    # Crop hat region: x=375..920, y=35..430
    crop = w[35:430, 375:920].copy()
    outer_bg = vis[35:430, 375:920]
    r, g, b = crop[:, :, 0].astype(np.int16), crop[:, :, 1].astype(np.int16), crop[:, :, 2].astype(np.int16)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    # Interior hat fills: bright red fabric OR bright white/light-lavender-shadow fur brim & pom-pom!
    is_red = (r > 140) & (r - g > 50)
    is_white_fur = (lum > 180) & (sat < 45) & (~outer_bg)
    # Exclude the tiny white shirt collar / bottom left face margin (yy > 365 is below brim!)
    hat_fill = (is_red | is_white_fur)
    hat_fill[375:, :] = False
    # Bridge the thin dark outline separating red fabric, brim, and pom-pom!
    bridged = hat_fill.copy()
    for _ in range(5):
        nxt = bridged.copy()
        nxt[1:, :] |= bridged[:-1, :]
        nxt[:-1, :] |= bridged[1:, :]
        nxt[:, 1:] |= bridged[:, :-1]
        nxt[:, :-1] |= bridged[:, 1:]
        bridged = nxt
    hat_mask = keep_largest_component(bridged & (~outer_bg))
    hat_mask = fill_interior_holes(hat_mask)
    crop[:, :, 3] = np.where(hat_mask, 255, 0).astype(np.uint8)
    ys, xs = np.where(hat_mask)
    return crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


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


def main():
    bag = cutout_bag_person(load_rgba(BAG_SRC))
    save_rgba(bag, OUT_DIR / "bag_person.png")
    preview(bag, WORK / "bag_preview_v2.png")
    print(f"bag_person: {bag.shape[1]}x{bag.shape[0]}")

    main_p = cutout_main_person(load_rgba(MAIN_SRC))
    save_rgba(main_p, OUT_DIR / "main_person.png")
    preview(main_p, WORK / "main_preview_v2.png")
    print(f"main_person: {main_p.shape[1]}x{main_p.shape[0]}")

    hat = extract_santa_hat()
    save_rgba(hat, OUT_DIR / "santa_hat.png")
    preview(hat, WORK / "hat_preview.png")
    print(f"santa_hat: {hat.shape[1]}x{hat.shape[0]}")


if __name__ == "__main__":
    main()
