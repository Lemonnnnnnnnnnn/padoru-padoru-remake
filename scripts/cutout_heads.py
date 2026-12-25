import collections
import subprocess
from pathlib import Path
import numpy as np

ART_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7")
OUT_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\real_padoru_stickers")
WORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\real_work")
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)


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


def resize_rgba(img: np.ndarray, nw: int, nh: int) -> np.ndarray:
    h, w, _ = img.shape
    raw = subprocess.check_output(
        [
            "ffmpeg", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-i", "-",
            "-vf", f"scale={nw}:{nh}:flags=lanczos",
            "-f", "rawvideo", "-pix_fmt", "rgba", "-",
        ],
        input=img.tobytes(),
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape((nh, nw, 4)).copy()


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


def alpha_blend(canvas: np.ndarray, sp: np.ndarray, dx: int, dy: int) -> None:
    ch, cw, _ = canvas.shape
    sh, sw, _ = sp.shape
    x0, y0 = max(0, dx), max(0, dy)
    x1, y1 = min(cw, dx + sw), min(ch, dy + sh)
    if x1 <= x0 or y1 <= y0:
        return
    p = sp[y0 - dy:y1 - dy, x0 - dx:x1 - dx].astype(np.float32)
    a = p[:, :, 3:4] / 255.0
    dst = canvas[y0:y1, x0:x1].astype(np.float32)
    canvas[y0:y1, x0:x1, :3] = np.clip(np.round(p[:, :, :3] * a + dst[:, :, :3] * (1.0 - a)), 0, 255).astype(np.uint8)
    canvas[y0:y1, x0:x1, 3] = np.clip(np.round(np.maximum(dst[:, :, 3:4], p[:, :, 3:4])), 0, 255)[:, :, 0].astype(np.uint8)


def crop_head_only(rgba: np.ndarray, y_cut: int, ell_params=None) -> np.ndarray:
    """Crop strictly down to the jaw/chin line (no shoulders/shirt/hoodie)."""
    out = rgba.copy()
    h, w, _ = out.shape
    out[y_cut:, :, 3] = 0
    if ell_params is not None:
        cx, cy, rx, ry = ell_params
        yy, xx = np.indices((h, w))
        # Soft curve trim strictly below chin to remove collar/neck sides smoothly
        in_chin = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
        keep = (yy < y_cut - 35) | in_chin
        out[~keep, 3] = 0
    # Drop stray collar/shirt bits detached from head
    m = keep_largest_component(out[:, :, 3] > 20)
    out[:, :, 3] = np.where(m, out[:, :, 3], 0).astype(np.uint8)
    ys, xs = np.where(out[:, :, 3] > 20)
    return out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def clean_santa_hat() -> np.ndarray:
    """Polish santa_hat.png to remove tiny dark forehead/hair slivers below brim."""
    hat = load_rgba(OUT_DIR / "santa_hat.png")
    h, w, _ = hat.shape
    r, g, b, a = hat[:, :, 0].astype(np.int16), hat[:, :, 1].astype(np.int16), hat[:, :, 2].astype(np.int16), hat[:, :, 3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    yy, xx = np.indices((h, w))
    # Keep red fabric + white brim/pom-pom (exclude warm peach skin spikes below brim!)
    is_skin = (r > 180) & (g > 110) & (b < g) & (r - b > 45) & (yy > 260)
    is_brim_or_red = ((r > 140) & (r - g > 50)) | ((lum > 185) & (sat < 42))
    is_brim_or_red &= ~is_skin
    # Keep largest red+white shape, then grow by 3px to retain crisp outline (avoiding stray outer lines!)
    core = keep_largest_component(is_brim_or_red & (a > 128))
    # Bridge dark outline inside brim/pompom via 5px dilate -> intersect with original alpha & not skin
    bridged = core.copy()
    for _ in range(4):
        nxt = bridged.copy()
        nxt[1:, :] |= bridged[:-1, :]
        nxt[:-1, :] |= bridged[1:, :]
        nxt[:, 1:] |= bridged[:, :-1]
        nxt[:, :-1] |= bridged[:, 1:]
        bridged = nxt
    # Wait: keep only hat pixels from original alpha where (core OR bright white OR red OR near core <= 3px)
    final_m = bridged & (a > 128) & (~is_skin)
    # Remove tiny black whisker at far left (x < 40 and y > 130) and far right bottom (x > 370 and y > 300)
    final_m &= ~((xx < 35) & (yy > 150) & (lum < 80))
    final_m &= ~((xx > 372) & (yy > 295) & (lum < 80))
    # Clean bottom edge strictly below white brim curve: drop dark slivers sticking beneath white fur
    # Just keep largest component of non-skin hat fill (with 4px outline ring via distance from red/white)
    hat_core = keep_largest_component(((r > 140) & (r - g > 50)) | ((lum > 190) & (sat < 40) & (a > 128)))
    # Check bridged red+white again using 6px bridge ONLY inside hat_core area
    rw = ((r > 140) & (r - g > 50)) | ((lum > 190) & (sat < 40) & (a > 128))
    rw &= ~is_skin
    rw_b = rw.copy()
    for _ in range(5):
        n = rw_b.copy()
        n[1:, :] |= rw_b[:-1, :]; n[:-1, :] |= rw_b[1:, :]; n[:, 1:] |= rw_b[:, :-1]; n[:, :-1] |= rw_b[:, 1:]
        rw_b = n
    rw_b = keep_largest_component(rw_b)
    # Shrink by 1px to shave stray hair spikes, keep exact outline
    clean_m = rw_b & (a > 128) & (~is_skin)
    clean_m &= ~((xx < 40) & (yy > 130) & (lum < 90))
    clean_m &= ~((xx > 365) & (yy > 280) & (lum < 90))
    # Also shave bottom dark pixels below y=300 where there's no white fur above within 5px
    hat[:, :, 3] = np.where(clean_m, a, 0).astype(np.uint8)
    # Remove any isolated tiny specks
    m2 = keep_largest_component(hat[:, :, 3] > 20)
    hat[:, :, 3] = np.where(m2, hat[:, :, 3], 0).astype(np.uint8)
    ys, xs = np.where(hat[:, :, 3] > 20)
    return hat[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def preview(rgba: np.ndarray, path: Path):
    h, w, _ = rgba.shape
    yy, xx = np.indices((h, w))
    chk = ((yy // 20) + (xx // 20)) % 2
    bg = np.zeros((h, w, 4), dtype=np.uint8)
    bg[:, :, 0] = np.where(chk == 0, 42, 70)
    bg[:, :, 1] = np.where(chk == 0, 82, 115)
    bg[:, :, 2] = np.where(chk == 0, 140, 175)
    bg[:, :, 3] = 255
    alpha_blend(bg, rgba, 0, 0)
    save_rgba(bg, path)


def main():
    mp = load_rgba(OUT_DIR / "main_person.png")
    bp = load_rgba(OUT_DIR / "bag_person.png")
    print(f"Loaded main_person={mp.shape[1]}x{mp.shape[0]}, bag_person={bp.shape[1]}x{bp.shape[0]}")

    # Inspect head region inside trimmed main_person (top was y=77 -> chin is around y≈185..205 inside trimmed!)
    # Let's check exact row widths of main_person top 260px to find neck/chin cleanly!
    print("main_person top y widths (find chin/neck pinch):")
    for y in range(120, 260, 10):
        xs = np.where(mp[y, :, 3] > 128)[0]
        # focus center x=250..450 (head)
        xs = xs[(xs >= 250) & (xs <= 460)]
        if xs.size > 0:
            print(f"  y={y:3d}: x={xs.min():3d}..{xs.max():3d} (w={xs.max()-xs.min():3d})")

    # Cut main_head cleanly right under jaw/chin (exclude wide shirt collar below!)
    # Head in main_person: center x≈358, top y=0, jaw bottom y≈196
    m_head = mp[:205, 275:442].copy()
    # Keep ONLY skin/hair/glasses component tightly (drop white collar corners at bottom left/right!)
    r, g, b = m_head[:, :, 0].astype(np.int16), m_head[:, :, 1].astype(np.int16), m_head[:, :, 2].astype(np.int16)
    yy, xx = np.indices((m_head.shape[0], m_head.shape[1]))
    # Smooth curved jaw trim (bottom ellipse centered at (82, 118), rx=68, ry=78)
    jaw = (((xx - 83.0) / 72.0) ** 2 + ((yy - 110.0) / 86.0) ** 2) <= 1.0
    # Drop bright white shirt collar pixels in bottom region y > 160
    is_collar = (yy > 160) & (r > 195) & (g > 195) & (b > 195)
    m_head[:, :, 3] = np.where((m_head[:, :, 3] > 20) & ((yy < 130) | jaw) & (~is_collar), m_head[:, :, 3], 0)
    m_head[:, :, 3] = np.where(keep_largest_component(m_head[:, :, 3] > 20), m_head[:, :, 3], 0)
    ys, xs = np.where(m_head[:, :, 3] > 20)
    m_head = m_head[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    save_rgba(m_head, OUT_DIR / "main_head.png")
    print(f"main_head: {m_head.shape[1]}x{m_head.shape[0]}")

    # Cut bag_head cleanly right under chin (no gray hoodie or navy t-shirt!)
    b_head = bp[:255, 95:320].copy()
    r2, g2, b2 = b_head[:, :, 0].astype(np.int16), b_head[:, :, 1].astype(np.int16), b_head[:, :, 2].astype(np.int16)
    yy2, xx2 = np.indices((b_head.shape[0], b_head.shape[1]))
    # Chin ellipse centered at (110, 145), rx=84, ry=105
    b_jaw = (((xx2 - 111.0) / 86.0) ** 2 + ((yy2 - 140.0) / 106.0) ** 2) <= 1.0
    # Drop gray hoodie fabric (low saturation gray lum > 150) below y > 200
    b_sat = np.maximum(np.maximum(r2, g2), b2) - np.minimum(np.minimum(r2, g2), b2)
    is_hoodie = (yy2 > 195) & (b_sat < 28)
    b_head[:, :, 3] = np.where((b_head[:, :, 3] > 20) & ((yy2 < 165) | b_jaw) & (~is_hoodie), b_head[:, :, 3], 0)
    b_head[:, :, 3] = np.where(keep_largest_component(b_head[:, :, 3] > 20), b_head[:, :, 3], 0)
    ys2, xs2 = np.where(b_head[:, :, 3] > 20)
    b_head = b_head[ys2.min():ys2.max() + 1, xs2.min():xs2.max() + 1]
    save_rgba(b_head, OUT_DIR / "bag_head.png")
    print(f"bag_head: {b_head.shape[1]}x{b_head.shape[0]}")

    # Rotate bag_head 90° clockwise -> head top points LEFT, chin points RIGHT, smiling face UP (parallel to ground!)
    b_head_horiz = np.rot90(b_head, k=-1).copy()
    save_rgba(b_head_horiz, OUT_DIR / "bag_head_horiz.png")

    hat = clean_santa_hat()
    save_rgba(hat, OUT_DIR / "santa_hat_clean.png")
    print(f"santa_hat_clean: {hat.shape[1]}x{hat.shape[0]}")

    # Build quick side-by-side preview of:
    # Left: main_head + santa_hat | Middle: bag_head | Right: bag_head_horiz
    preview(m_head, WORK / "head_main_preview.png")
    preview(b_head, WORK / "head_bag_preview.png")
    preview(hat, WORK / "hat_clean_preview.png")

    # Quick mock on real hallway frame f229 (ORIGINAL Nero body head-swap vs pure floating heads!)
    hall = load_rgba(ART_DIR / "scratch" / "video_work" / "hallway_pano_clean.png")
    orig_f229 = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru !原版.mp4",
         "-vf", "select='eq(n,229)'", "-f", "rawvideo", "-pix_fmt", "rgba", "-frames:v", "1", "-"]
    )
    f229 = np.frombuffer(orig_f229, dtype=np.uint8).reshape((720, 1280, 4)).copy()
    # Crop around Nero f229 (x=320..660, y=220..520) -> 340x300
    # Composite Option A: Nero's original body + real main_head + santa_hat + horizontal bag_head replacing sack!
    # Also Option B: Pure hallway + floating real main_head+hat + horizontal bag_head!
    mh_sc = resize_rgba(m_head, 112, int(round(m_head.shape[0] * 112 / m_head.shape[1])))
    hat_sc = resize_rgba(hat, 152, int(round(hat.shape[0] * 152 / hat.shape[1])))
    bh_sc = resize_rgba(b_head_horiz, 136, int(round(b_head_horiz.shape[0] * 136 / b_head_horiz.shape[1])))

    # Erase Nero's head + white sack on f229 cleanly using pano shifted for f229 (dx = 0.31843*29 - 0.00537 = 9.23, pad=40)
    bg_f229 = hall[:, 49:49 + 1280].copy()
    opt_a = f229.copy()
    # Keep Nero's red Santa body ONLY (y=395..500, x=435..575), erase Nero's head/hair/bow (y=245..402, x=360..595) and sack (y=395..505, x=365..480)!
    opt_a[240:403, 360:595] = bg_f229[240:403, 360:595]
    opt_a[395:510, 360:472] = bg_f229[395:510, 360:472]
    # Place bag_head_horiz right behind Nero resting on ground (y=493)!
    alpha_blend(opt_a, bh_sc, 342, 494 - bh_sc.shape[0])
    # Place main_head right atop Nero's collar!
    alpha_blend(opt_a, mh_sc, 444, 412 - mh_sc.shape[0])
    # Place santa_hat neatly on top of main_head!
    alpha_blend(opt_a, hat_sc, 434, 412 - mh_sc.shape[0] - 58)

    opt_b = bg_f229.copy()
    alpha_blend(opt_b, bh_sc, 342, 494 - bh_sc.shape[0])
    alpha_blend(opt_b, mh_sc, 444, 455 - mh_sc.shape[0])
    alpha_blend(opt_b, hat_sc, 434, 455 - mh_sc.shape[0] - 58)

    comp = np.concatenate([opt_a[220:520, 310:640], np.full((300, 6, 4), 255, np.uint8), opt_b[220:520, 310:640]], axis=1)
    save_rgba(comp, WORK / "real_heads_options.png")
    print("Saved real_heads_options.png")


if __name__ == "__main__":
    main()
