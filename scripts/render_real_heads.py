import collections
import json
import subprocess
from pathlib import Path
import numpy as np

WORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\video_work")
RWORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\real_work")
OUT_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\real_padoru_stickers")
ORIG_VIDEO = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru !原版.mp4")
OUT_720 = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru_真人换头版.mp4")
OUT_360 = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru_真人换头版_低分辨率360p.mp4")
H, W = 720, 1280


def load_png(path: Path, pix: str = "rgba") -> np.ndarray:
    d = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
        text=True,
    ).strip()
    pw, ph = map(int, d.split("x"))
    c = 4 if pix == "rgba" else 3
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", pix, "-"])
    return np.frombuffer(raw, dtype=np.uint8).reshape((ph, pw, c)).copy()


def save_png(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    pix = "rgba" if c == 4 else "rgb24"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-i", "-",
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


def sample_pano(pano: np.ndarray, x_offset: float, pad_left: int) -> np.ndarray:
    pw = pano.shape[1]
    xs = np.arange(W, dtype=np.float32) + pad_left + x_offset
    xs_c = np.clip(xs, 0.0, pw - 1.0001)
    x0 = np.floor(xs_c).astype(np.int32)
    x1 = x0 + 1
    f = (xs_c - x0)[None, :, None]
    return pano[:, x0, :].astype(np.float32) * (1.0 - f) + pano[:, x1, :].astype(np.float32) * f


def dilate_bool(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(r):
        nxt = out.copy()
        nxt[1:, :] |= out[:-1, :]
        nxt[:-1, :] |= out[1:, :]
        nxt[:, 1:] |= out[:, :-1]
        nxt[:, :-1] |= out[:, 1:]
        out = nxt
    return out


def box_blur_2d(arr: np.ndarray, r: int = 2) -> np.ndarray:
    out = arr.astype(np.float32)
    for _ in range(2):
        pad = np.pad(out, ((0, 0), (r, r)), mode="edge")
        csum = np.cumsum(pad, axis=1)
        out = (csum[:, 2 * r:] - np.pad(csum[:, :-2 * r - 1], ((0, 0), (1, 0)))) / (2 * r + 1)
        pad = np.pad(out, ((r, r), (0, 0)), mode="edge")
        csum = np.cumsum(pad, axis=0)
        out = (csum[2 * r:, :] - np.pad(csum[:-2 * r - 1, :], ((1, 0), (0, 0)))) / (2 * r + 1)
    return out


def is_floor_shadow(f_rgb: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
    signed = bg_rgb - f_rgb
    return (
        (signed[:, :, 0] > 8) & (signed[:, :, 1] > 8) & (signed[:, :, 2] > 8)
        & (np.abs(signed[:, :, 0] - signed[:, :, 1]) < 32)
        & (np.abs(signed[:, :, 1] - signed[:, :, 2]) < 32)
        & (f_rgb.mean(axis=2) > 40)
    )


def exact_pose_for_frame(fi: int) -> str:
    if fi <= 200: return "right"
    if fi <= 204: return "front"
    if fi <= 208: return "left"
    if fi <= 212: return "back"
    if fi <= 216: return "right"
    if fi <= 220: return "front"
    if fi <= 224: return "left"
    if fi <= 228: return "back"
    if fi <= 232: return "right"
    if fi <= 236: return "front"
    if fi <= 240: return "left"
    if fi <= 244: return "back"
    if fi <= 248: return "right"
    if fi <= 253: return "front"
    if fi <= 257: return "left"
    if fi <= 260: return "back"
    return "right"


def alpha_blend(canvas: np.ndarray, sp: np.ndarray, dx: int, dy: int) -> None:
    sh, sw, _ = sp.shape
    x0, y0 = max(0, dx), max(0, dy)
    x1, y1 = min(W, dx + sw), min(H, dy + sh)
    if x1 <= x0 or y1 <= y0:
        return
    p = sp[y0 - dy:y1 - dy, x0 - dx:x1 - dx].astype(np.float32)
    a = p[:, :, 3:4] / 255.0
    dst = canvas[y0:y1, x0:x1].astype(np.float32)
    canvas[y0:y1, x0:x1] = np.clip(np.round(p[:, :, :3] * a + dst * (1.0 - a)), 0, 255).astype(np.uint8)


def draw_floor_shadow(canvas: np.ndarray, cx: float, cy: float, rx: float, ry: float, strength: float = 0.34) -> None:
    x0 = max(0, int(np.floor(cx - rx - 4)))
    x1 = min(W, int(np.ceil(cx + rx + 4)))
    y0 = max(0, int(np.floor(cy - ry - 4)))
    y1 = min(H, int(np.ceil(cy + ry + 4)))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d2 = ((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2
    a = np.clip((1.05 - np.sqrt(d2)) * 4.0, 0.0, 1.0) * strength
    dst = canvas[y0:y1, x0:x1].astype(np.float32)
    sc = np.array([25.0, 35.0, 50.0], dtype=np.float32)[None, None, :]
    canvas[y0:y1, x0:x1] = np.clip(np.round(dst * (1.0 - a[:, :, None]) + sc * a[:, :, None]), 0, 255).astype(np.uint8)


def build_clean_head_assets():
    # 1. Clean main_head (remove tiny white collar slivers on bottom left/right!)
    mp = load_png(OUT_DIR / "main_person.png", "rgba")
    mh = mp[:205, 275:442].copy()
    r, g, b = mh[:, :, 0].astype(np.int16), mh[:, :, 1].astype(np.int16), mh[:, :, 2].astype(np.int16)
    yy, xx = np.indices((mh.shape[0], mh.shape[1]))
    jaw = (((xx - 83.0) / 70.0) ** 2 + ((yy - 108.0) / 86.0) ** 2) <= 1.0
    is_collar = (yy > 152) & (r > 180) & (g > 175) & (b > 170) & (np.abs(r - b) < 35)
    mh[:, :, 3] = np.where((mh[:, :, 3] > 20) & ((yy < 125) | jaw) & (~is_collar), mh[:, :, 3], 0)
    mh[:, :, 3] = np.where(keep_largest_component(mh[:, :, 3] > 20), mh[:, :, 3], 0)
    ys, xs = np.where(mh[:, :, 3] > 20)
    mh = mh[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    save_png(mh, OUT_DIR / "main_head_final.png")

    # 2. Clean bag_head (ALL TEETH 100% INTACT!)
    bp = load_png(OUT_DIR / "bag_person.png", "rgba")
    bh = bp[:255, 95:320].copy()
    r2, g2, b2 = bh[:, :, 0].astype(np.int16), bh[:, :, 1].astype(np.int16), bh[:, :, 2].astype(np.int16)
    yy2, xx2 = np.indices((bh.shape[0], bh.shape[1]))
    b_jaw = (((xx2 - 111.0) / 86.0) ** 2 + ((yy2 - 140.0) / 106.0) ** 2) <= 1.0
    b_sat = np.maximum(np.maximum(r2, g2), b2) - np.minimum(np.minimum(r2, g2), b2)
    # Only drop hoodie fabric OUTSIDE the mouth/face interior (yy > 228 or far sides!)
    is_hoodie = ((yy2 > 226) & (b_sat < 28)) | ((yy2 > 195) & ((xx2 < 52) | (xx2 > 172)) & (b_sat < 28))
    bh[:, :, 3] = np.where((bh[:, :, 3] > 20) & ((yy2 < 165) | b_jaw) & (~is_hoodie), bh[:, :, 3], 0)
    bh[:, :, 3] = np.where(keep_largest_component(bh[:, :, 3] > 20), bh[:, :, 3], 0)
    ys2, xs2 = np.where(bh[:, :, 3] > 20)
    bh = bh[ys2.min():ys2.max() + 1, xs2.min():xs2.max() + 1]
    save_png(bh, OUT_DIR / "bag_head_final.png")

    # Rotate 90° COUNTER-clockwise (k=+1): curly hair trails LEFT, chin/neck points RIGHT toward the puller's hand (parallel to ground!)
    bh_right = np.rot90(bh, k=1).copy()   # for right-facing pose (dragged behind on LEFT)
    bh_left = np.rot90(bh, k=-1).copy()   # for left-facing pose (dragged behind on RIGHT)
    save_png(bh_right, OUT_DIR / "bag_head_horiz_right.png")
    save_png(bh_left, OUT_DIR / "bag_head_horiz_left.png")

    # 3. Clean Santa hat
    hat = load_png(OUT_DIR / "santa_hat_clean.png", "rgba")

    # 4. Build back-of-head silhouette (matching main_head hair color & shape cleanly when Nero faces BACK!)
    bh_back = np.zeros_like(mh)
    hy, hx = mh.shape[:2]
    yy3, xx3 = np.indices((hy, hx))
    # Slightly softer natural rounded back-of-head silhouette (no tall black egg!)
    back_shape = (((xx3 - hx / 2.0) / (hx * 0.42)) ** 2 + ((yy3 - hy * 0.50) / (hy * 0.39)) ** 2) <= 1.0
    ears = (
        ((((xx3 - hx * 0.08) / (hx * 0.08)) ** 2 + ((yy3 - hy * 0.58) / (hy * 0.13)) ** 2) <= 1.0)
        | ((((xx3 - hx * 0.92) / (hx * 0.08)) ** 2 + ((yy3 - hy * 0.58) / (hy * 0.13)) ** 2) <= 1.0)
    )
    bh_back[back_shape, 0] = 28; bh_back[back_shape, 1] = 30; bh_back[back_shape, 2] = 36; bh_back[back_shape, 3] = 255
    hl = back_shape & (yy3 > hy * 0.25) & (yy3 < hy * 0.40)
    bh_back[hl, 0] = 48; bh_back[hl, 1] = 52; bh_back[hl, 2] = 62
    ear_only = ears & (~back_shape)
    bh_back[ear_only, 0] = 216; bh_back[ear_only, 1] = 166; bh_back[ear_only, 2] = 136; bh_back[ear_only, 3] = 255

    # Snugger, well-proportioned main tough-guy head & Santa hat!
    mh_w = 98
    mh_h = int(round(mh.shape[0] * mh_w / mh.shape[1]))
    mh_r = resize_rgba(mh, mh_w, mh_h)
    mh_l = mh_r[:, ::-1, :].copy()
    back_r = resize_rgba(bh_back, mh_w, mh_h)

    hat_w = 138
    hat_h = int(round(hat.shape[0] * hat_w / hat.shape[1]))
    hat_r = resize_rgba(hat, hat_w, hat_h)
    hat_l = hat_r[:, ::-1, :].copy()

    # SMALLER horizontal smiling head nestled snugly INSIDE Nero's original white gift sack!
    bw = 82
    bh_dim = int(round(bh_right.shape[0] * bw / bh_right.shape[1]))
    bag_r = resize_rgba(bh_right, bw, bh_dim)
    bag_l = resize_rgba(bh_left, bw, bh_dim)

    return {
        "mh_r": mh_r, "mh_l": mh_l, "back_r": back_r,
        "hat_r": hat_r, "hat_l": hat_l,
        "bag_r": bag_r, "bag_l": bag_l,
    }


def main():
    assets = build_clean_head_assets()
    meta = json.loads((WORK / "track_meta.json").read_text(encoding="utf-8"))
    slope, intercept, pad_left = meta["slope"], meta["intercept"], meta["pad_left"]
    alphas = {int(k): float(v) for k, v in meta["alphas"].items()}

    data = np.fromfile(WORK / "frames_rgb24.raw", dtype=np.uint8)
    n = data.size // (H * W * 3)
    frames = data.reshape((n, H, W, 3))
    pano = load_png(WORK / "hallway_pano_clean.png", "rgb24").astype(np.float32)

    a138 = alphas[138]
    bg138 = sample_pano(pano, slope * (138 - 200) + intercept, pad_left)
    ext_resid = np.clip((frames[138].astype(np.float32) - a138 * bg138) / max(1.0 - a138, 1e-3), 0.0, 255.0)

    OFF_FROM_X0 = {"right": 114.4, "front": 90.7, "left": 95.7, "back": 83.0}
    OFF_FROM_X1 = {"right": -94.6, "front": -80.3, "left": -113.3, "back": -79.0}
    POSE_DY = {"right": 0.0, "front": 0.0, "left": 4.0, "back": -2.0}
    GROUND_Y = 493.0
    GROUND_HAT_Y0 = 264.0

    raw_box, track_cx, track_fy = {}, {}, {}

    hat_x1_list = {}
    for fi in range(140, 158):
        f = frames[fi].astype(np.int16)
        hat = (f[260:335, :160, 0] > 180) & (f[260:335, :160, 1] < 65) & (f[260:335, :160, 2] < 65)
        _, hx = np.where(hat)
        if hx.size > 0:
            hat_x1_list[fi] = int(hx.max())
    for fi in range(140, 157):
        track_cx[fi] = (hat_x1_list[fi] - 75.6) if fi >= 147 else ((hat_x1_list[147] - 75.6) + (fi - 147) * 4.8)
        track_fy[fi] = GROUND_Y

    for fi in range(157, 311):
        pose = exact_pose_for_frame(fi)
        bg = sample_pano(pano, slope * (fi - 200) + intercept, pad_left)
        f = frames[fi].astype(np.float32)
        fg = (np.abs(f - bg).max(axis=2) > 42) & (~is_floor_shadow(f, bg))
        fg[:215, :] = False; fg[508:, :] = False
        ys, xs = np.where(fg)
        if ys.size < 80: continue
        good_cols = np.where(fg.sum(axis=0) >= 3)[0]
        mx = int(np.median(xs))
        good_cols = good_cols[np.abs(good_cols - mx) < 160]
        x0, x1 = int(good_cols.min()), int(good_cols.max())
        sub_ys, _ = np.where(fg[:, x0:x1 + 1])
        raw_box[fi] = (x0, int(sub_ys.min()), x1, int(sub_ys.max()))
        if x0 <= 2 and x1 < W - 3:
            cx = x1 + OFF_FROM_X1[pose]
        elif x1 >= W - 3 and x0 > 2:
            cx = x0 + OFF_FROM_X0[pose]
        else:
            cx = 0.5 * ((x0 + OFF_FROM_X0[pose]) + (x1 + OFF_FROM_X1[pose]))
        track_cx[fi] = cx
        if 261 <= fi <= 301:
            hat = fg & (f[:, :, 0] > 180) & (f[:, :, 1] < 65) & (f[:, :, 2] < 65)
            hat[325:, :] = False
            hys, _ = np.where(hat)
            hy0 = int(hys.min()) if hys.size > 20 else int(sub_ys.min())
            track_fy[fi] = GROUND_Y - max(0.0, GROUND_HAT_Y0 - hy0)
        elif 302 <= fi <= 310:
            track_fy[fi] = GROUND_Y
        else:
            track_fy[fi] = GROUND_Y + POSE_DY[pose]

    sack_ground = []
    for fi in [261, 262, 263, 302, 303]:
        x0 = raw_box[fi][0]
        f = frames[fi].astype(np.float32)
        sack = (f[:, x0:min(W, x0 + 95), 0] > 225) & (f[:, x0:min(W, x0 + 95), 1] > 225) & (f[:, x0:min(W, x0 + 95), 2] > 225)
        sack[:390, :] = False; sack[505:, :] = False
        ys_s, _ = np.where(sack)
        if ys_s.size > 30: sack_ground.append(int(ys_s.max()))
    sack_base = float(np.median(sack_ground))
    for fi in range(302, 311):
        if fi in raw_box:
            x0 = raw_box[fi][0]
            f = frames[fi].astype(np.float32)
            sack = (f[:, x0:min(W, x0 + 95), 0] > 225) & (f[:, x0:min(W, x0 + 95), 1] > 225) & (f[:, x0:min(W, x0 + 95), 2] > 225)
            sack[:390, :] = False; sack[505:, :] = False
            ys_s, _ = np.where(sack)
            if ys_s.size > 30:
                hop_h = max(0.0, sack_base - int(ys_s.max()))
                track_fy[fi] = GROUND_Y - (0.0 if hop_h < 3.0 else hop_h)

    for fi in range(139, 120, -1):
        track_cx[fi] = track_cx[140] + (fi - 140) * 4.8
        track_fy[fi] = GROUND_Y
    exit_vx = (track_cx[310] - track_cx[304]) / 6.0
    for fi in range(311, 332):
        track_cx[fi] = track_cx[310] + (fi - 310) * exit_vx
        track_fy[fi] = GROUND_Y

    # Render: KEEP Nero's authentic spinning red Santa body (y >= body_top),
    # erase ONLY Nero's head/hair (above collar) + Nero's white gift sack!
    # Composite: horizontal smiling real head (replacing sack) + tough-guy real head + Santa hat!
    mh_r, mh_l, back_r = assets["mh_r"], assets["mh_l"], assets["back_r"]
    hat_r, hat_l = assets["hat_r"], assets["hat_l"]
    bag_r, bag_l = assets["bag_r"], assets["bag_l"]

    diag_frames = [152, 180, 201, 205, 209, 213, 268, 298]
    diag_rows = []

    temp_mp4 = RWORK / "real_heads_only.mp4"
    enc = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
            "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
            str(temp_mp4),
        ],
        stdin=subprocess.PIPE,
    )

    for fi in range(n):
        orig = frames[fi]
        out = orig.copy()
        if fi in track_cx and 139 <= fi <= 315:
            pose = exact_pose_for_frame(fi)
            cx = track_cx[fi]
            fy = track_fy[fi]
            hop_h = max(0.0, GROUND_Y - fy)
            collar_y = int(round(fy - 86.0))  # right where Nero's red capelet collar sits above ground!

            # Clean background plate at frame fi
            bg_hall = sample_pano(pano, slope * (fi - 200) + intercept, pad_left)
            a = alphas.get(fi, 1.0)
            clean_bg = np.clip((1.0 - a) * ext_resid + a * bg_hall, 0.0, 255.0) if (fi <= 154 and a < 0.992) else bg_hall

            # Build erase mask: erase ONLY Nero's HEAD (above collar_y + 8) — KEEP Nero's white gift sack & floor shadow 100% intact!
            erase = np.zeros((H, W), dtype=bool)
            hx0 = 0 if fi <= 158 else max(0, int(round(cx - 108)))
            hx1 = min(W, int(round(cx + 108)))
            hy0 = max(0, int(round(fy - 255)))
            hy1 = min(H, int(round(collar_y + 8)))
            erase[hy0:hy1, hx0:hx1] = True
            f_fl = orig.astype(np.float32)
            diff_bg = np.abs(f_fl - clean_bg).max(axis=2)
            erase &= (diff_bg > 18)
            # On f152, ensure the tiny stray red corner of Nero's sleeve/bow near x=0..18 isn't orphaned above collar
            if 140 <= fi <= 155:
                erase[hy0:hy1, :min(W, 25)] |= (orig[hy0:hy1, :min(W, 25), 0].astype(np.int16) - orig[hy0:hy1, :min(W, 25), 1].astype(np.int16) > 80)
            # Protect orange music note on f148..154!
            if 148 <= fi <= 154:
                is_note = (orig[:, :, 0] > 160) & (orig[:, :, 1] > 50) & (orig[:, :, 1] < 170) & (orig[:, :, 2] < 110)
                nz = np.zeros((H, W), dtype=bool); nz[220:298, 52:125] = True
                erase &= ~(is_note & nz)

            alpha_m = box_blur_2d(dilate_bool(erase, 4).astype(np.float32), r=2)[:, :, None]
            out = np.clip(np.round(f_fl * (1.0 - alpha_m) + clean_bg * alpha_m), 0, 255).astype(np.uint8)

            # Nestle the smaller horizontal smiling real head snugly INSIDE Nero's ORIGINAL white gift sack!
            if pose == "right":
                bag_sp = bag_r
                bx = int(round(cx - 72 - bag_sp.shape[1] * 0.5))
                by = int(round(fy - 36 - bag_sp.shape[0] * 0.5))
            elif pose == "front":
                bag_sp = bag_r
                bx = int(round(cx - 52 - bag_sp.shape[1] * 0.5))
                by = int(round(fy - 45 - bag_sp.shape[0] * 0.5))
            elif pose == "left":
                bag_sp = bag_l
                bx = int(round(cx + 72 - bag_sp.shape[1] * 0.5))
                by = int(round(fy - 36 - bag_sp.shape[0] * 0.5))
            else:  # back
                bag_sp = bag_l
                bx = int(round(cx + 48 - bag_sp.shape[1] * 0.5))
                by = int(round(fy - 43 - bag_sp.shape[0] * 0.5))
            alpha_blend(out, bag_sp, bx, by)

            # Composite real tough-guy head (+ raised Santa hat showing fierce eyebrows!)
            # Classic Bilibili 鬼畜: even when the body turns to the BACK, his stoic real face keeps STARING at the viewer!
            if pose == "back":
                hd_sp, ht_sp = mh_r, hat_r
                hx = int(round(cx - hd_sp.shape[1] * 0.5))
                htx = int(round(cx - ht_sp.shape[1] * 0.44))
            elif pose == "left":
                hd_sp, ht_sp = mh_l, hat_l
                hx = int(round(cx - hd_sp.shape[1] * 0.52))
                htx = int(round(cx - ht_sp.shape[1] * 0.58))
            elif pose == "front":
                hd_sp, ht_sp = mh_r, hat_r
                hx = int(round(cx - hd_sp.shape[1] * 0.5))
                htx = int(round(cx - ht_sp.shape[1] * 0.44))
            else:  # right
                hd_sp, ht_sp = mh_r, hat_r
                hx = int(round(cx - hd_sp.shape[1] * 0.48))
                htx = int(round(cx - ht_sp.shape[1] * 0.42))

            hy = int(round(collar_y - hd_sp.shape[0] + 24))
            hty = int(round(hy - ht_sp.shape[0] * 0.58))
            alpha_blend(out, hd_sp, hx, hy)
            alpha_blend(out, ht_sp, htx, hty)

            # Re-stamp clean floating orange music note on f145..151 if visible ahead of hat
            if 145 <= fi <= 151:
                is_note = (orig[:, :, 0] > 180) & (orig[:, :, 1] > 60) & (orig[:, :, 1] < 165) & (orig[:, :, 2] < 100)
                nz = np.zeros((H, W), dtype=bool); nz[220:296, 56:122] = True
                out[is_note & nz] = orig[is_note & nz]

        enc.stdin.write(out.tobytes())

        if fi in diag_frames:
            cxd = int(round(track_cx[fi])) if fi in track_cx else 150
            sx0 = max(0, min(W - 380, cxd - 190))
            diag_rows.append(np.concatenate([orig[200:540, sx0:sx0 + 380], out[200:540, sx0:sx0 + 380]], axis=1))

    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("720p encode failed")

    save_png(np.concatenate(diag_rows, axis=0), RWORK / "verify_real_heads.png")

    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(temp_mp4), "-i", str(ORIG_VIDEO),
         "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", "-shortest", str(OUT_720)],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(OUT_720),
         "-vf", "scale=640:360:flags=bilinear", "-c:v", "libx264", "-preset", "slow", "-crf", "24",
         "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(OUT_360)],
        check=True,
    )
    for p in (OUT_720, OUT_360):
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "null", "-"], check=True)
        print(f"Verified OK: {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
