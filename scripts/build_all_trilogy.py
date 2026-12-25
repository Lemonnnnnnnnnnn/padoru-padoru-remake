import json
import subprocess
from pathlib import Path
import numpy as np

WORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\video_work")
TWORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\trilogy_work")
TWORK.mkdir(parents=True, exist_ok=True)

OUT_ROOT = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili")
ORIG_VIDEO = OUT_ROOT / "Padoru Padoru !原版.mp4"

WHALE_DIR = OUT_ROOT / "whale_padoru_sprites"
CAT_DIR = OUT_ROOT / "purple_cat_padoru_sprites"
REAL_DIR = OUT_ROOT / "real_padoru_stickers"
ORANGE_DIR = OUT_ROOT / "orange_xqc_sprites"

OUT_S1_720 = OUT_ROOT / "Padoru Padoru_紫蓝双人版.mp4"
OUT_S1_360 = OUT_ROOT / "Padoru Padoru_紫蓝双人版_低分辨率360p.mp4"
OUT_S2_720 = OUT_ROOT / "Padoru Padoru_真人换头反转版.mp4"
OUT_S2_360 = OUT_ROOT / "Padoru Padoru_真人换头反转版_低分辨率360p.mp4"
OUT_S3_720 = OUT_ROOT / "Padoru Padoru_橙女xQc反转版.mp4"
OUT_S3_360 = OUT_ROOT / "Padoru Padoru_橙女xQc反转版_低分辨率360p.mp4"
OUT_ALL_720 = OUT_ROOT / "Padoru Padoru_全明星三段合集.mp4"
OUT_ALL_360 = OUT_ROOT / "Padoru Padoru_全明星三段合集_低分辨率360p.mp4"

H, W = 720, 1280
SR = 44100
LEAD_TRIM = 36   # 1.20s dead leading silence in original audio
GAP_FRAMES = 60  # 2.00s empty hallway + silence between passes and between segments
TAIL_PAD = 15    # 0.50s calm empty hallway outro at end of each standalone/medley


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
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-i", "-", "-frames:v", "1", str(path)],
        input=arr.tobytes(), check=True,
    )


def resize_rgba(img: np.ndarray, nw: int, nh: int) -> np.ndarray:
    h, w, _ = img.shape
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-i", "-",
         "-vf", f"scale={nw}:{nh}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgba", "-"],
        input=img.tobytes(),
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape((nh, nw, 4)).copy()


def sample_pano(pano: np.ndarray, x_offset: float, pad_left: int) -> np.ndarray:
    pw = pano.shape[1]
    xs = np.arange(W, dtype=np.float32) + pad_left + x_offset
    xs_c = np.clip(xs, 0.0, pw - 1.0001)
    x0 = np.floor(xs_c).astype(np.int32)
    f = (xs_c - x0)[None, :, None]
    return pano[:, x0, :].astype(np.float32) * (1.0 - f) + pano[:, x0 + 1, :].astype(np.float32) * f


def dilate_bool(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(r):
        nxt = out.copy()
        nxt[1:, :] |= out[:-1, :]; nxt[:-1, :] |= out[1:, :]
        nxt[:, 1:] |= out[:, :-1]; nxt[:, :-1] |= out[:, 1:]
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


def calibrate_chibi(sprite_dir: Path, prefix: str, mode: str) -> dict:
    raw = {p: load_png(sprite_dir / f"{prefix}_{p}.png", "rgba") for p in ["right", "front", "left", "back"]}
    metrics = {}
    for pose, arr in raw.items():
        alpha = arr[:, :, 3] > 128
        ys, xs = np.where(alpha)
        y0, y1 = int(ys.min()), int(ys.max())
        h_s = y1 - y0
        r, g, b = arr[:, :, 0].astype(np.int16), arr[:, :, 1].astype(np.int16), arr[:, :, 2].astype(np.int16)
        if pose != "back":
            if mode == "orange":
                skin = alpha & (r > 235) & (g > 210) & (g < 252) & (b > 185) & (b < 245) & ((r - b) > 12) & ((r - b) < 70)
            else:
                skin = alpha & (r > 225) & (g > 180) & (g < 238) & (b > 155) & (b < 225) & ((r - b) > 18) & ((r - b) < 85)
            skin[:int(y0 + 0.35 * h_s), :] = False
            skin[int(y0 + 0.72 * h_s):, :] = False
            _, sxs = np.where(skin)
            mx = np.median(sxs)
            head_cx = float(np.mean(sxs[np.abs(sxs - mx) < 160]))
        else:
            red_bow = alpha & (r > 185) & (g < 85) & (b < 85)
            red_bow[:int(y0 + 0.38 * h_s), :] = False
            red_bow[int(y0 + 0.75 * h_s):, :] = False
            _, bxs = np.where(red_bow)
            head_cx = float(np.median(bxs))

        boot_zone = alpha.copy()
        boot_zone[:, :max(0, int(head_cx - 130))] = False
        boot_zone[:, min(arr.shape[1], int(head_cx + 130)):] = False
        dark_boot = boot_zone & (r < 110) & (g < 100) & (b < 130)
        dark_boot[:int(y0 + 0.80 * h_s), :] = False
        bys, _ = np.where(dark_boot)
        boot_y = int(bys.max())
        red_hat = alpha & (r > 180) & (g < 80) & (b < 80)
        red_hat[int(y0 + 0.45 * h_s):, :] = False
        hys, _ = np.where(red_hat)
        hat_y0 = int(hys.min())
        metrics[pose] = {"head_cx": head_cx, "hat_y0": hat_y0, "boot_y": boot_y, "htb": boot_y - hat_y0}

    scale = 248.0 / np.mean([m["htb"] for m in metrics.values()])
    return {
        pose: {
            "rgba": resize_rgba(arr, int(round(arr.shape[1] * scale)), int(round(arr.shape[0] * scale))),
            "head_cx": metrics[pose]["head_cx"] * scale,
            "boot_y": metrics[pose]["boot_y"] * scale,
            "w": int(round(arr.shape[1] * scale)),
        }
        for pose, arr in raw.items()
    }


def make_audio(n_passes: int, first_has_lead: bool, gap_frames: int, tail_frames: int, out_path: Path) -> None:
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(ORIG_VIDEO), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    )
    orig_a = np.frombuffer(raw, dtype=np.float32).reshape((-1, 2)).copy()
    n_full = int(round((340.0 / 30.0) * SR))
    lead_n = int(round((LEAD_TRIM / 30.0) * SR))
    gap_n = int(round((gap_frames / 30.0) * SR))

    def fade_end(seg: np.ndarray, fade_sec: float = 0.28) -> np.ndarray:
        out = seg.copy()
        fn = min(out.shape[0], int(round(fade_sec * SR)))
        win = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fn, dtype=np.float32)))
        out[-fn:] *= win[:, None]
        return out

    parts = []
    for i in range(n_passes):
        st = 0 if (i == 0 and first_has_lead) else lead_n
        parts.append(fade_end(orig_a[st:n_full], 0.28))
        if i < n_passes - 1 and gap_n > 0:
            parts.append(np.zeros((gap_n, 2), dtype=np.float32))
    if tail_frames > 0:
        parts.append(np.zeros((int(round((tail_frames / 30.0) * SR)), 2), dtype=np.float32))
    audio = np.concatenate(parts, axis=0)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
         "-c:a", "aac", "-b:a", "192k", str(out_path)],
        input=audio.tobytes(), check=True,
    )


def open_enc(path: Path) -> subprocess.Popen:
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
         "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", str(path)],
        stdin=subprocess.PIPE,
    )


def mux_and_make_360(v_only: Path, a_path: Path, out720: Path, out360: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(v_only), "-i", str(a_path),
         "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", str(out720)],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(out720),
         "-vf", "scale=640:360:flags=bilinear", "-c:v", "libx264", "-preset", "slow", "-crf", "24",
         "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(out360)],
        check=True,
    )
    for p in (out720, out360):
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "null", "-"], check=True)
        print(f"Verified OK: {p.name} ({p.stat().st_size} bytes)")


def main():
    # Load all sprites
    whale_sp = calibrate_chibi(WHALE_DIR, "whale_padoru", "normal")
    cat_sp = calibrate_chibi(CAT_DIR, "purple_cat_padoru", "normal")
    orange_sp = calibrate_chibi(ORANGE_DIR, "orange_girl", "orange")

    # Real tough-guy heads + Santa hat + horizontal smiling head (Segment 2)
    mh = load_png(REAL_DIR / "main_head_final.png", "rgba")
    bh_r = load_png(REAL_DIR / "bag_head_horiz_right.png", "rgba")
    bh_l = load_png(REAL_DIR / "bag_head_horiz_left.png", "rgba")
    hat = load_png(REAL_DIR / "santa_hat_clean.png", "rgba")
    mh_r = resize_rgba(mh, 98, int(round(mh.shape[0] * 98 / mh.shape[1])))
    mh_l = mh_r[:, ::-1, :].copy()
    hat_r = resize_rgba(hat, 138, int(round(hat.shape[0] * 138 / hat.shape[1])))
    hat_l = hat_r[:, ::-1, :].copy()
    bag_r = resize_rgba(bh_r, 82, int(round(bh_r.shape[0] * 82 / bh_r.shape[1])))
    bag_l = resize_rgba(bh_l, 82, int(round(bh_l.shape[0] * 82 / bh_l.shape[1])))

    # ENLARGED front-facing xQc horizontal sticker (Segment 3: 92px -> 128px!)
    xqc = load_png(ORANGE_DIR / "xqc_head.png", "rgba")
    xq_sl = np.rot90(xqc, k=1).copy()
    xq_sr = np.rot90(xqc, k=-1).copy()
    xq_bw = 128
    xq_l = resize_rgba(xq_sl, xq_bw, int(round(xq_sl.shape[0] * xq_bw / xq_sl.shape[1])))
    xq_r = resize_rgba(xq_sr, xq_bw, int(round(xq_sr.shape[0] * xq_bw / xq_sr.shape[1])))
    print(f"Enlarged xQc horizontal sticker: {xq_l.shape[1]}x{xq_l.shape[0]}")

    # Load video frames + tracking metadata
    meta = json.loads((WORK / "track_meta.json").read_text(encoding="utf-8"))
    slope, intercept, pad_left = meta["slope"], meta["intercept"], meta["pad_left"]
    alphas = {int(k): float(v) for k, v in meta["alphas"].items()}
    frames = np.fromfile(WORK / "frames_rgb24.raw", dtype=np.uint8).reshape((-1, H, W, 3))
    n = frames.shape[0]
    pano = load_png(WORK / "hallway_pano_clean.png", "rgb24").astype(np.float32)
    a138 = alphas[138]
    bg138 = sample_pano(pano, slope * (138 - 200) + intercept, pad_left)
    ext_resid = np.clip((frames[138].astype(np.float32) - a138 * bg138) / max(1.0 - a138, 1e-3), 0.0, 255.0)

    OFF_FROM_X0 = {"right": 114.4, "front": 90.7, "left": 95.7, "back": 83.0}
    OFF_FROM_X1 = {"right": -94.6, "front": -80.3, "left": -113.3, "back": -79.0}
    POSE_DY = {"right": 0.0, "front": 0.0, "left": 4.0, "back": -2.0}
    GROUND_Y = 493.0
    GROUND_HAT_Y0 = 264.0
    MIRROR_POSE = {"right": "left", "left": "right", "front": "front", "back": "back"}

    raw_box, track_cx, track_fy = {}, {}, {}
    hat_x1_list = {}
    for fi in range(140, 158):
        f = frames[fi].astype(np.int16)
        _, hx = np.where((f[260:335, :160, 0] > 180) & (f[260:335, :160, 1] < 65) & (f[260:335, :160, 2] < 65))
        if hx.size > 0: hat_x1_list[fi] = int(hx.max())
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
        good_cols = good_cols[np.abs(good_cols - int(np.median(xs))) < 160]
        x0, x1 = int(good_cols.min()), int(good_cols.max())
        sub_ys, _ = np.where(fg[:, x0:x1 + 1])
        raw_box[fi] = (x0, int(sub_ys.min()), x1, int(sub_ys.max()))
        track_cx[fi] = (x1 + OFF_FROM_X1[pose]) if (x0 <= 2 and x1 < W - 3) else ((x0 + OFF_FROM_X0[pose]) if (x1 >= W - 3 and x0 > 2) else 0.5 * ((x0 + OFF_FROM_X0[pose]) + (x1 + OFF_FROM_X1[pose])))
        if 261 <= fi <= 301:
            hat_m = fg & (f[:, :, 0] > 180) & (f[:, :, 1] < 65) & (f[:, :, 2] < 65); hat_m[325:, :] = False
            hys, _ = np.where(hat_m)
            track_fy[fi] = GROUND_Y - max(0.0, GROUND_HAT_Y0 - (int(hys.min()) if hys.size > 20 else int(sub_ys.min())))
        else:
            track_fy[fi] = GROUND_Y + (0.0 if fi >= 302 else POSE_DY[pose])

    sack_ground = []
    for fi in [261, 262, 263, 302, 303]:
        x0 = raw_box[fi][0]; f = frames[fi].astype(np.float32)
        sack = (f[:, x0:min(W, x0 + 95), 0] > 225) & (f[:, x0:min(W, x0 + 95), 1] > 225) & (f[:, x0:min(W, x0 + 95), 2] > 225)
        sack[:390, :] = False; sack[505:, :] = False
        ys_s, _ = np.where(sack)
        if ys_s.size > 30: sack_ground.append(int(ys_s.max()))
    sack_base = float(np.median(sack_ground))
    for fi in range(302, 311):
        if fi in raw_box:
            x0 = raw_box[fi][0]; f = frames[fi].astype(np.float32)
            sack = (f[:, x0:min(W, x0 + 95), 0] > 225) & (f[:, x0:min(W, x0 + 95), 1] > 225) & (f[:, x0:min(W, x0 + 95), 2] > 225)
            sack[:390, :] = False; sack[505:, :] = False
            ys_s, _ = np.where(sack)
            if ys_s.size > 30:
                hh = max(0.0, sack_base - int(ys_s.max()))
                track_fy[fi] = GROUND_Y - (0.0 if hh < 3.0 else hh)
    for fi in range(139, 120, -1):
        track_cx[fi] = track_cx[140] + (fi - 140) * 4.8; track_fy[fi] = GROUND_Y
    exit_vx = (track_cx[310] - track_cx[304]) / 6.0
    for fi in range(311, 332):
        track_cx[fi] = track_cx[310] + (fi - 310) * exit_vx; track_fy[fi] = GROUND_Y

    PAN_MIN = -11.5                           # pano x0=28.5 (zero clamped edge pixels)
    PAN_MAX = slope * (339 - 200) + intercept # +44.2564 (exact end position of frames[339])

    def pan_offset_for_frame(fi: int, reverse: bool) -> float:
        t = float(np.clip((fi - 140) / (339.0 - 140.0), 0.0, 1.0))
        return (PAN_MAX + (PAN_MIN - PAN_MAX) * t) if reverse else (PAN_MIN + (PAN_MAX - PAN_MIN) * t)

    def make_pan_bg(off: float) -> np.ndarray:
        return np.clip(np.round(sample_pano(pano, off, pad_left)), 0, 255).astype(np.uint8)

    bg_min = make_pan_bg(PAN_MIN)
    bg_max = make_pan_bg(PAN_MAX)
    print(f"Hallway pan range: [{PAN_MIN:.2f}, {PAN_MAX:.2f}] (travel={PAN_MAX - PAN_MIN:.2f}px, speed={(PAN_MAX - PAN_MIN)/199.0:.3f} px/f)")

    # Helpers to render one pass cleanly!
    def draw_chibi(out: np.ndarray, sp_set: dict, pose: str, cx: float, fy: float, with_xqc: bool = False) -> None:
        hop_h = max(0.0, GROUND_Y - fy)
        sp = sp_set[pose]
        dx = int(round(cx - sp["head_cx"]))
        dy = int(round(fy - sp["boot_y"]))
        if dx + sp["w"] < 0 or dx >= W:
            return
        sh_scale = max(0.72, 1.0 - hop_h / 160.0)
        sh_strength = max(0.18, 0.34 - hop_h / 240.0)
        sh_cx = cx - 22.0 if pose == "right" else (cx + 22.0 if pose == "left" else (cx - 10.0 if pose == "front" else cx + 10.0))
        sh_rx = (88.0 if pose in ("right", "left") else 82.0) * sh_scale
        draw_floor_shadow(out, sh_cx, GROUND_Y + 1.0, sh_rx, 13.0 * sh_scale, sh_strength)
        alpha_blend(out, sp["rgba"], dx, dy)
        if with_xqc:
            if pose == "right":
                xq, xx_c, yy_c = xq_l, cx - 80, fy - 48
            elif pose == "left":
                xq, xx_c, yy_c = xq_r, cx + 80, fy - 48
            elif pose == "front":
                xq, xx_c, yy_c = xq_l, cx - 60, fy - 56
            else:
                xq, xx_c, yy_c = xq_r, cx + 56, fy - 54
            alpha_blend(out, xq, int(round(xx_c - xq.shape[1] * 0.5)), int(round(yy_c - xq.shape[0] * 0.5)))

    def pass_chibi_intro(fi: int, sp_set: dict) -> np.ndarray:
        """Used ONLY for the very first pass (Pass 1A: Purple Catgirl L->R) keeping the original school fade + music note!"""
        orig = frames[fi]
        out = orig.copy()
        if 139 <= fi <= 312:
            bg_hall = sample_pano(pano, slope * (fi - 200) + intercept, pad_left)
            a = alphas.get(fi, 1.0)
            clean_bg = np.clip((1.0 - a) * ext_resid + a * bg_hall, 0.0, 255.0) if (fi <= 154 and a < 0.992) else bg_hall
            f_fl = orig.astype(np.float32)
            mask = np.abs(f_fl - clean_bg).max(axis=2) > 24.0
            mask[:215, :] = False; mask[530:, :] = False
            if fi in raw_box:
                bx0, by0, bx1, by1 = raw_box[fi]
                win = np.zeros((H, W), dtype=bool)
                win[max(215, by0 - 18):min(530, max(by1 + 28, int(GROUND_Y) + 24)), max(0, bx0 - 22):min(W, bx1 + 22)] = True
                mask &= win
            elif fi <= 156:
                win = np.zeros((H, W), dtype=bool); win[250:515, :min(W, max(12, int((fi - 139) * 6.0 + 18)))] = True
                mask &= win
            else:
                win = np.zeros((H, W), dtype=bool); win[240:520, W - 40:] = True
                mask &= win
            if 148 <= fi <= 154:
                is_note = (orig[:, :, 0] > 160) & (orig[:, :, 1] > 50) & (orig[:, :, 1] < 170) & (orig[:, :, 2] < 110)
                nz = np.zeros((H, W), dtype=bool); nz[220:298, 52:125] = True
                mask &= ~(is_note & nz)
            am = box_blur_2d(dilate_bool(mask, 5).astype(np.float32), r=2)[:, :, None]
            out = np.clip(np.round(f_fl * (1.0 - am) + clean_bg * am), 0, 255).astype(np.uint8)
        if fi in track_cx:
            draw_chibi(out, sp_set, exact_pose_for_frame(fi), track_cx[fi], track_fy[fi], with_xqc=False)
            if 145 <= fi <= 151:
                is_note = (orig[:, :, 0] > 180) & (orig[:, :, 1] > 60) & (orig[:, :, 1] < 165) & (orig[:, :, 2] < 100)
                nz = np.zeros((H, W), dtype=bool); nz[220:296, 56:122] = True
                out[is_note & nz] = orig[is_note & nz]
        return out

    def pass_chibi_pure(fi: int, sp_set: dict, mirror: bool, with_xqc: bool = False) -> np.ndarray:
        out = make_pan_bg(pan_offset_for_frame(fi, reverse=mirror))
        if fi in track_cx:
            pose = exact_pose_for_frame(fi)
            if mirror:
                draw_chibi(out, sp_set, MIRROR_POSE[pose], (W - 1) - track_cx[fi], track_fy[fi], with_xqc=with_xqc)
            else:
                draw_chibi(out, sp_set, pose, track_cx[fi], track_fy[fi], with_xqc=with_xqc)
        return out

    def pass_real_body_pure(fi: int, mirror: bool, with_bag_head: bool) -> np.ndarray:
        """Composite Nero's headless body + white sack cleanly onto panning hallway (forward for L->R, reverse for R->L), add tough-guy head + Santa hat (+ optional horizontal smiling head)."""
        out = make_pan_bg(pan_offset_for_frame(fi, reverse=mirror))
        if fi < 140 or fi not in track_cx or fi > 315:
            return out
        orig = frames[fi]
        pose = exact_pose_for_frame(fi)
        cx, fy = track_cx[fi], track_fy[fi]
        collar_y = int(round(fy - 86.0))
        bg_hall = sample_pano(pano, slope * (fi - 200) + intercept, pad_left)
        a = alphas.get(fi, 1.0)
        clean_bg = np.clip((1.0 - a) * ext_resid + a * bg_hall, 0.0, 255.0) if (fi <= 154 and a < 0.992) else bg_hall
        f_fl = orig.astype(np.float32)
        fg_mask = np.abs(f_fl - clean_bg).max(axis=2) > 20.0
        fg_mask[:215, :] = False; fg_mask[525:, :] = False
        hx0 = 0 if fi <= 158 else max(0, int(round(cx - 108)))
        hx1 = min(W, int(round(cx + 108)))
        fg_mask[max(0, int(round(fy - 255))):min(H, int(round(collar_y + 8))), hx0:hx1] = False
        kw = np.zeros((H, W), dtype=bool)
        kw[max(215, collar_y - 6):min(525, int(GROUND_Y) + 22), max(0, int(round(cx - 155))):min(W, int(round(cx + 155)))] = True
        fg_mask &= kw
        ab = np.clip(box_blur_2d(dilate_bool(fg_mask, 1).astype(np.float32), r=1) * 1.1 - 0.05, 0.0, 1.0)
        body_rgb = np.clip((f_fl - (1.0 - a) * ext_resid) / max(a, 0.2), 0.0, 255.0) if (fi <= 154 and a < 0.992) else f_fl
        if mirror:
            body_rgb = body_rgb[:, ::-1, :]
            ab = ab[:, ::-1]
            mcx = (W - 1) - cx
            eff_pose = MIRROR_POSE[pose]
        else:
            mcx = cx
            eff_pose = pose
        out = np.clip(np.round(out.astype(np.float32) * (1.0 - ab[:, :, None]) + body_rgb * ab[:, :, None]), 0, 255).astype(np.uint8)

        if with_bag_head:
            if eff_pose == "right":
                bag_sp, bx, by = bag_r, int(round(mcx - 72 - bag_r.shape[1] * 0.5)), int(round(fy - 36 - bag_r.shape[0] * 0.5))
            elif eff_pose == "front":
                bag_sp, bx, by = bag_r, int(round(mcx - 52 - bag_r.shape[1] * 0.5)), int(round(fy - 45 - bag_r.shape[0] * 0.5))
            elif eff_pose == "left":
                bag_sp, bx, by = bag_l, int(round(mcx + 72 - bag_l.shape[1] * 0.5)), int(round(fy - 36 - bag_l.shape[0] * 0.5))
            else:
                bag_sp, bx, by = bag_l, int(round(mcx + 48 - bag_l.shape[1] * 0.5)), int(round(fy - 43 - bag_l.shape[0] * 0.5))
            alpha_blend(out, bag_sp, bx, by)

        # Tough-guy head (deadpan stares at camera even on back pose!)
        if eff_pose == "back":
            hd_sp, ht_sp = mh_r, hat_r
            hx, htx = int(round(mcx - hd_sp.shape[1] * 0.5)), int(round(mcx - ht_sp.shape[1] * 0.44))
        elif eff_pose == "left":
            hd_sp, ht_sp = mh_l, hat_l
            hx, htx = int(round(mcx - hd_sp.shape[1] * 0.52)), int(round(mcx - ht_sp.shape[1] * 0.58))
        elif eff_pose == "front":
            hd_sp, ht_sp = mh_r, hat_r
            hx, htx = int(round(mcx - hd_sp.shape[1] * 0.5)), int(round(mcx - ht_sp.shape[1] * 0.44))
        else:
            hd_sp, ht_sp = mh_r, hat_r
            hx, htx = int(round(mcx - hd_sp.shape[1] * 0.48)), int(round(mcx - ht_sp.shape[1] * 0.42))
        hy = int(round(collar_y - hd_sp.shape[0] + 24))
        alpha_blend(out, hd_sp, hx, hy)
        alpha_blend(out, ht_sp, htx, int(round(hy - ht_sp.shape[0] * 0.58)))
        return out

    # --- Render all 3 standalone segments (2.00s blank gap, bidirectional hallway pan, clean 0.28s fade-out, no reverb) + grand finale medley! ---
    snaps = {}

    def render_segment(name: str, out720: Path, out360: Path, first_has_lead: bool, pass_a_fn, pass_b_fn, snap_keys):
        v_only = TWORK / f"{name}_v.mp4"
        a_path = TWORK / f"{name}_a.m4a"
        enc = open_enc(v_only)
        rng_a = range(0, n) if first_has_lead else range(LEAD_TRIM, n)
        for fi in rng_a:
            fr = pass_a_fn(fi)
            enc.stdin.write(fr.tobytes())
            if fi == snap_keys[0]: snaps[f"{name}_a"] = fr.copy()
        for gi in range(GAP_FRAMES):
            if first_has_lead and gi < 12:
                # Smoothly match frames[339] to pano(PAN_MAX) at identical x_offset (diff ~1.36/255)
                t = (gi + 1) / 12.0
                gfr = np.clip(np.round(frames[n - 1].astype(np.float32) * (1.0 - t) + bg_max.astype(np.float32) * t), 0, 255).astype(np.uint8)
                enc.stdin.write(gfr.tobytes())
            else:
                enc.stdin.write(bg_max.tobytes())
        for fi in range(LEAD_TRIM, n):
            fr = pass_b_fn(fi)
            enc.stdin.write(fr.tobytes())
            if fi == snap_keys[1]: snaps[f"{name}_b"] = fr.copy()
        for _ in range(TAIL_PAD):
            enc.stdin.write(bg_min.tobytes())
        enc.stdin.close()
        if enc.wait() != 0: raise RuntimeError(f"{name} encode failed")
        make_audio(2, first_has_lead, GAP_FRAMES, TAIL_PAD, a_path)
        mux_and_make_360(v_only, a_path, out720, out360)
        return v_only

    # Segment 1: 紫猫娘 L->R (白袋) + 鲸鱼娘 R->L (白袋)
    s1_v = render_segment(
        "s1_purp_blue", OUT_S1_720, OUT_S1_360, True,
        lambda fi: pass_chibi_intro(fi, cat_sp),
        lambda fi: pass_chibi_pure(fi, whale_sp, mirror=True, with_xqc=False),
        (225, 225),
    )

    # Segment 2: 肌肉男 L->R (白袋) + 肌肉男 R->L (袋里笑脸真人头) — zero gap, pure hallway!
    s2_v = render_segment(
        "s2_real_chad", OUT_S2_720, OUT_S2_360, False,
        lambda fi: pass_real_body_pure(fi, mirror=False, with_bag_head=False),
        lambda fi: pass_real_body_pure(fi, mirror=True, with_bag_head=True),
        (209, 209),
    )

    # Segment 3: 橙色女孩 L->R (白袋) + 橙色女孩 R->L (袋里放大版 xQc 128px!) — zero gap, pure hallway!
    s3_v = render_segment(
        "s3_orange_xqc", OUT_S3_720, OUT_S3_360, False,
        lambda fi: pass_chibi_pure(fi, orange_sp, mirror=False, with_xqc=False),
        lambda fi: pass_chibi_pure(fi, orange_sp, mirror=True, with_xqc=True),
        (229, 229),
    )

    # Grand Finale 3-in-1 (1紫蓝 -> 2肌肉 -> 3橙色), keeping 1.00s blank gap between passes AND between segments!
    med_v = TWORK / "all3_v.mp4"
    med_a = TWORK / "all3_a.m4a"
    s1_len = 340 + GAP_FRAMES + (340 - LEAD_TRIM)       # 674 frames
    s2_len = (340 - LEAD_TRIM) * 2 + GAP_FRAMES         # 638 frames
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(s1_v), "-i", str(s2_v), "-i", str(s3_v),
            "-filter_complex",
            f"[0:v]trim=start_frame=0:end_frame={s1_len},setpts=PTS-STARTPTS,tpad=stop={GAP_FRAMES}:stop_mode=clone[v0];"
            f"[1:v]trim=start_frame=0:end_frame={s2_len},setpts=PTS-STARTPTS,tpad=stop={GAP_FRAMES}:stop_mode=clone[v1];"
            f"[2:v]setpts=PTS-STARTPTS[v2];"
            "[v0][v1][v2]concat=n=3:v=1:a=0[vout]",
            "-map", "[vout]", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
            str(med_v),
        ],
        check=True,
    )
    make_audio(6, True, GAP_FRAMES, TAIL_PAD, med_a)
    mux_and_make_360(med_v, med_a, OUT_ALL_720, OUT_ALL_360)

    # Build 3x2 verification contact sheet showing ALL 6 passes!
    rows = []
    for k1, k2 in [("s1_purp_blue_a", "s1_purp_blue_b"), ("s2_real_chad_a", "s2_real_chad_b"), ("s3_orange_xqc_a", "s3_orange_xqc_b")]:
        left = snaps[k1][200:540, ::2]
        right = snaps[k2][200:540, ::2]
        rows.append(np.concatenate([left, np.full((340, 4, 3), 255, dtype=np.uint8), right], axis=1))
    div_h = np.full((4, rows[0].shape[1], 3), 255, dtype=np.uint8)
    grid = np.concatenate([rows[0], div_h, rows[1], div_h, rows[2]], axis=0)
    save_png(grid, TWORK / "verify_trilogy.png")
    print(f"Saved verify_trilogy.png")


if __name__ == "__main__":
    main()
