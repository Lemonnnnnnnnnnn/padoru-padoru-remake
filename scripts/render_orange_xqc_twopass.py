import json
import subprocess
from pathlib import Path
import numpy as np

WORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\video_work")
OWORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\orange_work")
SPRITE_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\orange_xqc_sprites")
ORIG_VIDEO = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru !原版.mp4")
OUT_720 = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru_橙女xQc反转版.mp4")
OUT_360 = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru_橙女xQc反转版_低分辨率360p.mp4")
H, W = 720, 1280
SR = 44100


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


def calibrate_orange_sprites() -> tuple[dict, np.ndarray, np.ndarray]:
    raw = {p: load_png(SPRITE_DIR / f"orange_girl_{p}.png", "rgba") for p in ["right", "front", "left", "back"]}
    metrics = {}
    for pose, arr in raw.items():
        alpha = arr[:, :, 3] > 128
        ys, xs = np.where(alpha)
        y0, y1 = int(ys.min()), int(ys.max())
        h_s = y1 - y0
        r, g, b = arr[:, :, 0].astype(np.int16), arr[:, :, 1].astype(np.int16), arr[:, :, 2].astype(np.int16)
        if pose != "back":
            skin = alpha & (r > 235) & (g > 210) & (g < 252) & (b > 185) & (b < 245) & ((r - b) > 12) & ((r - b) < 70)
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
        dark_boot = boot_zone & (r < 95) & (g < 85) & (b < 90)
        dark_boot[:int(y0 + 0.80 * h_s), :] = False
        bys, _ = np.where(dark_boot)
        boot_y = int(bys.max())

        red_hat = alpha & (r > 180) & (g < 75) & (b < 75)
        red_hat[int(y0 + 0.45 * h_s):, :] = False
        hys, _ = np.where(red_hat)
        hat_y0 = int(hys.min())
        metrics[pose] = {"head_cx": head_cx, "hat_y0": hat_y0, "boot_y": boot_y, "htb": boot_y - hat_y0}
        print(f"Orange sprite {pose:5s}: head_cx={head_cx:.1f}, hat_y0={hat_y0}, boot_y={boot_y}, htb={boot_y-hat_y0}")

    scale = 248.0 / np.mean([m["htb"] for m in metrics.values()])
    print(f"Uniform scale = {scale:.4f} (1024 -> {round(1024*scale)}px)")
    scaled = {}
    for pose, arr in raw.items():
        nw, nh = int(round(arr.shape[1] * scale)), int(round(arr.shape[0] * scale))
        m = metrics[pose]
        scaled[pose] = {
            "rgba": resize_rgba(arr, nw, nh),
            "head_cx": m["head_cx"] * scale,
            "boot_y": m["boot_y"] * scale,
            "hat_y0": m["hat_y0"] * scale,
            "w": nw, "h": nh,
        }

    # Prepare front-facing xQc horizontal head sticker (crown trailing away from hand, chin toward hand!)
    xqc = load_png(SPRITE_DIR / "xqc_head.png", "rgba")
    xqc_sack_left = np.rot90(xqc, k=1).copy()
    xqc_sack_right = np.rot90(xqc, k=-1).copy()
    bw = 92
    xqc_l = resize_rgba(xqc_sack_left, bw, int(round(xqc_sack_left.shape[0] * bw / xqc_sack_left.shape[1])))
    xqc_r = resize_rgba(xqc_sack_right, bw, int(round(xqc_sack_right.shape[0] * bw / xqc_sack_right.shape[1])))
    print(f"xQc horizontal sticker: {xqc_l.shape[1]}x{xqc_l.shape[0]}")
    return scaled, xqc_l, xqc_r


def build_clean_dual_audio(n_p1_frames: int, gap_frames: int, lead_trim_frames: int, tail_frames: int) -> Path:
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(ORIG_VIDEO), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    )
    orig_a = np.frombuffer(raw, dtype=np.float32).reshape((-1, 2)).copy()
    n_p1 = int(round((n_p1_frames / 30.0) * SR))

    def fade_end(seg: np.ndarray, fade_sec: float = 0.30) -> np.ndarray:
        out = seg.copy()
        fn = min(out.shape[0], int(round(fade_sec * SR)))
        win = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fn, dtype=np.float32)))
        out[-fn:] *= win[:, None]
        return out

    p1 = fade_end(orig_a[:n_p1], 0.30)
    gap = np.zeros((int(round((gap_frames / 30.0) * SR)), 2), dtype=np.float32)
    lead_n = int(round((lead_trim_frames / 30.0) * SR))
    p2 = fade_end(orig_a[lead_n:n_p1], 0.30)
    tail = np.zeros((int(round((tail_frames / 30.0) * SR)), 2), dtype=np.float32)
    audio = np.concatenate([p1, gap, p2, tail], axis=0)
    out_a = OWORK / "orange_xqc_audio.m4a"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
            "-c:a", "aac", "-b:a", "192k", str(out_a),
        ],
        input=audio.tobytes(),
        check=True,
    )
    print(f"Saved clean dual audio: {audio.shape[0]/SR:.3f}s (no reverb, 1.00s silence, 0.30s cosine fade)")
    return out_a


def main():
    sprites, xqc_l, xqc_r = calibrate_orange_sprites()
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

    def draw_orange_on_canvas(out: np.ndarray, pose: str, cx: float, fy: float, with_xqc: bool) -> None:
        hop_h = max(0.0, GROUND_Y - fy)
        sp = sprites[pose]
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
            # Nestle horizontal staring xQc head cleanly right inside/onto her white gift sack!
            if pose == "right":
                xq, xx_c, yy_c = xqc_l, cx - 78, fy - 42
            elif pose == "left":
                xq, xx_c, yy_c = xqc_r, cx + 78, fy - 42
            elif pose == "front":
                xq, xx_c, yy_c = xqc_l, cx - 56, fy - 50
            else:  # back
                xq, xx_c, yy_c = xqc_r, cx + 52, fy - 48
            alpha_blend(out, xq, int(round(xx_c - xq.shape[1] * 0.5)), int(round(yy_c - xq.shape[0] * 0.5)))

    gap_frames = 30        # Exact 1.00s silence pause!
    lead_trim_frames = 36  # Trim Pass 2 dead 1.20s leading silence -> seamless 1.00s pause!
    tail_frames = 24       # 0.80s calm empty hallway tail after Pass 2 fade-out!
    audio_path = build_clean_dual_audio(n, gap_frames, lead_trim_frames, tail_frames)

    temp_v = OWORK / "orange_xqc_video_only.mp4"
    enc = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
            "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
            str(temp_v),
        ],
        stdin=subprocess.PIPE,
    )

    hold_bg = frames[n - 1]
    hold_bytes = hold_bg.tobytes()
    snaps_p1, snaps_p2 = {}, {}

    # Pass 1: f0..339 (Left -> Right, PURE WHITE GIFT SACK!)
    for fi in range(n):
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
                win = np.zeros((H, W), dtype=bool)
                win[250:515, :min(W, max(12, int((fi - 139) * 6.0 + 18)))] = True
                mask &= win
            else:
                win = np.zeros((H, W), dtype=bool)
                win[240:520, W - 40:] = True
                mask &= win
            if 148 <= fi <= 154:
                is_note = (orig[:, :, 0] > 160) & (orig[:, :, 1] > 50) & (orig[:, :, 1] < 170) & (orig[:, :, 2] < 110)
                nz = np.zeros((H, W), dtype=bool); nz[220:298, 52:125] = True
                mask &= ~(is_note & nz)
            alpha_m = box_blur_2d(dilate_bool(mask, 5).astype(np.float32), r=2)[:, :, None]
            out = np.clip(np.round(f_fl * (1.0 - alpha_m) + clean_bg * alpha_m), 0, 255).astype(np.uint8)

        if fi in track_cx:
            draw_orange_on_canvas(out, exact_pose_for_frame(fi), track_cx[fi], track_fy[fi], with_xqc=False)
            if 145 <= fi <= 151:
                is_note = (orig[:, :, 0] > 180) & (orig[:, :, 1] > 60) & (orig[:, :, 1] < 165) & (orig[:, :, 2] < 100)
                nz = np.zeros((H, W), dtype=bool); nz[220:296, 56:122] = True
                out[is_note & nz] = orig[is_note & nz]
        enc.stdin.write(out.tobytes())
        if fi in (180, 209, 268):
            snaps_p1[fi] = out.copy()

    # Exact 1.00s pure silence hold on UNFLIPPED frames[339] (ZERO jump cut!)
    for _ in range(gap_frames):
        enc.stdin.write(hold_bytes)

    # Pass 2: f36..339 (UNFLIPPED frames[339] background! Mirrored orange girl R->L WITH xQc inside white sack!)
    MIRROR_POSE = {"right": "left", "left": "right", "front": "front", "back": "back"}
    for fi in range(lead_trim_frames, n):
        out = hold_bg.copy()
        if fi in track_cx:
            m_pose = MIRROR_POSE[exact_pose_for_frame(fi)]
            m_cx = (W - 1) - track_cx[fi]
            draw_orange_on_canvas(out, m_pose, m_cx, track_fy[fi], with_xqc=True)
        enc.stdin.write(out.tobytes())
        if fi in (180, 209, 268):
            snaps_p2[fi] = out.copy()

    # Calm empty hallway tail (0.80s)
    for _ in range(tail_frames):
        enc.stdin.write(hold_bytes)

    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("video encode failed")

    # Save contact sheet comparing Pass 1 (L->R white sack) vs Pass 2 (R->L xQc inside white sack)!
    r1 = np.concatenate([snaps_p1[k][200:540, ::2] for k in (180, 209, 268)], axis=1)
    r2 = np.concatenate([snaps_p2[k][200:540, ::2] for k in (180, 209, 268)], axis=1)
    div = np.full((4, r1.shape[1], 3), 255, dtype=np.uint8)
    save_png(np.concatenate([r1, div, r2], axis=0), OWORK / "verify_orange_xqc.png")

    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(temp_v), "-i", str(audio_path),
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
