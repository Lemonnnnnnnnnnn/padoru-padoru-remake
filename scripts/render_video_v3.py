import json
import subprocess
from pathlib import Path
import numpy as np

WORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\video_work")
SPRITE_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\whale_padoru_sprites")
OUT_VIDEO = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru_鲸鱼娘版.mp4")
ORIG_VIDEO = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru !原版.mp4")
COMPARE_VIDEO = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru_原版对比.mp4")
H, W = 720, 1280


def load_png(path: Path, pix: str = "rgba") -> np.ndarray:
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
        text=True,
    ).strip()
    pw, ph = map(int, probe.split("x"))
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


def resize_rgba_lanczos(img: np.ndarray, nw: int, nh: int) -> np.ndarray:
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


def is_floor_shadow(f_rgb: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
    signed = bg_rgb - f_rgb
    return (
        (signed[:, :, 0] > 8) & (signed[:, :, 1] > 8) & (signed[:, :, 2] > 8)
        & (np.abs(signed[:, :, 0] - signed[:, :, 1]) < 32)
        & (np.abs(signed[:, :, 1] - signed[:, :, 2]) < 32)
        & (f_rgb.mean(axis=2) > 40)
    )


def exact_pose_for_frame(fi: int) -> str:
    if fi <= 200:
        return "right"
    if fi <= 204:
        return "front"
    if fi <= 208:
        return "left"
    if fi <= 212:
        return "back"
    if fi <= 216:
        return "right"
    if fi <= 220:
        return "front"
    if fi <= 224:
        return "left"
    if fi <= 228:
        return "back"
    if fi <= 232:
        return "right"
    if fi <= 236:
        return "front"
    if fi <= 240:
        return "left"
    if fi <= 244:
        return "back"
    if fi <= 248:
        return "right"
    if fi <= 253:
        return "front"
    if fi <= 257:
        return "left"
    if fi <= 260:
        return "back"
    return "right"


def calibrate_sprites() -> dict:
    raw = {p: load_png(SPRITE_DIR / f"whale_padoru_{p}.png", "rgba") for p in ["right", "front", "left", "back"]}
    metrics = {}
    for pose, arr in raw.items():
        alpha = arr[:, :, 3] > 128
        ys, xs = np.where(alpha)
        y0, y1 = int(ys.min()), int(ys.max())
        h_s = y1 - y0
        r, g, b = arr[:, :, 0].astype(np.int16), arr[:, :, 1].astype(np.int16), arr[:, :, 2].astype(np.int16)
        if pose != "back":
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
        dark_boot = boot_zone & (r < 95) & (g < 95) & (b < 120)
        dark_boot[:int(y0 + 0.80 * h_s), :] = False
        bys, _ = np.where(dark_boot)
        boot_y = int(bys.max())

        red_hat = alpha & (r > 180) & (g < 80) & (b < 80)
        red_hat[int(y0 + 0.45 * h_s):, :] = False
        hys, _ = np.where(red_hat)
        hat_y0 = int(hys.min())
        metrics[pose] = {"head_cx": head_cx, "hat_y0": hat_y0, "boot_y": boot_y, "htb": boot_y - hat_y0}

    scale = 248.0 / np.mean([m["htb"] for m in metrics.values()])
    scaled = {}
    for pose, arr in raw.items():
        nw, nh = int(round(arr.shape[1] * scale)), int(round(arr.shape[0] * scale))
        m = metrics[pose]
        scaled[pose] = {
            "rgba": resize_rgba_lanczos(arr, nw, nh),
            "head_cx": m["head_cx"] * scale,
            "boot_y": m["boot_y"] * scale,
            "hat_y0": m["hat_y0"] * scale,
            "w": nw, "h": nh,
        }
    return scaled


def alpha_blend_sprite(canvas: np.ndarray, sprite: np.ndarray, dest_x: int, dest_y: int) -> None:
    sh, sw, _ = sprite.shape
    x0, y0 = max(0, dest_x), max(0, dest_y)
    x1, y1 = min(W, dest_x + sw), min(H, dest_y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    sx0, sy0 = x0 - dest_x, y0 - dest_y
    patch = sprite[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)].astype(np.float32)
    a = patch[:, :, 3:4] / 255.0
    dst = canvas[y0:y1, x0:x1].astype(np.float32)
    canvas[y0:y1, x0:x1] = np.clip(np.round(patch[:, :, :3] * a + dst * (1.0 - a)), 0, 255).astype(np.uint8)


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
    shadow_col = np.array([25.0, 35.0, 50.0], dtype=np.float32)[None, None, :]
    canvas[y0:y1, x0:x1] = np.clip(np.round(dst * (1.0 - a[:, :, None]) + shadow_col * a[:, :, None]), 0, 255).astype(np.uint8)


def main():
    meta = json.loads((WORK / "track_meta.json").read_text(encoding="utf-8"))
    slope, intercept, pad_left = meta["slope"], meta["intercept"], meta["pad_left"]
    alphas = {int(k): float(v) for k, v in meta["alphas"].items()}

    data = np.fromfile(WORK / "frames_rgb24.raw", dtype=np.uint8)
    n = data.size // (H * W * 3)
    frames = data.reshape((n, H, W, 3))
    pano = load_png(WORK / "hallway_pano_clean.png", "rgb24").astype(np.float32)
    sprites = calibrate_sprites()

    a138 = alphas[138]
    bg138 = sample_pano(pano, slope * (138 - 200) + intercept, pad_left)
    ext_resid = np.clip((frames[138].astype(np.float32) - a138 * bg138) / max(1.0 - a138, 1e-3), 0.0, 255.0)

    # Calibrated exact offsets from Nero bbox edges to Nero's true face/head center (measured on f229/f233/f237/f241):
    #   right f229: x=373..582 (w=210), face_cx=487.4 -> x0+114.4, x1-94.6
    #   front f233: x=426..597 (w=172), face_cx=516.7 -> x0+90.7,  x1-80.3
    #   left  f237: x=456..665 (w=210), face_cx=551.7 -> x0+95.7,  x1-113.3
    #   back  f241: x=498..660 (w=163), face_cx=581.0 -> x0+83.0,  x1-79.0
    # Strict hat_x1 on f157: hat_x1=112, N_x1=131 -> hat_x1 is 19px left of N_x1 -> face_cx = hat_x1 - 75.6
    OFF_FROM_X0 = {"right": 114.4, "front": 90.7, "left": 95.7, "back": 83.0}
    OFF_FROM_X1 = {"right": -94.6, "front": -80.3, "left": -113.3, "back": -79.0}
    # Subtle authentic vertical bob inside the spin (hy0: right=264, front=264, left=268, back=262)
    POSE_DY = {"right": 0.0, "front": 0.0, "left": 4.0, "back": -2.0}
    GROUND_Y = 493.0
    GROUND_HAT_Y0 = 264.0

    raw_box = {}
    track_cx = {}
    track_fy = {}

    # 1. Entry frames f140..156 using strict red hat right edge (zero shadow/note contamination!)
    hat_x1_list = {}
    for fi in range(140, 158):
        f = frames[fi].astype(np.int16)
        hat = (f[260:335, :160, 0] > 180) & (f[260:335, :160, 1] < 65) & (f[260:335, :160, 2] < 65)
        _, hx = np.where(hat)
        if hx.size > 0:
            hat_x1_list[fi] = int(hx.max())
    # Note: for f140..146 the top tip of the sloped hat hasn't reached its widest brim x yet (f147=43, f148=47, f149=53 -> +4.7 px/f)
    for fi in range(140, 157):
        if fi >= 147:
            track_cx[fi] = hat_x1_list[fi] - 75.6
        else:
            # Extrapolate cleanly from f147 at exact measured entry glide 4.7 px/f (check f147->148->149: 43->47->53)
            track_cx[fi] = (hat_x1_list[147] - 75.6) + (fi - 147) * 4.8
        track_fy[fi] = GROUND_Y

    # 2. Frames f157..310: EXACT per-frame body mask (strict shadow rejection -> zero stray floor shadow outliers!)
    for fi in range(157, 311):
        pose = exact_pose_for_frame(fi)
        d = slope * (fi - 200) + intercept
        bg = sample_pano(pano, d, pad_left)
        f = frames[fi].astype(np.float32)
        diff = np.abs(f - bg).max(axis=2)
        # Strict body threshold (42) + shadow filter avoids catching translucent floor shadows on f285/286/288/293!
        fg = (diff > 42) & (~is_floor_shadow(f, bg))
        fg[:215, :] = False
        fg[508:, :] = False
        ys, xs = np.where(fg)
        if ys.size < 80:
            continue
        # Remove isolated outlier pixels (like horizontal stray shadows > 15px from main body density)
        # Use column pixel count >= 4 to cleanly reject thin shadow/compression streaks!
        col_cnt = fg.sum(axis=0)
        good_cols = np.where(col_cnt >= 3)[0]
        if good_cols.size == 0:
            continue
        mx = int(np.median(xs))
        good_cols = good_cols[np.abs(good_cols - mx) < 160]
        x0, x1 = int(good_cols.min()), int(good_cols.max())
        sub_ys, _ = np.where(fg[:, x0:x1 + 1])
        y0, y1 = int(sub_ys.min()), int(sub_ys.max())
        raw_box[fi] = (x0, y0, x1, y1)

        # Compute EXACT face/head center from unclipped edge(s)!
        if x0 <= 2 and x1 < W - 3:
            cx = x1 + OFF_FROM_X1[pose]
        elif x1 >= W - 3 and x0 > 2:
            cx = x0 + OFF_FROM_X0[pose]
        else:
            cx = 0.5 * ((x0 + OFF_FROM_X0[pose]) + (x1 + OFF_FROM_X1[pose]))
        track_cx[fi] = cx

        # Vertical position: use shadow-free red hat top (y < 325) for hopping frames f261..301,
        # and exact white gift sack bottom for f302..310 (after hat exits right edge)!
        if 261 <= fi <= 301:
            hat = fg & (f[:, :, 0] > 180) & (f[:, :, 1] < 65) & (f[:, :, 2] < 65)
            hat[325:, :] = False
            hys, _ = np.where(hat)
            hy0 = int(hys.min()) if hys.size > 20 else y0
            hop_h = max(0.0, GROUND_HAT_Y0 - hy0)
            track_fy[fi] = GROUND_Y - hop_h
        elif 302 <= fi <= 310:
            # Measure white gift sack bottom y (bright white near x0..x0+95, y=380..500)!
            sack_zone = fg[:, x0:min(W, x0 + 95)]
            r_s, g_s, b_s = f[:, x0:min(W, x0 + 95), 0], f[:, x0:min(W, x0 + 95), 1], f[:, x0:min(W, x0 + 95), 2]
            sack = sack_zone & (r_s > 220) & (g_s > 220) & (b_s > 220)
            sack[:390, :] = False
            sack[505:, :] = False
            sys_s, _ = np.where(sack)
            if sys_s.size > 30:
                # Reference ground sack bottom from f262..263 (measured below)
                track_fy[fi] = float(sys_s.max()) + 2.0  # placeholder adjusted below
            else:
                track_fy[fi] = GROUND_Y
        else:
            track_fy[fi] = GROUND_Y + POSE_DY[pose]

    # Calibrate exact sack_y1 -> ground_y offset on ground frames f261..263 and f302..303!
    sack_ground = []
    for fi in [261, 262, 263, 302, 303]:
        x0 = raw_box[fi][0]
        f = frames[fi].astype(np.float32)
        r_s, g_s, b_s = f[:, x0:min(W, x0 + 95), 0], f[:, x0:min(W, x0 + 95), 1], f[:, x0:min(W, x0 + 95), 2]
        sack = (r_s > 225) & (g_s > 225) & (b_s > 225)
        sack[:390, :] = False
        sack[505:, :] = False
        ys_s, _ = np.where(sack)
        if ys_s.size > 30:
            sack_ground.append(int(ys_s.max()))
    sack_base = float(np.median(sack_ground))
    for fi in range(302, 311):
        if fi in raw_box:
            x0 = raw_box[fi][0]
            f = frames[fi].astype(np.float32)
            r_s, g_s, b_s = f[:, x0:min(W, x0 + 95), 0], f[:, x0:min(W, x0 + 95), 1], f[:, x0:min(W, x0 + 95), 2]
            sack = (r_s > 225) & (g_s > 225) & (b_s > 225)
            sack[:390, :] = False
            sack[505:, :] = False
            ys_s, _ = np.where(sack)
            if ys_s.size > 30:
                hop_h = max(0.0, sack_base - int(ys_s.max()))
                if hop_h < 3.0:
                    hop_h = 0.0
                track_fy[fi] = GROUND_Y - hop_h

    # Extrapolate cleanly offscreen before f140 and after f310 so entry/exit slide smoothly!
    for fi in range(139, 120, -1):
        track_cx[fi] = track_cx[140] + (fi - 140) * 4.8
        track_fy[fi] = GROUND_Y
    exit_vx = (track_cx[310] - track_cx[304]) / 6.0
    print(f"Exact exit vx (f304..310) = {exit_vx:.2f} px/frame, sack_base={sack_base:.1f}")
    for fi in range(311, 332):
        track_cx[fi] = track_cx[310] + (fi - 310) * exit_vx
        track_fy[fi] = GROUND_Y

    # Print sample check of velocity pulses (f150..202), spin (f200..262), and exit hops (f260..310)!
    print("Surge velocity check (f150..202, step 1):")
    print(" ", " ".join(f"{fi}:{track_cx[fi]-track_cx[fi-1]:+.0f}" for fi in range(150, 202)))
    print("Spin cx & dx check (f200..262):")
    for fi in range(200, 263):
        print(f"  f{fi:3d} {exact_pose_for_frame(fi):5s}: cx={track_cx[fi]:6.1f} (dx={track_cx[fi]-track_cx[fi-1]:+5.1f}) fy={track_fy[fi]:5.1f}")
    print("Exit hops & vx check (f261..310):")
    print(" ", " ".join(f"{fi}:{track_cx[fi]-track_cx[fi-1]:+.0f}/{int(GROUND_Y-track_fy[fi])}" for fi in range(262, 311)))

    # Render video!
    temp_mp4 = WORK / "video_only_v3.mp4"
    temp_cmp = WORK / "compare_only_v3.mp4"
    enc = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
            "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
            str(temp_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    cmp_enc = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            str(temp_cmp),
        ],
        stdin=subprocess.PIPE,
    )

    for fi in range(n):
        orig = frames[fi]
        out = orig.copy()

        # Erase Nero cleanly on f139..312
        if 139 <= fi <= 312:
            d = slope * (fi - 200) + intercept
            bg_hall = sample_pano(pano, d, pad_left)
            a = alphas.get(fi, 1.0)
            if fi <= 154 and a < 0.992:
                clean_bg = np.clip((1.0 - a) * ext_resid + a * bg_hall, 0.0, 255.0)
            else:
                clean_bg = bg_hall

            f_fl = orig.astype(np.float32)
            diff = np.abs(f_fl - clean_bg).max(axis=2)
            mask = diff > 24.0
            mask[:215, :] = False
            mask[530:, :] = False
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
                note_zone = np.zeros((H, W), dtype=bool)
                note_zone[220:298, 52:125] = True
                mask &= ~(is_note & note_zone)

            mask_d = dilate_bool(mask, 5)
            alpha_m = box_blur_2d(mask_d.astype(np.float32), r=2)[:, :, None]
            out = np.clip(np.round(f_fl * (1.0 - alpha_m) + clean_bg * alpha_m), 0, 255).astype(np.uint8)

        # Composite whale-chan at EXACT matched (cx, fy, pose)!
        if fi in track_cx:
            pose = exact_pose_for_frame(fi)
            cx = track_cx[fi]
            fy = track_fy[fi]
            hop_h = max(0.0, GROUND_Y - fy)
            sp = sprites[pose]
            dx = int(round(cx - sp["head_cx"]))
            dy = int(round(fy - sp["boot_y"]))
            if dx + sp["w"] >= 0 and dx < W:
                sh_scale = max(0.72, 1.0 - hop_h / 160.0)
                sh_strength = max(0.18, 0.34 - hop_h / 240.0)
                if pose == "right":
                    sh_cx, sh_rx = cx - 22.0, 88.0 * sh_scale
                elif pose == "left":
                    sh_cx, sh_rx = cx + 22.0, 88.0 * sh_scale
                elif pose == "front":
                    sh_cx, sh_rx = cx - 10.0, 82.0 * sh_scale
                else:
                    sh_cx, sh_rx = cx + 10.0, 82.0 * sh_scale
                draw_floor_shadow(out, sh_cx, GROUND_Y + 1.0, sh_rx, 13.0 * sh_scale, sh_strength)
                alpha_blend_sprite(out, sp["rgba"], dx, dy)

                if 145 <= fi <= 151:
                    is_note = (orig[:, :, 0] > 180) & (orig[:, :, 1] > 60) & (orig[:, :, 1] < 165) & (orig[:, :, 2] < 100)
                    note_zone = np.zeros((H, W), dtype=bool)
                    note_zone[220:296, 56:122] = True
                    nm = is_note & note_zone
                    out[nm] = orig[nm]

        enc.stdin.write(out.tobytes())

        # Side-by-side vertical compare (Top: Original hallway crop 1280x358, Divider: 4px, Bottom: Whale-chan crop 1280x358)
        top = orig[190:548, :, :]
        bot = out[190:548, :, :]
        div = np.full((4, W, 3), 255, dtype=np.uint8)
        cmp_frame = np.concatenate([top, div, bot], axis=0)
        cmp_enc.stdin.write(cmp_frame.tobytes())

    enc.stdin.close()
    cmp_enc.stdin.close()
    if enc.wait() != 0 or cmp_enc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")

    # Mux lossless original audio into both final MP4 and comparison MP4!
    for src, dst in [(temp_mp4, OUT_VIDEO), (temp_cmp, COMPARE_VIDEO)]:
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(src), "-i", str(ORIG_VIDEO),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c", "copy", "-movflags", "+faststart", "-shortest",
                str(dst),
            ],
            check=True,
        )
    print(f"Saved: {OUT_VIDEO}")
    print(f"Saved: {COMPARE_VIDEO}")


if __name__ == "__main__":
    main()
