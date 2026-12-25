import json
import subprocess
from pathlib import Path
import numpy as np

WORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\video_work")
SPRITE_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\whale_padoru_sprites")
OUT_VIDEO = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru_鲸鱼娘版.mp4")
ORIG_VIDEO = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru !原版.mp4")
H, W = 720, 1280


def load_png_rgba(path: Path) -> np.ndarray:
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
        text=True,
    ).strip()
    pw, ph = map(int, probe.split("x"))
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
    return np.frombuffer(raw, dtype=np.uint8).reshape((ph, pw, 4)).copy()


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
    # Fast separable box blur
    out = arr.astype(np.float32)
    for _ in range(2):
        # horizontal
        pad = np.pad(out, ((0, 0), (r, r)), mode="edge")
        csum = np.cumsum(pad, axis=1)
        out = (csum[:, 2 * r:] - np.pad(csum[:, :-2 * r - 1], ((0, 0), (1, 0)))) / (2 * r + 1)
        # vertical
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
        & (np.abs(signed[:, :, 0] - signed[:, :, 1]) < 30)
        & (np.abs(signed[:, :, 1] - signed[:, :, 2]) < 30)
        & (f_rgb.mean(axis=2) > 40)
    )


def build_clean_pano(frames: np.ndarray, slope: float, intercept: float, pad_left: int, pad_right: int) -> np.ndarray:
    n = frames.shape[0]
    pw = W + pad_left + pad_right
    # First rough clean using frames 175..338 (far left x=0..40 is free of Nero in f175..195? Wait Nero is around x=60..280 in f175!)
    # Actually track rough Nero x range from f155..310 and mask Nero out in every sample frame!
    # At f175: Nero starts near x=0..200; by f190 she's > x=150; by f315 she's off screen!
    sample_idx = list(range(160, 339, 4))
    stack = np.full((len(sample_idx), H, pw, 3), np.nan, dtype=np.float32)
    for si, fi in enumerate(sample_idx):
        d = slope * (fi - 200) + intercept
        pxs = np.arange(pw, dtype=np.float32) - pad_left - d
        valid = (pxs >= 0.0) & (pxs <= W - 1.0001)
        pxs_v = pxs[valid]
        x0 = np.floor(pxs_v).astype(np.int32)
        x1 = x0 + 1
        frac = (pxs_v - x0)[None, :, None]
        f_cur = frames[fi].astype(np.float32)
        # Rough exclude zone around Nero (she moves from x≈0..120 at f160 to x≈1280 at f310)
        # Approximate Nero body center x(fi): linear from ~25 at f155 to ~1230 at f305
        est_cx = 25.0 + (fi - 155.0) * (1205.0 / 150.0)
        if fi <= 315:
            # Mask out [est_cx - 220, est_cx + 220] in y=200..540
            # Do it on x0/x1 columns
            mask_col = (pxs_v >= est_cx - 240.0) & (pxs_v <= est_cx + 240.0)
            col_vals = f_cur[:, x0, :] * (1.0 - frac) + f_cur[:, x1, :] * frac
            col_vals[200:540, mask_col, :] = np.nan
        else:
            col_vals = f_cur[:, x0, :] * (1.0 - frac) + f_cur[:, x1, :] * frac
        view = stack[si]
        view[:, valid, :] = col_vals

    pano = np.nanmedian(stack, axis=0)
    # Fill any tiny NaNs on left/right edges using nearest valid pixel along each row
    for y in range(H):
        v = np.where(~np.isnan(pano[y, :, 0]))[0]
        if v.size > 0:
            pano[y, :v[0], :] = pano[y, v[0]:v[0] + 1, :]
            pano[y, v[-1] + 1:, :] = pano[y, v[-1]:v[-1] + 1, :]
            # Also fill any interior NaN holes (should be none!)
            if np.isnan(pano[y, :, 0]).any():
                nan_x = np.where(np.isnan(pano[y, :, 0]))[0]
                for c in range(3):
                    pano[y, nan_x, c] = np.interp(nan_x, v, pano[y, v, c])
    save_png(np.clip(np.round(pano), 0, 255).astype(np.uint8), WORK / "hallway_pano_clean.png")
    print("Saved spotless hallway_pano_clean.png")
    return pano


def analyze_nero_frames(frames: np.ndarray, pano: np.ndarray, meta: dict):
    slope, intercept, pad_left = meta["slope"], meta["intercept"], meta["pad_left"]
    alphas = {int(k): float(v) for k, v in meta["alphas"].items()}

    # Build 4 canonical pose templates from visually verified frames:
    # f229=RIGHT, f233=FRONT, f237=LEFT, f241=BACK (all clean unclipped mid-hallway frames!)
    tpl_frames = {"right": 229, "front": 233, "left": 237, "back": 241}
    tpls = {}
    tpl_body_offset = {}  # Offset from bbox center to visual body center (head/torso!)
    for pose, fi in tpl_frames.items():
        d = slope * (fi - 200) + intercept
        bg = sample_pano(pano, d, pad_left)
        f = frames[fi].astype(np.float32)
        fg = (np.abs(f - bg).max(axis=2) > 35) & (~is_floor_shadow(f, bg))
        fg[:200, :] = False
        fg[530:, :] = False
        ys, xs = np.where(fg)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        # Head center: x-center of hat + hair (y0..y0+145)
        hat_ys, hat_xs = np.where(fg[y0:y0 + 145, :])
        head_cx = float(np.mean([hat_xs.min(), hat_xs.max()]))
        # Use fixed 260x260 crop centered on (head_cx, y0 + 120) so template matching locks onto head!
        crop_rgb = f[y0:y1 + 1, x0:x1 + 1].copy()
        crop_fg = fg[y0:y1 + 1, x0:x1 + 1].copy()
        tpls[pose] = (crop_rgb, crop_fg, head_cx - x0, y1 - y0)
        tpl_body_offset[pose] = (head_cx - x0, (x0 + x1) / 2.0 - x0, x1 - x0, y1 - y0)
        print(f"Template {pose:5s} (f{fi}): size={x1-x0+1}x{y1-y0+1}, head_cx_rel={head_cx-x0:.1f}, foot_y={y1}")

    # Track every frame 152..310 by finding body mask (and classifying pose on unclipped frames!)
    info = {}
    for fi in range(152, 311):
        d = slope * (fi - 200) + intercept
        bg = sample_pano(pano, d, pad_left)
        f = frames[fi].astype(np.float32)
        diff = np.abs(f - bg).max(axis=2)
        fg_all = diff > 32
        fg_all[:200, :] = False
        fg_all[535:, :] = False
        sh_mask = fg_all & is_floor_shadow(f, bg)
        fg_body = fg_all & (~sh_mask)
        # During f152..156 exclude floating orange note (x > 55 and y < 290 and orange)
        if fi <= 157:
            is_note = (f[:, :, 0] > 170) & (f[:, :, 1] > 60) & (f[:, :, 1] < 160) & (f[:, :, 2] < 100)
            note_zone = np.zeros((H, W), dtype=bool)
            note_zone[210:300, 52:130] = True
            fg_body = fg_body & (~(is_note & note_zone))
        ys, xs = np.where(fg_body)
        if ys.size < 100:
            continue
        mx = int(np.median(xs))
        keep = (xs >= mx - 180) & (xs <= mx + 180)
        ys_b, xs_b = ys[keep], xs[keep]
        x0, x1 = int(xs_b.min()), int(xs_b.max())
        y0, y1 = int(ys_b.min()), int(ys_b.max())
        # Head x center from top 145px of body
        top_mask = fg_body[y0:min(H, y0 + 145), x0:x1 + 1]
        tys, txs = np.where(top_mask)
        head_cx = float(x0 + 0.5 * (txs.min() + txs.max())) if txs.size > 10 else 0.5 * (x0 + x1)

        # Match pose via cropped template IoU & RGB MAE aligned by (y0, x0..x1)!
        best_pose = "right"
        best_score = 1e9
        clipped = (x0 <= 3) or (x1 >= W - 4)
        if not clipped:
            cur_rgb = f[y0:y1 + 1, x0:x1 + 1]
            cur_fg = fg_body[y0:y1 + 1, x0:x1 + 1]
            ch, cw = cur_fg.shape
            for pose, (trgb, tfg, _, _) in tpls.items():
                th, tw = tfg.shape
                # Align top-center of bbox
                best_p_err = 1e9
                for dx_a in range(-6, 7, 2):
                    # common canvas
                    oh = min(ch, th)
                    ox0_c = max(0, dx_a)
                    ox0_t = max(0, -dx_a)
                    ow = min(cw - ox0_c, tw - ox0_t)
                    if ow < 80:
                        continue
                    cf = cur_fg[:oh, ox0_c:ox0_c + ow]
                    tf = tfg[:oh, ox0_t:ox0_t + ow]
                    union = (cf | tf).sum()
                    if union == 0:
                        continue
                    iou_err = 1.0 - (cf & tf).sum() / union
                    both = cf & tf
                    rgb_err = np.abs(cur_rgb[:oh, ox0_c:ox0_c + ow][both] - trgb[:oh, ox0_t:ox0_t + ow][both]).mean() / 255.0 if both.any() else 1.0
                    score = iou_err * 0.65 + rgb_err * 0.35
                    if score < best_p_err:
                        best_p_err = score
                if best_p_err < best_score:
                    best_score = best_p_err
                    best_pose = pose
        else:
            best_pose = "right"
            best_score = 0.0

        info[fi] = {
            "pose": best_pose,
            "score": round(float(best_score), 4),
            "bbox": [x0, y0, x1, y1],
            "head_cx": round(head_cx, 2),
            "foot_y": y1,
            "clipped": clipped,
        }

    # Print pose runs!
    runs = []
    for fi in sorted(info.keys()):
        p = info[fi]["pose"]
        if not runs or runs[-1][0] != p:
            runs.append([p, fi, fi])
        else:
            runs[-1][2] = fi
    print("\nDetected pose runs:")
    for r in runs:
        print(f"  {r[0]:5s}: f{r[1]:3d}..f{r[2]:3d} (len={r[2]-r[1]+1})")

    # Fit smooth horizontal body velocity for unclipped RIGHT segments:
    # 1) Early slide f168..200 (right) -> extrapolate cleanly back to f135..167!
    early_x = [(fi, info[fi]["head_cx"]) for fi in range(170, 201) if fi in info and not info[fi]["clipped"] and info[fi]["pose"] == "right"]
    e_slope, e_int = np.polyfit([p[0] for p in early_x], [p[1] for p in early_x], 1)
    # 2) Spin segment f201..260 -> check smoothness of head_cx!
    spin_x = [(fi, info[fi]["head_cx"]) for fi in range(201, 261) if fi in info and not info[fi]["clipped"]]
    s_slope, s_int = np.polyfit([p[0] for p in spin_x], [p[1] for p in spin_x], 1)
    # 3) Late hop exit f261..295 (right) -> extrapolate cleanly to f296..325!
    late_x = [(fi, info[fi]["head_cx"]) for fi in range(261, 296) if fi in info and not info[fi]["clipped"] and info[fi]["pose"] == "right"]
    l_slope, l_int = np.polyfit([p[0] for p in late_x], [p[1] for p in late_x], 1)
    print(f"\nEarly head_cx: {e_slope:.3f}*f + {e_int:.1f}")
    print(f"Spin  head_cx: {s_slope:.3f}*f + {s_int:.1f}")
    print(f"Late  head_cx: {l_slope:.3f}*f + {l_int:.1f}")

    # Check foot_y during hops (f260..308) and ground baseline!
    ground_ys = [info[fi]["foot_y"] for fi in range(170, 261) if fi in info]
    ground_y = int(round(np.median(ground_ys)))
    print(f"Ground foot_y baseline: {ground_y} (min={min(ground_ys)}, max={max(ground_ys)})")
    print("Late hop foot_y (f261..308):")
    hop_line = " ".join(f"{fi}:{info[fi]['foot_y']}" for fi in range(261, 309) if fi in info)
    print(" ", hop_line)

    # Check early ground_y and late unclipped foot_y
    return info, (e_slope, e_int), (s_slope, s_int), (l_slope, l_int), ground_y


def calibrate_sprites() -> dict:
    """Load our 4 RGBA PNG sprites and compute uniform scale & anchor (head_cx, boot_y)."""
    raw = {}
    for pose in ["right", "front", "left", "back"]:
        arr = load_png_rgba(SPRITE_DIR / f"whale_padoru_{pose}.png")
        raw[pose] = arr

    # Measure vertical span (hat top -> boot bottom) across all 4 sprites
    # Use common uniform scale so character height & head size are 100% consistent!
    metrics = {}
    for pose, arr in raw.items():
        alpha = arr[:, :, 3] > 128
        ys, xs = np.where(alpha)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        # Measure horizontal center of HEAD (around hat brim & eyes: y in [y0 + 0.30*h, y0 + 0.62*h])
        h_s = y1 - y0
        hy0 = int(y0 + 0.35 * h_s)
        hy1 = int(y0 + 0.60 * h_s)
        # Hair & whale-fin ears are symmetric around the true head axis! Exclude tip of ahoge/tail/sack.
        # Better: use the face/hat-red-center (bright red Santa hat brim + face skin!)
        r, g, b = arr[:, :, 0].astype(np.int16), arr[:, :, 1].astype(np.int16), arr[:, :, 2].astype(np.int16)
        if pose != "back":
            # Warm peach face skin (unique & dead-center on head!)
            skin = (alpha) & (r > 225) & (g > 180) & (g < 238) & (b > 155) & (b < 225) & ((r - b) > 18) & ((r - b) < 85)
            skin[:hy0, :] = False
            skin[int(y0 + 0.72 * h_s):, :] = False
            sys_s, sxs_s = np.where(skin)
            # Filter main cluster near median
            mx = np.median(sxs_s)
            keep = np.abs(sxs_s - mx) < 160
            head_cx = float(np.mean(sxs_s[keep]))
        else:
            # Back view: center of big red bow on back (dead-center on spine/head!)
            red_bow = alpha & (r > 185) & (g < 85) & (b < 85)
            red_bow[:int(y0 + 0.38 * h_s), :] = False
            red_bow[int(y0 + 0.75 * h_s):, :] = False
            _, bxs = np.where(red_bow)
            head_cx = float(np.median(bxs))

        # Boot bottom y (exclude white gift sack on sides — boot is right below head_cx ± 120!)
        boot_zone = alpha.copy()
        boot_zone[:, :max(0, int(head_cx - 130))] = False
        boot_zone[:, min(arr.shape[1], int(head_cx + 130)):] = False
        # Actually boot is dark navy!
        dark_boot = boot_zone & (r < 95) & (g < 95) & (b < 120)
        dark_boot[:int(y0 + 0.80 * h_s), :] = False
        bys, _ = np.where(dark_boot)
        boot_y = int(bys.max()) if bys.size > 20 else y1

        # Top of hat red area (excluding tiny ahoge curl)
        red_hat = alpha & (r > 180) & (g < 80) & (b < 80)
        red_hat[int(y0 + 0.45 * h_s):, :] = False
        hys, _ = np.where(red_hat)
        hat_y0 = int(hys.min())

        metrics[pose] = {
            "y0": y0, "y1": y1, "x0": x0, "x1": x1,
            "hat_y0": hat_y0, "boot_y": boot_y, "head_cx": head_cx,
            "hat_to_boot": boot_y - hat_y0,
        }
        print(f"Sprite {pose:5s}: bbox=({x0},{y0})-({x1},{y1}), head_cx={head_cx:.1f}, hat_y0={hat_y0}, boot_y={boot_y}, hat_to_boot={boot_y-hat_y0}")

    # Scale uniformly so hat_to_boot ≈ 244 px (matches Nero's ~238 px hat-to-boot height nicely, plus super readable cute whale details!)
    target_hat_to_boot = 248.0
    avg_htb = np.mean([m["hat_to_boot"] for m in metrics.values()])
    scale = target_hat_to_boot / avg_htb
    print(f"Applying uniform sprite scale: {scale:.4f} (1024 -> {round(1024*scale)}px)")

    scaled = {}
    for pose, arr in raw.items():
        nw = int(round(arr.shape[1] * scale))
        nh = int(round(arr.shape[0] * scale))
        sc = resize_rgba_lanczos(arr, nw, nh)
        m = metrics[pose]
        scaled[pose] = {
            "rgba": sc,
            "head_cx": m["head_cx"] * scale,
            "boot_y": m["boot_y"] * scale,
            "hat_y0": m["hat_y0"] * scale,
            "w": nw, "h": nh,
        }
    return scaled


def alpha_blend_sprite(canvas: np.ndarray, sprite: np.ndarray, dest_x: int, dest_y: int) -> None:
    sh, sw, _ = sprite.shape
    x0 = max(0, dest_x)
    y0 = max(0, dest_y)
    x1 = min(W, dest_x + sw)
    y1 = min(H, dest_y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    sx0 = x0 - dest_x
    sy0 = y0 - dest_y
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)
    patch = sprite[sy0:sy1, sx0:sx1].astype(np.float32)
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
    # Crisp soft-edged anime oval shadow
    a = np.clip((1.05 - np.sqrt(d2)) * 4.0, 0.0, 1.0) * strength
    dst = canvas[y0:y1, x0:x1].astype(np.float32)
    # Cool dark blue-slate shadow tint matching the hallway
    shadow_col = np.array([25.0, 35.0, 50.0], dtype=np.float32)[None, None, :]
    canvas[y0:y1, x0:x1] = np.clip(np.round(dst * (1.0 - a[:, :, None]) + shadow_col * a[:, :, None]), 0, 255).astype(np.uint8)


def main():
    meta = json.loads((WORK / "track_meta.json").read_text(encoding="utf-8"))
    slope, intercept, pad_left, pad_right = meta["slope"], meta["intercept"], meta["pad_left"], meta["pad_right"]
    alphas = {int(k): float(v) for k, v in meta["alphas"].items()}

    data = np.fromfile(WORK / "frames_rgb24.raw", dtype=np.uint8)
    n = data.size // (H * W * 3)
    frames = data.reshape((n, H, W, 3))

    pano = build_clean_pano(frames, slope, intercept, pad_left, pad_right)
    info, (e_slope, e_int), (s_slope, s_int), (l_slope, l_int), ground_y = analyze_nero_frames(frames, pano, meta)
    sprites = calibrate_sprites()

    # Reconstruct fading exterior school residual from clean frame 138 (before Nero enters at f140!)
    # Check frame 138 vs 139 for red pixels just to be 100% sure f138 is Nero-free:
    a138 = alphas[138]
    bg138 = sample_pano(pano, slope * (138 - 200) + intercept, pad_left)
    ext_resid = np.clip((frames[138].astype(np.float32) - a138 * bg138) / max(1.0 - a138, 1e-3), 0.0, 255.0)

    # First clean out the floating orange music note check: preserve it!
    # Also compute exact placement for ALL frames 125..330 (so whale-chan smoothly slides ALL the way in from left and ALL the way out right!)
    placements = {}
    for fi in range(125, 330):
        if fi in info and not info[fi]["clipped"]:
            cx = info[fi]["head_cx"]
            pose = info[fi]["pose"]
            fy = info[fi]["foot_y"]
        elif fi < 170:
            cx = e_slope * fi + e_int
            pose = "right"
            fy = ground_y
        elif fi >= 295:
            cx = l_slope * fi + l_int
            pose = "right"
            # Continue smooth hop rhythm from f295..307 if tracked, else return to ground
            if fi in info and info[fi]["foot_y"] < ground_y:
                fy = info[fi]["foot_y"]
            else:
                fy = ground_y
        else:
            cx = s_slope * fi + s_int
            pose = "right"
            fy = ground_y

        # Wait: ensure clipped frames f152..169 use smooth e_slope trajectory & ground_y (never jump!)
        if fi < 170:
            cx = e_slope * fi + e_int
            pose = "right"
            fy = ground_y

        # Check if sprite would be completely offscreen
        sp = sprites[pose]
        dx = int(round(cx - sp["head_cx"]))
        dy = int(round(fy - sp["boot_y"]))
        if dx + sp["w"] < 0 or dx >= W:
            continue
        placements[fi] = (pose, cx, fy, dx, dy)

    # Render frames into a raw video pipe straight into ffmpeg!
    diag_frames = [145, 152, 168, 201, 205, 209, 213, 288, 302]
    diag_rows = []
    temp_mp4 = WORK / "video_only.mp4"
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

        # Erase Nero cleanly on every frame from 139..312
        if 139 <= fi <= 312:
            d = slope * (fi - 200) + intercept
            bg_hall = sample_pano(pano, d, pad_left)
            a = alphas.get(fi, 1.0)
            if fi <= 154 and a < 0.992:
                # Reconstruct exact fading background on left side using f138 residual!
                clean_bg = np.clip((1.0 - a) * ext_resid + a * bg_hall, 0.0, 255.0)
            else:
                clean_bg = bg_hall

            # Detect Nero's mask (body + floor shadow), keeping the orange musical note!
            f_fl = orig.astype(np.float32)
            diff = np.abs(f_fl - clean_bg).max(axis=2)
            mask = diff > 24.0
            # Restrict strictly to Nero's corridor region so we NEVER alter the music note or unrelated pixels
            mask[:215, :] = False
            mask[530:, :] = False
            if fi in info:
                bx0, by0, bx1, by1 = info[fi]["bbox"]
                # Keep a tight window around Nero (with generous margin for shadow & sack)
                win_x0 = max(0, bx0 - 20)
                win_x1 = min(W, bx1 + 20)
                win_y0 = max(215, by0 - 15)
                win_y1 = min(530, max(by1 + 25, ground_y + 22))
                win = np.zeros((H, W), dtype=bool)
                win[win_y0:win_y1, win_x0:win_x1] = True
                mask &= win
            elif fi <= 156:
                # Entry crossfade frames (f139..151): Nero is only on the extreme left (x < 75)!
                win = np.zeros((H, W), dtype=bool)
                win[250:515, :min(W, max(12, int((fi - 139) * 6.0 + 18)))] = True
                mask &= win
            else:
                # Exit tail (f311..312): extreme right edge
                win = np.zeros((H, W), dtype=bool)
                win[240:520, W - 40:] = True
                mask &= win

            # Explicitly PROTECT the orange floating music note during f148..156!
            if 148 <= fi <= 156:
                is_note = (orig[:, :, 0] > 160) & (orig[:, :, 1] > 50) & (orig[:, :, 1] < 170) & (orig[:, :, 2] < 110)
                note_zone = np.zeros((H, W), dtype=bool)
                note_zone[220:298, 52:125] = True
                mask &= ~(is_note & note_zone)

            # Dilate slightly + soft feather for zero seam around Nero's outline & shadow
            mask_d = dilate_bool(mask, 5)
            alpha_m = box_blur_2d(mask_d.astype(np.float32), r=2)[:, :, None]
            out = np.clip(np.round(f_fl * (1.0 - alpha_m) + clean_bg * alpha_m), 0, 255).astype(np.uint8)

        erased_snap = out.copy() if fi in diag_frames else None

        # Composite whale-chan sprite + contact shadow!
        if fi in placements:
            pose, cx, fy, dx, dy = placements[fi]
            hop_h = max(0.0, float(ground_y - fy))
            # Soft shadow stays on the hallway floor right beneath her feet
            sh_scale = max(0.72, 1.0 - hop_h / 180.0)
            sh_strength = max(0.18, 0.34 - hop_h / 260.0)
            if pose in ("right", "left"):
                sh_cx = cx - 22.0 if pose == "right" else cx + 22.0
                sh_rx = 88.0 * sh_scale
            elif pose == "front":
                sh_cx = cx - 10.0
                sh_rx = 82.0 * sh_scale
            else:
                sh_cx = cx + 10.0
                sh_rx = 82.0 * sh_scale
            draw_floor_shadow(out, sh_cx, ground_y + 1.0, sh_rx, 13.0 * sh_scale, sh_strength)
            alpha_blend_sprite(out, sprites[pose]["rgba"], dx, dy)

            # Re-stamp the orange music note ON TOP if it overlapped whale-chan's hat on entry (f148..155)
            if 148 <= fi <= 155:
                is_note = (orig[:, :, 0] > 175) & (orig[:, :, 1] > 55) & (orig[:, :, 1] < 165) & (orig[:, :, 2] < 105)
                note_zone = np.zeros((H, W), dtype=bool)
                note_zone[220:296, 54:122] = True
                nm = is_note & note_zone
                out[nm] = orig[nm]

        enc.stdin.write(out.tobytes())

        if fi in diag_frames:
            # Make 3-panel zoomed comparison: Original | Erased | Whale-chan
            cx_d = int(round(placements[fi][1])) if fi in placements else 120
            sx0 = max(0, min(W - 360, cx_d - 180))
            sy0 = 200
            sh_d, sw_d = 340, 360
            row = np.concatenate(
                [
                    orig[sy0:sy0 + sh_d, sx0:sx0 + sw_d],
                    erased_snap[sy0:sy0 + sh_d, sx0:sx0 + sw_d],
                    out[sy0:sy0 + sh_d, sx0:sx0 + sw_d],
                ],
                axis=1,
            )
            diag_rows.append(row)

    enc.stdin.close()
    rc = enc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg encode failed with code {rc}")

    # Save diagnostic comparison sheet
    diag_img = np.concatenate(diag_rows, axis=0)
    diag_path = WORK / "verify_comp.png"
    save_png(diag_img, diag_path)
    print(f"Saved diagnostic sheet: {diag_path} (frames={diag_frames})")
    print(f"Saved video-only MP4: {temp_mp4}")


if __name__ == "__main__":
    main()
