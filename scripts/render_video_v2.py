import json
import subprocess
from pathlib import Path
import numpy as np

WORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\video_work")
SPRITE_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\whale_padoru_sprites")
OUT_VIDEO = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru_鲸鱼娘版.mp4")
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
        & (np.abs(signed[:, :, 0] - signed[:, :, 1]) < 30)
        & (np.abs(signed[:, :, 1] - signed[:, :, 2]) < 30)
        & (f_rgb.mean(axis=2) > 40)
    )


def exact_pose_for_frame(fi: int) -> str:
    """Verified frame-accurate pose sequence from switches_sheet.png & Nero mask runs."""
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

    # Exact fading exterior residual from Nero-free frame 138
    a138 = alphas[138]
    bg138 = sample_pano(pano, slope * (138 - 200) + intercept, pad_left)
    ext_resid = np.clip((frames[138].astype(np.float32) - a138 * bg138) / max(1.0 - a138, 1e-3), 0.0, 255.0)

    # Track Nero accurately using hat-top (100% immune to floor shadow!) and body bbox!
    raw_track = {}
    for fi in range(152, 311):
        d = slope * (fi - 200) + intercept
        bg = sample_pano(pano, d, pad_left)
        f = frames[fi].astype(np.float32)
        diff = np.abs(f - bg).max(axis=2)
        fg_all = diff > 30
        fg_all[:200, :] = False
        fg_all[535:, :] = False
        fg_body = fg_all & (~is_floor_shadow(f, bg))
        if fi <= 157:
            is_note = (f[:, :, 0] > 165) & (f[:, :, 1] > 55) & (f[:, :, 1] < 165) & (f[:, :, 2] < 105)
            note_zone = np.zeros((H, W), dtype=bool)
            note_zone[210:300, 52:130] = True
            fg_body &= ~(is_note & note_zone)
        ys, xs = np.where(fg_body)
        if ys.size < 100:
            continue
        mx = int(np.median(xs))
        keep = (xs >= mx - 180) & (xs <= mx + 180)
        ys_b, xs_b = ys[keep], xs[keep]
        x0, x1, y0, y1 = int(xs_b.min()), int(xs_b.max()), int(ys_b.min()), int(ys_b.max())
        # Measure bright red Santa hat top (super clean hop signal!)
        hat_red = fg_body & (f[:, :, 0] > 180) & (f[:, :, 1] < 85) & (f[:, :, 2] < 85)
        hat_red[340:, :] = False
        hys, hxs = np.where(hat_red)
        hat_y0 = int(hys.min()) if hys.size > 30 else y0
        hat_cx = float(0.5 * (hxs.min() + hxs.max())) if hxs.size > 30 else float(0.5 * (x0 + x1))
        # Also body head center (top 145px)
        tys, txs = np.where(fg_body[y0:min(H, y0 + 145), x0:x1 + 1])
        head_cx = float(x0 + 0.5 * (txs.min() + txs.max())) if txs.size > 10 else 0.5 * (x0 + x1)
        clipped = (x0 <= 3) or (x1 >= W - 4)
        raw_track[fi] = {
            "bbox": [x0, y0, x1, y1],
            "head_cx": head_cx,
            "hat_y0": hat_y0,
            "hat_cx": hat_cx,
            "clipped": clipped,
        }

    # Ground hat_y0 baseline from flat sliding frames (f175..200)!
    ground_hat_y0 = float(np.median([raw_track[fi]["hat_y0"] for fi in range(175, 201)]))
    ground_y = 493  # True floor boot contact y (measured in task-159 template matching)
    print(f"Ground hat_y0 baseline = {ground_hat_y0:.1f}, floor boot y = {ground_y}")

    # Check exact hop heights via hat_y0 during f258..308!
    hop_by_frame = {}
    print("Shadow-free hat_y0 hops (f258..308):")
    hop_str = []
    for fi in range(258, 309):
        if fi in raw_track:
            h = max(0.0, ground_hat_y0 - raw_track[fi]["hat_y0"])
            # Filter tiny +-2px hat pose jitter
            if h < 4.0:
                h = 0.0
            hop_by_frame[fi] = h
            hop_str.append(f"{fi}:{int(round(h))}")
    print(" ", " ".join(hop_str))

    # Smooth horizontal velocity segments (using ONLY unclipped frames!)
    # Notice Nero's hat_cx is 100% locked to her head for pose == "right"!
    # Early slide (f168..200) -> fit linear head_cx!
    early_pts = [(fi, raw_track[fi]["head_cx"]) for fi in range(170, 201) if fi in raw_track and not raw_track[fi]["clipped"]]
    e_slope, e_int = np.polyfit([p[0] for p in early_pts], [p[1] for p in early_pts], 1)
    # Spin segment (f201..260) -> linear head_cx gives silky smooth rotation axis with zero jitter!
    spin_pts = [(fi, raw_track[fi]["head_cx"]) for fi in range(201, 261) if fi in raw_track and not raw_track[fi]["clipped"]]
    s_slope, s_int = np.polyfit([p[0] for p in spin_pts], [p[1] for p in spin_pts], 1)
    # Late exit (f261..295) -> linear head_cx!
    late_pts = [(fi, raw_track[fi]["head_cx"]) for fi in range(261, 296) if fi in raw_track and not raw_track[fi]["clipped"]]
    l_slope, l_int = np.polyfit([p[0] for p in late_pts], [p[1] for p in late_pts], 1)

    print(f"Early head_cx: {e_slope:.3f}*f + {e_int:.1f}")
    print(f"Spin  head_cx: {s_slope:.3f}*f + {s_int:.1f}")
    print(f"Late  head_cx: {l_slope:.3f}*f + {l_int:.1f}")

    # Build final silky-smooth placements for every frame 120..335!
    # Also ensure smooth C0 continuity at f200->201 and f260->261!
    placements = {}
    for fi in range(120, 336):
        pose = exact_pose_for_frame(fi)
        if fi <= 200:
            cx = e_slope * fi + e_int
        elif fi <= 260:
            # Exact smooth spin axis (blend slightly at endpoints? Let's check actual values!)
            cx = s_slope * fi + s_int
        else:
            cx = l_slope * fi + l_int
        # Check exact continuity at f200/201 and f260/261
        hop_h = hop_by_frame.get(fi, 0.0)
        fy = ground_y - hop_h
        sp = sprites[pose]
        dx = int(round(cx - sp["head_cx"]))
        dy = int(round(fy - sp["boot_y"]))
        if dx + sp["w"] < 0 or dx >= W:
            continue
        placements[fi] = (pose, cx, fy, hop_h, dx, dy)

    # Check seam jumps at 200->201 and 260->261!
    for f0, f1 in [(200, 201), (260, 261)]:
        print(f"Continuity f{f0}->f{f1}: cx {placements[f0][1]:.1f} -> {placements[f1][1]:.1f} (jump={placements[f1][1]-placements[f0][1]:.1f})")

    # Render video!
    diag_frames = [145, 152, 168, 201, 205, 209, 213, 268, 288, 297, 302]
    diag_rows = []
    temp_mp4 = WORK / "video_only_v2.mp4"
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
            if fi in raw_track:
                bx0, by0, bx1, by1 = raw_track[fi]["bbox"]
                win = np.zeros((H, W), dtype=bool)
                win[max(215, by0 - 15):min(530, max(by1 + 25, ground_y + 22)), max(0, bx0 - 20):min(W, bx1 + 20)] = True
                mask &= win
            elif fi <= 156:
                win = np.zeros((H, W), dtype=bool)
                win[250:515, :min(W, max(12, int((fi - 139) * 6.0 + 18)))] = True
                mask &= win
            else:
                win = np.zeros((H, W), dtype=bool)
                win[240:520, W - 40:] = True
                mask &= win

            # Protect orange floating music note during f148..154!
            if 148 <= fi <= 154:
                is_note = (orig[:, :, 0] > 160) & (orig[:, :, 1] > 50) & (orig[:, :, 1] < 170) & (orig[:, :, 2] < 110)
                note_zone = np.zeros((H, W), dtype=bool)
                note_zone[220:298, 52:125] = True
                mask &= ~(is_note & note_zone)

            mask_d = dilate_bool(mask, 5)
            alpha_m = box_blur_2d(mask_d.astype(np.float32), r=2)[:, :, None]
            out = np.clip(np.round(f_fl * (1.0 - alpha_m) + clean_bg * alpha_m), 0, 255).astype(np.uint8)

        erased_snap = out.copy() if fi in diag_frames else None

        # Composite whale-chan + floor contact shadow!
        if fi in placements:
            pose, cx, fy, hop_h, dx, dy = placements[fi]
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
            draw_floor_shadow(out, sh_cx, ground_y + 1.0, sh_rx, 13.0 * sh_scale, sh_strength)
            alpha_blend_sprite(out, sprites[pose]["rgba"], dx, dy)

            # Re-stamp ONLY the clean visible floating orange music note on f145..151 (when it's clearly above/ahead of hat!)
            if 145 <= fi <= 151:
                is_note = (orig[:, :, 0] > 180) & (orig[:, :, 1] > 60) & (orig[:, :, 1] < 165) & (orig[:, :, 2] < 100)
                note_zone = np.zeros((H, W), dtype=bool)
                note_zone[220:296, 56:122] = True
                nm = is_note & note_zone
                out[nm] = orig[nm]

        enc.stdin.write(out.tobytes())

        if fi in diag_frames:
            cx_d = int(round(placements[fi][1])) if fi in placements else 120
            sx0 = max(0, min(W - 360, cx_d - 180))
            sy0 = 200
            sh_d, sw_d = 340, 360
            diag_rows.append(
                np.concatenate(
                    [
                        orig[sy0:sy0 + sh_d, sx0:sx0 + sw_d],
                        erased_snap[sy0:sy0 + sh_d, sx0:sx0 + sw_d],
                        out[sy0:sy0 + sh_d, sx0:sx0 + sw_d],
                    ],
                    axis=1,
                )
            )

    enc.stdin.close()
    rc = enc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg encode failed with code {rc}")

    save_png(np.concatenate(diag_rows, axis=0), WORK / "verify_comp_v2.png")
    print(f"Saved verify_comp_v2.png and {temp_mp4}")


if __name__ == "__main__":
    main()
