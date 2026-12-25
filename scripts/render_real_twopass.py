import json
import subprocess
from pathlib import Path
import numpy as np

WORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\video_work")
RWORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\real_work")
OUT_DIR = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\real_padoru_stickers")
ORIG_VIDEO = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru !原版.mp4")
OUT_720 = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru_真人换头反转版.mp4")
OUT_360 = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru_真人换头反转版_低分辨率360p.mp4")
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


def load_head_assets():
    mh = load_png(OUT_DIR / "main_head_final.png", "rgba")
    bh_r = load_png(OUT_DIR / "bag_head_horiz_right.png", "rgba")
    bh_l = load_png(OUT_DIR / "bag_head_horiz_left.png", "rgba")
    hat = load_png(OUT_DIR / "santa_hat_clean.png", "rgba")

    mh_w = 98
    mh_r = resize_rgba(mh, mh_w, int(round(mh.shape[0] * mh_w / mh.shape[1])))
    mh_l = mh_r[:, ::-1, :].copy()
    hat_w = 138
    hat_r = resize_rgba(hat, hat_w, int(round(hat.shape[0] * hat_w / hat.shape[1])))
    hat_l = hat_r[:, ::-1, :].copy()
    bw = 82
    bag_r = resize_rgba(bh_r, bw, int(round(bh_r.shape[0] * bw / bh_r.shape[1])))
    bag_l = resize_rgba(bh_l, bw, int(round(bh_l.shape[0] * bw / bh_l.shape[1])))
    return mh_r, mh_l, hat_r, hat_l, bag_r, bag_l


def main():
    mh_r, mh_l, hat_r, hat_l, bag_r, bag_l = load_head_assets()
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

    def render_single_frame(fi: int, show_bag_head: bool) -> np.ndarray:
        orig = frames[fi]
        out = orig.copy()
        if fi in track_cx and 139 <= fi <= 315:
            pose = exact_pose_for_frame(fi)
            cx, fy = track_cx[fi], track_fy[fi]
            collar_y = int(round(fy - 86.0))
            bg_hall = sample_pano(pano, slope * (fi - 200) + intercept, pad_left)
            a = alphas.get(fi, 1.0)
            clean_bg = np.clip((1.0 - a) * ext_resid + a * bg_hall, 0.0, 255.0) if (fi <= 154 and a < 0.992) else bg_hall

            erase = np.zeros((H, W), dtype=bool)
            hx0 = 0 if fi <= 158 else max(0, int(round(cx - 108)))
            hx1 = min(W, int(round(cx + 108)))
            hy0 = max(0, int(round(fy - 255)))
            hy1 = min(H, int(round(collar_y + 8)))
            erase[hy0:hy1, hx0:hx1] = True
            f_fl = orig.astype(np.float32)
            diff_bg = np.abs(f_fl - clean_bg).max(axis=2)
            erase &= (diff_bg > 18)
            if 140 <= fi <= 155:
                erase[hy0:hy1, :min(W, 25)] |= (orig[hy0:hy1, :min(W, 25), 0].astype(np.int16) - orig[hy0:hy1, :min(W, 25), 1].astype(np.int16) > 80)
            if 148 <= fi <= 154:
                is_note = (orig[:, :, 0] > 160) & (orig[:, :, 1] > 50) & (orig[:, :, 1] < 170) & (orig[:, :, 2] < 110)
                nz = np.zeros((H, W), dtype=bool); nz[220:298, 52:125] = True
                erase &= ~(is_note & nz)
            alpha_m = box_blur_2d(dilate_bool(erase, 4).astype(np.float32), r=2)[:, :, None]
            out = np.clip(np.round(f_fl * (1.0 - alpha_m) + clean_bg * alpha_m), 0, 255).astype(np.uint8)

            if show_bag_head:
                if pose == "right":
                    bag_sp, bx, by = bag_r, int(round(cx - 72 - bag_r.shape[1] * 0.5)), int(round(fy - 36 - bag_r.shape[0] * 0.5))
                elif pose == "front":
                    bag_sp, bx, by = bag_r, int(round(cx - 52 - bag_r.shape[1] * 0.5)), int(round(fy - 45 - bag_r.shape[0] * 0.5))
                elif pose == "left":
                    bag_sp, bx, by = bag_l, int(round(cx + 72 - bag_l.shape[1] * 0.5)), int(round(fy - 36 - bag_l.shape[0] * 0.5))
                else:
                    bag_sp, bx, by = bag_l, int(round(cx + 48 - bag_l.shape[1] * 0.5)), int(round(fy - 43 - bag_l.shape[0] * 0.5))
                alpha_blend(out, bag_sp, bx, by)

            # Tough-guy real head (deadpan stares at viewer even on back pose!)
            if pose == "back":
                hd_sp, ht_sp = mh_r, hat_r
                hx, htx = int(round(cx - hd_sp.shape[1] * 0.5)), int(round(cx - ht_sp.shape[1] * 0.44))
            elif pose == "left":
                hd_sp, ht_sp = mh_l, hat_l
                hx, htx = int(round(cx - hd_sp.shape[1] * 0.52)), int(round(cx - ht_sp.shape[1] * 0.58))
            elif pose == "front":
                hd_sp, ht_sp = mh_r, hat_r
                hx, htx = int(round(cx - hd_sp.shape[1] * 0.5)), int(round(cx - ht_sp.shape[1] * 0.44))
            else:
                hd_sp, ht_sp = mh_r, hat_r
                hx, htx = int(round(cx - hd_sp.shape[1] * 0.48)), int(round(cx - ht_sp.shape[1] * 0.42))
            hy = int(round(collar_y - hd_sp.shape[0] + 24))
            hty = int(round(hy - ht_sp.shape[0] * 0.58))
            alpha_blend(out, hd_sp, hx, hy)
            alpha_blend(out, ht_sp, htx, hty)

            if 145 <= fi <= 151:
                is_note = (orig[:, :, 0] > 180) & (orig[:, :, 1] > 60) & (orig[:, :, 1] < 165) & (orig[:, :, 2] < 100)
                nz = np.zeros((H, W), dtype=bool); nz[220:296, 56:122] = True
                out[is_note & nz] = orig[is_note & nz]
        return out

    def render_pass2_frame(fi: int) -> np.ndarray:
        """Pass 2 (Right -> Left): flip ONLY the character body+sack onto the UNFLIPPED seamless empty hallway frames[339]!"""
        orig = frames[fi]
        # Keep the exact final empty hallway frame frames[339] unflipped (ZERO jump cut at f339->f340, f473->f474, f649->f650!)
        p2_bg = frames[n - 1].copy()

        if fi < 140 or fi not in track_cx or fi > 315:
            return p2_bg

        pose = exact_pose_for_frame(fi)
        bg_hall = sample_pano(pano, slope * (fi - 200) + intercept, pad_left)
        a = alphas.get(fi, 1.0)
        clean_bg = np.clip((1.0 - a) * ext_resid + a * bg_hall, 0.0, 255.0) if (fi <= 154 and a < 0.992) else bg_hall

        cx, fy = track_cx[fi], track_fy[fi]
        collar_y = int(round(fy - 86.0))
        f_fl = orig.astype(np.float32)
        diff_bg = np.abs(f_fl - clean_bg).max(axis=2)

        # Keep Nero's body + white gift sack + floor shadow (exclude Nero's head above collar_y + 8)
        fg_mask = diff_bg > 20.0
        fg_mask[:215, :] = False; fg_mask[525:, :] = False
        # Exclude Nero's head region
        hx0 = 0 if fi <= 158 else max(0, int(round(cx - 108)))
        hx1 = min(W, int(round(cx + 108)))
        hy0 = max(0, int(round(fy - 255)))
        hy1 = min(H, int(round(collar_y + 8)))
        fg_mask[hy0:hy1, hx0:hx1] = False
        # Also restrict strictly around Nero's body+sack x-range to exclude stray noise
        bx0 = max(0, int(round(cx - 155)))
        bx1 = min(W, int(round(cx + 155)))
        keep_win = np.zeros((H, W), dtype=bool)
        keep_win[max(215, collar_y - 6):min(525, int(GROUND_Y) + 22), bx0:bx1] = True
        fg_mask &= keep_win

        # Soft edge alpha for Nero's body + white sack + floor shadow
        alpha_body = np.clip(box_blur_2d(dilate_bool(fg_mask, 1).astype(np.float32), r=1) * 1.1 - 0.05, 0.0, 1.0)
        # Flip ONLY the extracted character body+sack+shadow, NEVER flip the hallway background!
        body_rgb = np.clip((f_fl - (1.0 - a) * ext_resid) / max(a, 0.2), 0.0, 255.0) if (fi <= 154 and a < 0.992) else f_fl
        body_m = body_rgb[:, ::-1, :]
        alpha_m = alpha_body[:, ::-1, None]
        out = np.clip(np.round(p2_bg.astype(np.float32) * (1.0 - alpha_m) + body_m * alpha_m), 0, 255).astype(np.uint8)
        mcx = (W - 1) - cx  # mirrored horizontal center!

        # Mirrored pose for placing smiling head & tough-guy head + Santa hat!
        if pose == "right":
            # Mirrored right-facing -> now facing LEFT, sack on RIGHT!
            bag_sp, bx, by = bag_l, int(round(mcx + 72 - bag_l.shape[1] * 0.5)), int(round(fy - 36 - bag_l.shape[0] * 0.5))
            hd_sp, ht_sp = mh_l, hat_l
            hx, htx = int(round(mcx - hd_sp.shape[1] * 0.52)), int(round(mcx - ht_sp.shape[1] * 0.58))
        elif pose == "left":
            # Mirrored left-facing -> now facing RIGHT, sack on LEFT!
            bag_sp, bx, by = bag_r, int(round(mcx - 72 - bag_r.shape[1] * 0.5)), int(round(fy - 36 - bag_r.shape[0] * 0.5))
            hd_sp, ht_sp = mh_r, hat_r
            hx, htx = int(round(mcx - hd_sp.shape[1] * 0.48)), int(round(mcx - ht_sp.shape[1] * 0.42))
        elif pose == "front":
            # Mirrored front -> sack now on RIGHT!
            bag_sp, bx, by = bag_l, int(round(mcx + 52 - bag_l.shape[1] * 0.5)), int(round(fy - 45 - bag_l.shape[0] * 0.5))
            hd_sp, ht_sp = mh_r, hat_r
            hx, htx = int(round(mcx - hd_sp.shape[1] * 0.5)), int(round(mcx - ht_sp.shape[1] * 0.44))
        else:  # back
            # Mirrored back -> sack now on LEFT, tough guy STILL stares straight at viewer!
            bag_sp, bx, by = bag_r, int(round(mcx - 48 - bag_r.shape[1] * 0.5)), int(round(fy - 43 - bag_r.shape[0] * 0.5))
            hd_sp, ht_sp = mh_r, hat_r
            hx, htx = int(round(mcx - hd_sp.shape[1] * 0.5)), int(round(mcx - ht_sp.shape[1] * 0.44))

        alpha_blend(out, bag_sp, bx, by)
        hy = int(round(collar_y - hd_sp.shape[0] + 24))
        hty = int(round(hy - ht_sp.shape[0] * 0.58))
        alpha_blend(out, hd_sp, hx, hy)
        alpha_blend(out, ht_sp, htx, hty)
        return out

    temp_mp4 = RWORK / "twopass_video_only.mp4"
    enc = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
            "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
            str(temp_mp4),
        ],
        stdin=subprocess.PIPE,
    )

    gap_frames = 60  # 2.00s calm suspenseful pause between the two full music tracks
    snaps_p1 = {}
    snaps_p2 = {}

    # Pass 1: f0..339 (11.333s, Left -> Right, PURE WHITE SACK!)
    for fi in range(n):
        fr = render_single_frame(fi, show_bag_head=False)
        enc.stdin.write(fr.tobytes())
        if fi in (180, 209, 268):
            snaps_p1[fi] = fr.copy()

    # Empty blue hallway pause (exact frames[339] -> ZERO jump cut, 0.000 diff!)
    hold_bytes = frames[n - 1].tobytes()
    for _ in range(gap_frames):
        enc.stdin.write(hold_bytes)

    # Pass 2: f0..339 (11.333s, FULL 2nd track! Quiet hallway intro f0..139, then Right -> Left mirrored w/ smiling head in sack!)
    for fi in range(n):
        fr = render_pass2_frame(fi)
        enc.stdin.write(fr.tobytes())
        if fi in (180, 209, 268):
            snaps_p2[fi] = fr.copy()

    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("twopass encode failed")

    # Build verification contact sheet (Row 1: Pass 1 L->R white sack; Row 2: Pass 2 R->L real head in sack!)
    r1 = np.concatenate([snaps_p1[k][200:540, ::2] for k in (180, 209, 268)], axis=1)
    r2 = np.concatenate([snaps_p2[k][200:540, ::2] for k in (180, 209, 268)], axis=1)
    div = np.full((4, r1.shape[1], 3), 255, dtype=np.uint8)
    save_png(np.concatenate([r1, div, r2], axis=0), RWORK / "verify_twopass.png")

    # Build FULL dual audio: [full 11.333s track 1] + [2.000s pure silence] + [full 11.333s track 2]
    temp_audio = RWORK / "twopass_audio.m4a"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(ORIG_VIDEO),
            "-filter_complex",
            "[0:a]atrim=0:11.3333,asetpts=PTS-STARTPTS[a1];"
            "anullsrc=r=44100:cl=stereo:d=2.0[sil];"
            "[0:a]atrim=0:11.3333,asetpts=PTS-STARTPTS[a2];"
            "[a1][sil][a2]concat=n=3:v=0:a=1[aout]",
            "-map", "[aout]", "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            str(temp_audio),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(temp_mp4), "-i", str(temp_audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c", "copy", "-movflags", "+faststart", "-shortest",
            str(OUT_720),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(OUT_720),
            "-vf", "scale=640:360:flags=bilinear",
            "-c:v", "libx264", "-preset", "slow", "-crf", "24", "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart",
            str(OUT_360),
        ],
        check=True,
    )
    for p in (OUT_720, OUT_360):
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "null", "-"], check=True)
        print(f"Verified OK: {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
