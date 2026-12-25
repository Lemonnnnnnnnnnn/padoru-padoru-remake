import json
import subprocess
from pathlib import Path
import numpy as np

WORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\video_work")
H, W = 720, 1280


def load_png_rgb(path: Path) -> np.ndarray:
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
        text=True,
    ).strip()
    pw, ph = map(int, probe.split("x"))
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return np.frombuffer(raw, dtype=np.uint8).reshape((ph, pw, 3)).copy()


def sample_pano(pano: np.ndarray, x_offset: float, pad_left: int) -> np.ndarray:
    pw = pano.shape[1]
    xs = np.arange(W, dtype=np.float32) + pad_left + x_offset
    xs_c = np.clip(xs, 0.0, pw - 1.0001)
    x0 = np.floor(xs_c).astype(np.int32)
    x1 = x0 + 1
    f = (xs_c - x0)[None, :, None]
    return pano[:, x0, :].astype(np.float32) * (1.0 - f) + pano[:, x1, :].astype(np.float32) * f


def is_floor_shadow(f_rgb, bg_rgb):
    signed = bg_rgb - f_rgb
    return (
        (signed[:, :, 0] > 8) & (signed[:, :, 1] > 8) & (signed[:, :, 2] > 8)
        & (np.abs(signed[:, :, 0] - signed[:, :, 1]) < 30)
        & (np.abs(signed[:, :, 1] - signed[:, :, 2]) < 30)
        & (f_rgb.mean(axis=2) > 40)
    )


def main():
    meta = json.loads((WORK / "track_meta.json").read_text(encoding="utf-8"))
    slope, intercept, pad_left = meta["slope"], meta["intercept"], meta["pad_left"]
    data = np.fromfile(WORK / "frames_rgb24.raw", dtype=np.uint8)
    n = data.size // (H * W * 3)
    frames = data.reshape((n, H, W, 3))
    pano = load_png_rgb(WORK / "hallway_pano_clean.png").astype(np.float32)

    # Measure EXACT per-frame Nero position + velocity + pose check + red hat center + dress center
    # Also measure our v2 video's actual whale position!
    v2_data = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru_鲸鱼娘版.mp4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    v2_frames = np.frombuffer(v2_data, dtype=np.uint8).reshape((n, H, W, 3))

    print(f"{'f':>3} | {'N_x0':>4} {'N_x1':>4} {'N_hcx':>6} {'N_vx':>5} {'N_hy0':>5} | {'W_hcx':>6} {'W_hy0':>5} | {'dX':>6} {'dY':>5} | {'N_w':>3} {'N_h':>3}")
    prev_nx = None
    for fi in range(145, 311):
        d = slope * (fi - 200) + intercept
        bg = sample_pano(pano, d, pad_left)
        f = frames[fi].astype(np.float32)
        wf = v2_frames[fi].astype(np.float32)

        def stats(img):
            fg = (np.abs(img - bg).max(axis=2) > 32) & (~is_floor_shadow(img, bg))
            fg[:200, :] = False
            fg[535:, :] = False
            if fi <= 156:
                is_note = (img[:, :, 0] > 165) & (img[:, :, 1] > 55) & (img[:, :, 1] < 165) & (img[:, :, 2] < 105)
                nz = np.zeros((H, W), dtype=bool)
                nz[210:300, 52:130] = True
                fg &= ~(is_note & nz)
            ys, xs = np.where(fg)
            if ys.size < 100:
                return None
            mx = int(np.median(xs))
            keep = (xs >= mx - 180) & (xs <= mx + 180)
            ys, xs = ys[keep], xs[keep]
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            red_hat = fg & (img[:, :, 0] > 180) & (img[:, :, 1] < 85) & (img[:, :, 2] < 85)
            red_hat[340:, :] = False
            hys, hxs = np.where(red_hat)
            hcx = float(0.5 * (hxs.min() + hxs.max())) if hxs.size > 30 else 0.5 * (x0 + x1)
            hy0 = int(hys.min()) if hys.size > 30 else y0
            return x0, x1, hcx, hy0, x1 - x0 + 1, y1 - y0 + 1

        ns = stats(f)
        ws = stats(wf)
        if ns is None:
            continue
        nx0, nx1, nhcx, nhy0, nw, nh = ns
        whcx, why0 = (ws[2], ws[3]) if ws else (-1, -1)
        vx = nhcx - prev_nx if prev_nx is not None else 0.0
        prev_nx = nhcx
        dx = whcx - nhcx if ws else 0.0
        dy = why0 - nhy0 if ws else 0
        # Print every frame around transitions, spins, and hops (every 2 frames overall)
        if fi in range(145, 311, 2) or abs(dx) > 12 or abs(dy) > 12 or abs(vx) > 25:
            print(f"{fi:3d} | {nx0:4d} {nx1:4d} {nhcx:6.1f} {vx:5.1f} {nhy0:5d} | {whcx:6.1f} {why0:5d} | {dx:6.1f} {dy:5d} | {nw:3d} {nh:3d}")

    # Also build a side-by-side animated comparison strip (top row = original, bottom row = v2) for f195..220 and f258..295!
    def save_comp(fs, name):
        rows = []
        for fi in fs:
            # crop 1280x280 hallway strip (y=230..510)
            a = frames[fi, 230:510, ::2]
            b = v2_frames[fi, 230:510, ::2]
            # stack horizontally? No vertically with thin white divider
            div = np.full((2, a.shape[1], 3), 255, dtype=np.uint8)
            rows.append(np.concatenate([a, div, b], axis=0))
        # Tile 4 cols
        cols = 2
        while len(rows) % cols != 0:
            rows.append(np.zeros_like(rows[0]))
        grid = np.concatenate(
            [np.concatenate(rows[r*cols:(r+1)*cols], axis=1) for r in range(len(rows)//cols)],
            axis=0,
        )
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{grid.shape[1]}x{grid.shape[0]}", "-i", "-", "-frames:v", "1", str(WORK / name)],
            input=grid.tobytes(), check=True,
        )

    save_comp([155, 165, 175, 185, 195, 200, 201, 205, 209, 213, 263, 268, 273, 278, 288, 298], "motion_diff_sheet.png")


if __name__ == "__main__":
    main()
