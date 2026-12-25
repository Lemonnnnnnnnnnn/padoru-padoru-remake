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


def main():
    meta = json.loads((WORK / "track_meta.json").read_text(encoding="utf-8"))
    slope, intercept, pad_left = meta["slope"], meta["intercept"], meta["pad_left"]
    data = np.fromfile(WORK / "frames_rgb24.raw", dtype=np.uint8)
    n = data.size // (H * W * 3)
    frames = data.reshape((n, H, W, 3))
    pano = load_png_rgb(WORK / "hallway_pano_clean.png").astype(np.float32)

    # 1. Check exact entry f138..160 red hat rightmost edge (exclude orange music note)
    print("=== ENTRY f138..160 (red Santa hat & body right edge) ===")
    for fi in range(138, 161):
        f = frames[fi].astype(np.int16)
        # Hat red strictly (not orange note: red has G < 65, B < 65)
        hat = (f[260:335, :160, 0] > 180) & (f[260:335, :160, 1] < 65) & (f[260:335, :160, 2] < 65)
        dress = (f[380:465, :160, 0] > 180) & (f[380:465, :160, 1] < 65) & (f[380:465, :160, 2] < 65)
        hy, hx = np.where(hat)
        dy, dx = np.where(dress)
        hx1 = int(hx.max()) if hx.size > 0 else -1
        dx1 = int(dx.max()) if dx.size > 0 else -1
        hy0 = int(hy.min()) + 260 if hy.size > 0 else -1
        print(f"  f{fi:3d}: hat_x1={hx1:3d} hat_y0={hy0:3d} dress_x1={dx1:3d}")

    # 2. Check EVERY frame f198..265 (spin!) exact unshadowed x0, x1, hat_y0, and duplicate-frame check!
    print("\n=== SPIN f198..265 ===")
    def get_box(fi):
        d = slope * (fi - 200) + intercept
        bg = sample_pano(pano, d, pad_left)
        f = frames[fi].astype(np.float32)
        signed = bg - f
        is_sh = (signed[:,:,0]>8)&(signed[:,:,1]>8)&(signed[:,:,2]>8)&(np.abs(signed[:,:,0]-signed[:,:,1])<30)&(np.abs(signed[:,:,1]-signed[:,:,2])<30)&(f.mean(axis=2)>40)
        fg = (np.abs(f - bg).max(axis=2) > 35) & (~is_sh)
        fg[:215, :] = False
        fg[510:, :] = False
        ys, xs = np.where(fg)
        if ys.size < 100:
            return None
        mx = int(np.median(xs))
        keep = np.abs(xs - mx) < 180
        ys, xs = ys[keep], xs[keep]
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        # Dress red bottom y & true hat top y (strictly y < 325!)
        hat = fg & (f[:,:,0]>180) & (f[:,:,1]<65) & (f[:,:,2]<65)
        hat[325:, :] = False
        hys, hxs = np.where(hat)
        hy0 = int(hys.min()) if hys.size > 20 else y0
        # Also boot y (exclude white shadow area: dark pixels near middle!)
        return x0, x1, y0, y1, hy0, int(ys.size)

    prev = None
    for fi in range(198, 265):
        b = get_box(fi)
        if b is None:
            continue
        x0, x1, y0, y1, hy0, area = b
        dx0 = x0 - prev[0] if prev else 0
        dx1 = x1 - prev[1] if prev else 0
        # Check exact frame-to-frame pixel similarity to detect held duplicate frames
        same_note = "HOLD!" if (prev and dx0 == 0 and dx1 == 0) else ""
        print(f"  f{fi:3d}: x={x0:4d}..{x1:4d} (w={x1-x0+1:3d}) dx=({dx0:+3d},{dx1:+3d}) y={y0:3d}..{y1:3d} hy0={hy0:3d} {same_note}")
        prev = b

    # 3. Check f140..157 vs f261..310 — check if Nero pauses on a frame, tilts, or scales!
    print("\n=== EXIT f295..312 ===")
    prev = None
    for fi in range(295, 312):
        b = get_box(fi)
        if b is None:
            continue
        x0, x1, y0, y1, hy0, area = b
        dx0 = x0 - prev[0] if prev else 0
        print(f"  f{fi:3d}: x={x0:4d}..{x1:4d} dx0={dx0:+3d} y={y0:3d}..{y1:3d} hy0={hy0:3d}")
        prev = b

    # 4. Also check if Nero's sprite height changes (squash & stretch!) during hops f260..305!
    print("\n=== HOP HEIGHT & SQUASH CHECK f260..305 ===")
    for fi in range(260, 306):
        b = get_box(fi)
        if b is None:
            continue
        x0, x1, y0, y1, hy0, area = b
        print(f"  f{fi:3d}: w={x1-x0+1:3d} h={y1-y0+1:3d} y0={y0:3d} hy0={hy0:3d} y1={y1:3d} area={area}")


if __name__ == "__main__":
    main()
