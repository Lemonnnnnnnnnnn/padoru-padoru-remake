import collections
import json
import subprocess
from pathlib import Path
import numpy as np

WORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\video_work")
H, W = 720, 1280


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


def shift_x_linear(img: np.ndarray, dx: float) -> np.ndarray:
    """Shift image horizontally: out[:, x] = img[:, x - dx] (positive dx shifts content right)."""
    h, w = img.shape[:2]
    xs = np.arange(w, dtype=np.float32) - dx
    xs_c = np.clip(xs, 0.0, w - 1.0001)
    x0 = np.floor(xs_c).astype(np.int32)
    x1 = x0 + 1
    f = (xs_c - x0)[None, :, None]
    out = img[:, x0, :].astype(np.float32) * (1.0 - f) + img[:, x1, :].astype(np.float32) * f
    return out


def sample_pano(pano: np.ndarray, x_offset: float, pano_pad_left: int) -> np.ndarray:
    """Sample a 1280x720 view where pano[:, pano_pad_left + x_offset] maps to out[:, 0]."""
    pw = pano.shape[1]
    xs = np.arange(W, dtype=np.float32) + pano_pad_left + x_offset
    xs_c = np.clip(xs, 0.0, pw - 1.0001)
    x0 = np.floor(xs_c).astype(np.int32)
    x1 = x0 + 1
    f = (xs_c - x0)[None, :, None]
    return pano[:, x0, :].astype(np.float32) * (1.0 - f) + pano[:, x1, :].astype(np.float32) * f


def find_subpixel_offset(ref_band: np.ndarray, cur_band: np.ndarray, init_dx: float) -> tuple[float, float]:
    """Find shift dx such that shift_x_linear(cur_band, dx) ≈ ref_band on inner columns."""
    margin = 60
    r = ref_band[:, margin:W - margin, :].astype(np.float32)
    best_e = 1e9
    best_d = init_dx
    # Coarse +-3px step 0.5
    for k in range(-6, 7):
        d = init_dx + k * 0.5
        s = shift_x_linear(cur_band, d)[:, margin:W - margin, :]
        e = float(np.abs(r - s).mean())
        if e < best_e:
            best_e = e
            best_d = d
    # Fine +-0.5px step 0.05
    cd = best_d
    for k in range(-10, 11):
        d = cd + k * 0.05
        s = shift_x_linear(cur_band, d)[:, margin:W - margin, :]
        e = float(np.abs(r - s).mean())
        if e < best_e:
            best_e = e
            best_d = d
    return round(best_d, 3), round(best_e, 3)


def main():
    data = np.fromfile(WORK / "frames_rgb24.raw", dtype=np.uint8)
    n = data.size // (H * W * 3)
    frames = data.reshape((n, H, W, 3))

    # Step 1: Use the verified subpixel linear pan fit (max_resid = 0.338 px across 155..339!)
    slope = 0.31843
    intercept = -0.00537
    dx_by_frame = {i: float(slope * (i - 200) + intercept) for i in range(90, n)}
    print(f"Using linear pan fit: dx(i) = {slope:.5f} * (i - 200) + {intercept:.5f}")

    # Step 2: Build panoramic hallway background aligned to frame 200 coords
    pad_left = 40
    pad_right = 80
    pw = W + pad_left + pad_right
    sample_idx = list(range(155, 339, 6))
    stack = np.full((len(sample_idx), H, pw, 3), np.nan, dtype=np.float32)
    for si, fi in enumerate(sample_idx):
        d = dx_by_frame[fi]
        pxs = np.arange(pw, dtype=np.float32) - pad_left - d
        valid = (pxs >= 0.0) & (pxs <= W - 1.0001)
        pxs_v = pxs[valid]
        x0 = np.floor(pxs_v).astype(np.int32)
        x1 = x0 + 1
        frac = (pxs_v - x0)[None, :, None]
        f_cur = frames[fi].astype(np.float32)
        view = stack[si]
        view[:, valid, :] = f_cur[:, x0, :] * (1.0 - frac) + f_cur[:, x1, :] * frac
    pano = np.nanmedian(stack, axis=0)
    # Fill any tiny edge NaNs by clamping nearest valid column
    for px in range(pw):
        if np.isnan(pano[0, px, 0]):
            if px < pad_left:
                pass
    # Fill left NaNs from first valid col, right NaNs from last valid col
    valid_cols = np.where(~np.isnan(pano[0, :, 0]))[0]
    pano[:, :valid_cols[0], :] = pano[:, valid_cols[0]:valid_cols[0] + 1, :]
    pano[:, valid_cols[-1] + 1:, :] = pano[:, valid_cols[-1]:valid_cols[-1] + 1, :]
    pano_u8 = np.clip(np.round(pano), 0, 255).astype(np.uint8)
    save_png(pano_u8, WORK / "hallway_pano.png")
    print(f"Saved hallway panorama: {pw}x{H}, valid_cols={valid_cols[0]}..{valid_cols[-1]}")

    # Check residual against clean pano on empty frame 330 and frame 160 (ignoring Nero)
    for fi in [156, 200, 260, 315, 330, 338]:
        bg_i = sample_pano(pano, dx_by_frame[fi], pad_left)
        err = np.abs(frames[fi].astype(np.float32) - bg_i)
        # Print median err (ignores Nero!) and 90th percentile
        print(f"  pano vs f{fi}: top_mean={err[:170].mean():.2f}, all_median={np.median(err):.2f}, p95={np.percentile(err, 95):.2f}")

    # Step 3: Solve crossfade alpha(i) for frames 95..156 using exterior building (frame 85) and hallway pano!
    # Check if exterior building is static (80..95)
    ext_ref = frames[80].astype(np.float32)
    for fi in [70, 75, 80, 85, 90, 95]:
        print(f"  ext f{fi} vs f80: mean={np.abs(frames[fi].astype(np.float32)-ext_ref).mean():.2f}")

    alphas = {}
    print("Crossfade alpha fit (frames 90..160):")
    for fi in range(90, 162):
        bg_i = sample_pano(pano, dx_by_frame.get(fi, float(slope * (fi - 200) + intercept)), pad_left)
        # Fit frame ≈ (1-a)*ext + a*bg on top band y=0..200 and right side x=350..1280 (avoids Nero entering on left!)
        E = ext_ref[:200, 350:, :].ravel()
        B = bg_i[:200, 350:, :].ravel()
        F = frames[fi, :200, 350:, :].astype(np.float32).ravel()
        denom = np.dot(B - E, B - E)
        a = float(np.clip(np.dot(F - E, B - E) / denom, 0.0, 1.0)) if denom > 1 else 1.0
        recon = (1.0 - a) * E + a * B
        err = float(np.abs(F - recon).mean())
        alphas[fi] = a
        if fi % 5 == 0 or (128 <= fi <= 156 and fi % 2 == 0):
            print(f"  f{fi:3d}: alpha={a:.4f}, resid={err:.2f}")

    # Step 4: Check Nero silhouette & exact bounding boxes across 120..339!
    # Using clean_bg = (1 - a) * ext_ref + a * pano_at(i)
    tracks = {}
    for fi in range(120, n):
        d = dx_by_frame[fi]
        a = alphas.get(fi, 1.0)
        bg_i = sample_pano(pano, d, pad_left)
        if a < 0.999:
            clean = (1.0 - a) * ext_ref + a * bg_i
        else:
            clean = bg_i
        diff = np.abs(frames[fi].astype(np.float32) - clean)
        max_d = diff.max(axis=2)
        # Look for body pixels (strong diff > 35 in y=200..600)
        fg = max_d[200:600, :] > 35
        if fg.sum() < 40:
            continue
        # Connected components to separate Nero from the floating orange musical note!
        ys_raw, xs_raw = np.where(fg)
        y0_c = max(0, int(ys_raw.min()))
        y1_c = min(400, int(ys_raw.max()) + 1)
        x0_c = max(0, int(xs_raw.min()))
        x1_c = min(W, int(xs_raw.max()) + 1)
        sub = fg[y0_c:y1_c, x0_c:x1_c]
        sh, sw = sub.shape
        vis = np.zeros((sh, sw), dtype=bool)
        comps = []
        for y in range(sh):
            for x in range(sw):
                if sub[y, x] and not vis[y, x]:
                    q = collections.deque([(y, x)])
                    vis[y, x] = True
                    pts = []
                    while q:
                        cy, cx = q.popleft()
                        pts.append((cy, cx))
                        if cy > 0 and sub[cy - 1, cx] and not vis[cy - 1, cx]:
                            vis[cy - 1, cx] = True
                            q.append((cy - 1, cx))
                        if cy + 1 < sh and sub[cy + 1, cx] and not vis[cy + 1, cx]:
                            vis[cy + 1, cx] = True
                            q.append((cy + 1, cx))
                        if cx > 0 and sub[cy, cx - 1] and not vis[cy, cx - 1]:
                            vis[cy, cx - 1] = True
                            q.append((cy, cx - 1))
                        if cx + 1 < sw and sub[cy, cx + 1] and not vis[cy, cx + 1]:
                            vis[cy, cx + 1] = True
                            q.append((cy, cx + 1))
                    if len(pts) >= 20:
                        py = [p[0] + y0_c + 200 for p in pts]
                        px = [p[1] + x0_c for p in pts]
                        comps.append({
                            "area": len(pts),
                            "x0": min(px), "x1": max(px),
                            "y0": min(py), "y1": max(py),
                        })
        if not comps:
            continue
        comps.sort(key=lambda c: c["area"], reverse=True)
        # Main body is largest component (plus any adjacent small parts like foot/sack pieces within 30px)
        main_c = comps[0]
        # Keep non-note components (note is small orange-red & above/right during entry)
        body_x0, body_x1, body_y0, body_y1 = main_c["x0"], main_c["x1"], main_c["y0"], main_c["y1"]
        notes = []
        for c in comps[1:]:
            # Check if far above or detached right/left music note
            if c["y1"] < body_y0 + 80 and c["area"] < 1500 and c["x0"] > body_x1 - 30:
                notes.append(c)
            elif c["y1"] < 380 and c["area"] < 900 and fi < 160:
                notes.append(c)
            elif (c["x0"] <= body_x1 + 15 and c["x1"] >= body_x0 - 15 and c["y0"] <= body_y1 + 15 and c["y1"] >= body_y0 - 15):
                body_x0 = min(body_x0, c["x0"])
                body_x1 = max(body_x1, c["x1"])
                body_y0 = min(body_y0, c["y0"])
                body_y1 = max(body_y1, c["y1"])
        # Separate shadow pixels (low sat dark gray floor tint below body y)
        # Actually record both full bbox (with shadow) and chromatic/dark body bbox!
        tracks[fi] = {
            "dx": round(d, 3),
            "alpha": round(a, 4),
            "area": int(main_c["area"]),
            "bbox": [body_x0, body_y0, body_x1, body_y1],
            "notes": notes,
            "n_comps": len(comps),
        }

    f_keys = sorted(tracks.keys())
    print(f"\nDetected Nero on {len(f_keys)} frames: {f_keys[0]}..{f_keys[-1]}")
    for fi in f_keys[:15]:
        print(f"  f{fi:3d}: {tracks[fi]}")
    print("  ...")
    for fi in f_keys[len(f_keys)//2 - 5:len(f_keys)//2 + 5]:
        print(f"  f{fi:3d}: {tracks[fi]}")
    print("  ...")
    for fi in f_keys[-15:]:
        print(f"  f{fi:3d}: {tracks[fi]}")

    meta = {
        "slope": float(slope),
        "intercept": float(intercept),
        "pad_left": pad_left,
        "pad_right": pad_right,
        "alphas": {str(k): v for k, v in alphas.items()},
        "dx_by_frame": {str(k): v for k, v in dx_by_frame.items()},
        "tracks": {str(k): v for k, v in tracks.items()},
    }
    (WORK / "track_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
