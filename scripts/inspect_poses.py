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


def sample_pano(pano: np.ndarray, x_offset: float, pano_pad_left: int) -> np.ndarray:
    pw = pano.shape[1]
    xs = np.arange(W, dtype=np.float32) + pano_pad_left + x_offset
    xs_c = np.clip(xs, 0.0, pw - 1.0001)
    x0 = np.floor(xs_c).astype(np.int32)
    x1 = x0 + 1
    f = (xs_c - x0)[None, :, None]
    return pano[:, x0, :].astype(np.float32) * (1.0 - f) + pano[:, x1, :].astype(np.float32) * f


def main():
    meta = json.loads((WORK / "track_meta.json").read_text(encoding="utf-8"))
    pano = load_png_rgb(WORK / "hallway_pano.png").astype(np.float32)
    pad_left = meta["pad_left"]
    slope, intercept = meta["slope"], meta["intercept"]
    data = np.fromfile(WORK / "frames_rgb24.raw", dtype=np.uint8)
    n = data.size // (H * W * 3)
    frames = data.reshape((n, H, W, 3))

    # Build 4 pose templates from verified clean frames!
    # We know:
    # - 210: back? Let's check exact poses for 205..245 by dumping a labeled contact sheet first
    # Actually let's detect pose-switch frames automatically via frame-to-frame shifted mask IoU!
    print("Detecting exact Nero entry (f125..156) using red/orange color detector:")
    for fi in range(125, 157):
        f = frames[fi].astype(np.int16)
        # Bright red/orange of Santa hat or music note on left x=0..250, y=200..520
        red = (f[200:520, :260, 0] > 180) & (f[200:520, :260, 1] < 95) & (f[200:520, :260, 2] < 80)
        orange = (f[200:400, :260, 0] > 190) & (f[200:400, :260, 1] > 70) & (f[200:400, :260, 1] < 160) & (f[200:400, :260, 2] < 90)
        rc, oc = int(red.sum()), int(orange.sum())
        rx = f"{int(np.where(red)[1].min())}..{int(np.where(red)[1].max())}" if rc > 0 else "-"
        ry = f"{int(np.where(red)[0].min())+200}..{int(np.where(red)[0].max())+200}" if rc > 0 else "-"
        ox = f"{int(np.where(orange)[1].min())}..{int(np.where(orange)[1].max())}" if oc > 0 else "-"
        oy = f"{int(np.where(orange)[0].min())+200}..{int(np.where(orange)[0].max())+200}" if oc > 0 else "-"
        if rc > 0 or oc > 0:
            print(f"  f{fi:3d}: red={rc:5d} x={rx} y={ry} | note={oc:4d} x={ox} y={oy}")

    # For f152..310, compute clean mask and find exact pose-hold runs by comparing consecutive centered silhouettes!
    print("\nComputing exact pose & hop timeline (f152..310):")
    records = []
    for fi in range(152, 311):
        d = slope * (fi - 200) + intercept
        bg = sample_pano(pano, d, pad_left)
        f = frames[fi].astype(np.float32)
        diff = np.abs(f - bg).max(axis=2)
        # Body mask (exclude faint shadow where luminance drops mildly with low chromatic diff)
        # Shadow: bg - f is positive across all channels roughly equally (10..95) and low RGB chroma diff!
        signed = bg - f
        is_shadow = (
            (signed[:, :, 0] > 10) & (signed[:, :, 1] > 10) & (signed[:, :, 2] > 10)
            & (np.abs(signed[:, :, 0] - signed[:, :, 1]) < 26)
            & (np.abs(signed[:, :, 1] - signed[:, :, 2]) < 26)
            & (f.mean(axis=2) > 45)
        )
        fg_all = diff > 35
        fg_body = fg_all & (~is_shadow)
        # Restrict to y=180..540
        fg_body[:180, :] = False
        fg_body[540:, :] = False
        # Exclude orange note area if present during f152..165
        ys, xs = np.where(fg_body)
        if ys.size < 100:
            continue
        # Remove tiny outliers by focusing on main x cluster near median x
        # Actually use x histogram or simple median +- 160
        mx = int(np.median(xs))
        keep = (xs >= mx - 180) & (xs <= mx + 180)
        ys_b, xs_b = ys[keep], xs[keep]
        x0, x1 = int(xs_b.min()), int(xs_b.max())
        y0, y1 = int(ys_b.min()), int(ys_b.max())
        # Also get shadow y bottom
        sh_mask = fg_all & is_shadow
        sh_mask[:430, :] = False
        sh_mask[540:, :] = False
        sh_ys, sh_xs = np.where(sh_mask)
        sh_keep = (sh_xs >= mx - 180) & (sh_xs <= mx + 180)
        sh_y0 = int(sh_ys[sh_keep].min()) if sh_keep.sum() > 20 else -1
        sh_y1 = int(sh_ys[sh_keep].max()) if sh_keep.sum() > 20 else -1
        # Check hat red center to distinguish right/front/left/back quickly!
        crop = frames[fi, y0:y1+1, x0:x1+1]
        h_c, w_c = crop.shape[:2]
        # Store compact binary mask resized/padded? Actually store exact raw crop centered on x0..x1, y0..y1
        records.append({
            "fi": fi,
            "x0": x0, "x1": x1, "y0": y0, "y1": y1,
            "w": w_c, "h": h_c,
            "cx": round((x0 + x1) / 2.0, 1),
            "area": int(ys_b.size),
            "sh_y": [sh_y0, sh_y1],
        })

    # Print key info every 5 frames, plus detect big shifts in (w, h, area) indicating pose switches!
    prev = None
    switches = []
    for r in records:
        if prev is None or abs(r["w"] - prev["w"]) > 6 or abs(r["h"] - prev["h"]) > 6 or abs(r["area"] - prev["area"]) > 1500:
            switches.append(r["fi"])
        prev = r
    print(f"Candidate pose switches ({len(switches)}): {switches}")
    # Also compute true frame-to-frame silhouette diff for unclipped frames (x0 > 10 and x1 < 1270)
    # Build 4 reference frames from visually inspected ones:
    # Remember earlier: f210=210, check_n had f225=BACK, f240=LEFT, f234=FRONT, f210=RIGHT!
    # Let's build templates directly from f210, f225, f234, f240 and score EVERY frame against those 4 + check residual!
    def extract_rgb_mask(fi, box=None):
        r = next(x for x in records if x["fi"] == fi)
        x0, y0, x1, y1 = (r["x0"], r["y0"], r["x1"], r["y1"]) if box is None else box
        return frames[fi, y0:y1+1, x0:x1+1].astype(np.float32)

    # First let's save a grid of all pose-switch frames so we visually confirm 100% of unique poses in the video!
    sel = [s for s in switches if 152 <= s <= 300]
    if len(sel) > 36:
        # sample unique clusters (merge adjacent < 2)
        dedup = []
        for s in sel:
            if not dedup or s - dedup[-1] >= 2:
                dedup.append(s)
        sel = dedup[:36]
    # Also include 205, 210, 215, 225, 234, 240, 250, 260, 270, 280, 290
    sel_expr = "+".join(f"eq(n,{s})" for s in sel)
    cols = 6
    rows = (len(sel) + cols - 1) // cols
    print(f"Saving pose switches sheet ({len(sel)} frames): {sel}")
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(WORK.parent.parent.parent.parent / "scratch" / "bilibili" / "Padoru Padoru !原版.mp4"),
            "-vf", f"select='{sel_expr}',crop=320:300:'clip(x,0,960)':210",
            "-frames:v", "1", str(WORK / "dummy.png"),
        ],
    ) if False else None

    # Save exact centered crops with frame numbers using pure numpy (zero quoting issues!)
    tw, th = 280, 290
    canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for idx, fi in enumerate(sel):
        r = next(x for x in records if x["fi"] == fi)
        cx = int(round((r["x0"] + r["x1"]) / 2))
        sx0 = max(0, min(W - tw, cx - tw // 2))
        sy0 = 215
        tile = frames[fi, sy0:sy0 + th, sx0:sx0 + tw].copy()
        rr, cc = divmod(idx, cols)
        canvas[rr * th:(rr + 1) * th, cc * tw:(cc + 1) * tw] = tile
    out_sheet = WORK / "switches_sheet.png"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{cols*tw}x{rows*th}", "-i", "-",
            "-frames:v", "1", str(out_sheet),
        ],
        input=canvas.tobytes(),
        check=True,
    )
    print(f"Saved {out_sheet} (order={sel})")

    # Save records json
    (WORK / "nero_records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
