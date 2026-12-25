import subprocess
from pathlib import Path
import numpy as np

WORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\video_work")
H, W = 720, 1280


def load_frames():
    data = np.fromfile(WORK / "frames_rgb24.raw", dtype=np.uint8)
    n = data.size // (H * W * 3)
    return data.reshape((n, H, W, 3))


def find_shift_and_diff(ref_band, cur_band, max_dx=20, max_dy=8):
    rh, rw, _ = ref_band.shape
    best_err = 1e9
    best_dx, best_dy = 0, 0
    # Coarse search on 2px grid
    for dy in range(-max_dy, max_dy + 1, 2):
        for dx in range(-max_dx, max_dx + 1, 2):
            ry0 = max(0, -dy)
            ry1 = min(rh, rh - dy)
            rx0 = max(0, -dx)
            rx1 = min(rw, rw - dx)
            cy0 = ry0 + dy
            cy1 = ry1 + dy
            cx0 = rx0 + dx
            cx1 = rx1 + dx
            err = np.abs(ref_band[ry0:ry1:2, rx0:rx1:4] - cur_band[cy0:cy1:2, cx0:cx1:4]).mean()
            if err < best_err:
                best_err = err
                best_dx, best_dy = dx, dy
    # Fine 1px search around best
    cdx, cdy = best_dx, best_dy
    for dy in range(cdy - 2, cdy + 3):
        for dx in range(cdx - 2, cdx + 3):
            ry0 = max(0, -dy)
            ry1 = min(rh, rh - dy)
            rx0 = max(0, -dx)
            rx1 = min(rw, rw - dx)
            cy0 = ry0 + dy
            cy1 = ry1 + dy
            cx0 = rx0 + dx
            cx1 = rx1 + dx
            err = np.abs(ref_band[ry0:ry1:2, rx0:rx1:2] - cur_band[cy0:cy1:2, cx0:cx1:2]).mean()
            if err < best_err:
                best_err = err
                best_dx, best_dy = dx, dy
    return best_dx, best_dy, float(best_err)


def main():
    frames = load_frames()
    n = frames.shape[0]
    # Check frame-to-frame shift in top window band (y=0..180)
    shifts = []
    cum_x, cum_y = 0, 0
    for i in range(150, n):
        a = frames[i - 1, :180].astype(np.float32)
        b = frames[i, :180].astype(np.float32)
        dx, dy, err = find_shift_and_diff(a, b, max_dx=12, max_dy=4)
        cum_x += dx
        cum_y += dy
        shifts.append((i, dx, dy, cum_x, cum_y, round(err, 2)))
    print("Shifts summary (every 10 frames from 150 to 339):")
    for row in shifts[::10]:
        print(" ", row)
    # Also compare frame 155 vs frame 320 directly (testing zoom vs pure translation!)
    ref = frames[200, :180].astype(np.float32)
    for idx in [155, 175, 200, 230, 260, 290, 320, 338]:
        dx, dy, err = find_shift_and_diff(ref, frames[idx, :180].astype(np.float32), max_dx=200, max_dy=10)
        # Also test full-height border strip (y=580..720) shift
        dx2, dy2, err2 = find_shift_and_diff(
            frames[200, 580:720].astype(np.float32),
            frames[idx, 580:720].astype(np.float32),
            max_dx=200, max_dy=10,
        )
        print(f"vs f200 -> f{idx}: top dx={dx:4d} dy={dy:2d} err={err:.2f} | bot dx={dx2:4d} dy={dy2:2d} err={err2:.2f}")


if __name__ == "__main__":
    main()
