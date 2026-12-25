import subprocess
from pathlib import Path
import numpy as np

RWORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\real_work")
ORIG_VIDEO = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru !原版.mp4")
SRC_VIDEO = RWORK / "twopass_video_only.mp4"
OUT_720 = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru_真人换头反转版.mp4")
OUT_360 = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili\Padoru Padoru_真人换头反转版_低分辨率360p.mp4")
SR = 44100


def load_stereo_f32(path: Path) -> np.ndarray:
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    )
    return np.frombuffer(raw, dtype=np.float32).reshape((-1, 2)).copy()


def smooth_tail_with_reverb(seg: np.ndarray, fade_sec: float = 0.28, tail_sec: float = 0.0) -> np.ndarray:
    """Clean raised-cosine fade-out only (zero reverb/echo)."""
    n = seg.shape[0]
    tail_n = int(round(tail_sec * SR))
    out = np.zeros((n + tail_n, 2), dtype=np.float32)

    main = seg.copy()
    fade_n = min(n, int(round(fade_sec * SR)))
    t = np.linspace(0.0, np.pi, fade_n, dtype=np.float32)
    win = 0.5 * (1.0 + np.cos(t))  # 1 -> 0 smoothly
    main[-fade_n:] *= win[:, None]
    out[:n] = main
    return out


def main():
    orig_a = load_stereo_f32(ORIG_VIDEO)
    # Trim exact video duration 11.3333s for Pass 1
    n_p1 = int(round((340.0 / 30.0) * SR))
    p1_src = orig_a[:n_p1]
    # Pure raised-cosine fade-out on the last 0.30s (no reverb/echo)
    p1_full = smooth_tail_with_reverb(p1_src, fade_sec=0.30, tail_sec=0.0)

    # Gap between Pass 1 core end (11.333s) and Pass 2 music entry = EXACT 1.000s (30 frames)!
    gap_total_n = int(round(1.000 * SR))
    p1_slot = np.zeros((n_p1 + gap_total_n, 2), dtype=np.float32)
    p1_slot[:p1_full.shape[0]] = p1_full

    # Pass 2: trim the 1.200s dead leading silence so the 2nd song enters right after the 1.00s pause!
    lead_trim = int(round((36.0 / 30.0) * SR))
    p2_src = orig_a[lead_trim:n_p1]
    p2_full = smooth_tail_with_reverb(p2_src, fade_sec=0.30, tail_sec=0.0)

    final_audio = np.concatenate([p1_slot, p2_full], axis=0)
    # Exact video length = 340 + 30 + 304 + 24 = 698 frames (23.2667s)
    target_n = int(round((698.0 / 30.0) * SR))
    if final_audio.shape[0] < target_n:
        final_audio = np.pad(final_audio, ((0, target_n - final_audio.shape[0]), (0, 0)))
    else:
        final_audio = final_audio[:target_n]

    # Print RMS around Pass 1 tail -> 1.0s pause -> Pass 2 head, and Pass 2 final tail!
    print(f"Total audio duration: {final_audio.shape[0] / SR:.3f}s")
    print("Transition RMS (10.90s .. 12.60s):")
    for ms in range(10900, 12650, 150):
        st = int(ms / 1000.0 * SR)
        seg = final_audio[st:st + int(0.05 * SR)]
        rms = float(np.sqrt((seg * seg).mean()))
        print(f"  {ms/1000:5.2f}s: rms={rms:.5f}")
    print("Final tail RMS (22.10s .. 23.25s):")
    for ms in range(22100, 23260, 150):
        st = int(ms / 1000.0 * SR)
        seg = final_audio[st:st + int(0.05 * SR)]
        rms = float(np.sqrt((seg * seg).mean()))
        print(f"  {ms/1000:5.2f}s: rms={rms:.5f}")

    # Save audio to M4A
    wav_out = RWORK / "polished_audio.m4a"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
            "-c:a", "aac", "-b:a", "192k", str(wav_out),
        ],
        input=final_audio.tobytes(),
        check=True,
    )

    # Assemble video cleanly from twopass_video_only.mp4 in ~3 seconds!
    # [0..340) + [340..370) (1.0s pause) + [436..740) (Pass 2 w/ 1.2s dead intro trimmed) + 24 cloned empty hallway frames (0.8s tail)
    temp_v = RWORK / "polished_video.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(SRC_VIDEO),
            "-filter_complex",
            "[0:v]trim=start_frame=0:end_frame=370,setpts=PTS-STARTPTS[v1];"
            "[0:v]trim=start_frame=436:end_frame=740,setpts=PTS-STARTPTS,tpad=stop=24:stop_mode=clone[v2];"
            "[v1][v2]concat=n=2:v=1:a=0[vout]",
            "-map", "[vout]", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
            str(temp_v),
        ],
        check=True,
    )

    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(temp_v), "-i", str(wav_out),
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
