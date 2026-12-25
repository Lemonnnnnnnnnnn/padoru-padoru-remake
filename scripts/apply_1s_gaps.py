import json
import subprocess
from pathlib import Path
import numpy as np

TWORK = Path(r"C:\Users\lemon\.gemini\antigravity\brain\5b654ec0-4929-48af-8bcc-47152edeecf7\scratch\trilogy_work")
OUT_ROOT = Path(r"C:\Users\lemon\.gemini\antigravity\scratch\bilibili")
ORIG_VIDEO = OUT_ROOT / "Padoru Padoru !原版.mp4"

SR = 44100
LEAD_TRIM = 36   # 1.20s dead leading silence in original audio
GAP_FRAMES = 60  # 2.00s empty hallway + silence between passes AND between segments
TAIL_PAD = 15    # 0.50s calm empty hallway outro at end

OUT_S1_720 = OUT_ROOT / "Padoru Padoru_紫蓝双人版.mp4"
OUT_S1_360 = OUT_ROOT / "Padoru Padoru_紫蓝双人版_低分辨率360p.mp4"
OUT_S2_720 = OUT_ROOT / "Padoru Padoru_真人换头反转版.mp4"
OUT_S2_360 = OUT_ROOT / "Padoru Padoru_真人换头反转版_低分辨率360p.mp4"
OUT_S3_720 = OUT_ROOT / "Padoru Padoru_橙女xQc反转版.mp4"
OUT_S3_360 = OUT_ROOT / "Padoru Padoru_橙女xQc反转版_低分辨率360p.mp4"
OUT_ALL_720 = OUT_ROOT / "Padoru Padoru_全明星三段合集.mp4"
OUT_ALL_360 = OUT_ROOT / "Padoru Padoru_全明星三段合集_低分辨率360p.mp4"


def make_audio(n_passes: int, first_has_lead: bool, out_path: Path) -> np.ndarray:
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(ORIG_VIDEO), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    )
    orig_a = np.frombuffer(raw, dtype=np.float32).reshape((-1, 2)).copy()
    n_full = int(round((340.0 / 30.0) * SR))
    lead_n = int(round((LEAD_TRIM / 30.0) * SR))
    gap_n = int(round((GAP_FRAMES / 30.0) * SR))

    def fade_end(seg: np.ndarray, fade_sec: float = 0.28) -> np.ndarray:
        out = seg.copy()
        fn = min(out.shape[0], int(round(fade_sec * SR)))
        win = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fn, dtype=np.float32)))
        out[-fn:] *= win[:, None]
        return out

    parts = []
    for i in range(n_passes):
        st = 0 if (i == 0 and first_has_lead) else lead_n
        parts.append(fade_end(orig_a[st:n_full], 0.28))
        if i < n_passes - 1:
            parts.append(np.zeros((gap_n, 2), dtype=np.float32))
    parts.append(np.zeros((int(round((TAIL_PAD / 30.0) * SR)), 2), dtype=np.float32))
    audio = np.concatenate(parts, axis=0)

    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
         "-c:a", "aac", "-b:a", "192k", str(out_path)],
        input=audio.tobytes(), check=True,
    )
    return audio


def insert_gap_in_segment(src_v: Path, pass_a_len: int, pass_b_len: int, dst_v: Path) -> None:
    end_b = pass_a_len + pass_b_len
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(src_v),
            "-filter_complex",
            f"[0:v]trim=start_frame=0:end_frame={pass_a_len},setpts=PTS-STARTPTS,tpad=stop={GAP_FRAMES}:stop_mode=clone[va];"
            f"[0:v]trim=start_frame={pass_a_len}:end_frame={end_b},setpts=PTS-STARTPTS,tpad=stop={TAIL_PAD}:stop_mode=clone[vb];"
            "[va][vb]concat=n=2:v=1:a=0[vout]",
            "-map", "[vout]", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
            str(dst_v),
        ],
        check=True,
    )


def mux_and_make_360(v_only: Path, a_path: Path, out720: Path, out360: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(v_only), "-i", str(a_path),
         "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", str(out720)],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(out720),
         "-vf", "scale=640:360:flags=bilinear", "-c:v", "libx264", "-preset", "slow", "-crf", "24",
         "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(out360)],
        check=True,
    )
    for p in (out720, out360):
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "null", "-"], check=True)


def get_frame(video: Path, idx: int) -> np.ndarray:
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select=eq(n\\,{idx})", "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape((720, 1280, 3)).copy()


def main():
    # Cached lossless-grade video-only segments (0s gaps)
    s1_src = TWORK / "s1_purp_blue_v.mp4"    # 340 + 304 + 15 = 659
    s2_src = TWORK / "s2_real_chad_v.mp4"    # 304 + 304 + 15 = 623
    s3_src = TWORK / "s3_orange_xqc_v.mp4"   # 304 + 304 + 15 = 623

    s1_v = TWORK / "s1_purp_blue_gap_v.mp4"
    s2_v = TWORK / "s2_real_chad_gap_v.mp4"
    s3_v = TWORK / "s3_orange_xqc_gap_v.mp4"
    med_v = TWORK / "all3_gap_v.mp4"

    insert_gap_in_segment(s1_src, 340, 304, s1_v)  # 689 frames
    insert_gap_in_segment(s2_src, 304, 304, s2_v)  # 653 frames
    insert_gap_in_segment(s3_src, 304, 304, s3_v)  # 653 frames

    # Grand finale: insert 30-frame (1.00s) gaps between Seg1->Seg2 and Seg2->Seg3!
    s1_core = 340 + GAP_FRAMES + 304  # 674
    s2_core = 304 + GAP_FRAMES + 304  # 638
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(s1_v), "-i", str(s2_v), "-i", str(s3_v),
            "-filter_complex",
            f"[0:v]trim=start_frame=0:end_frame={s1_core},setpts=PTS-STARTPTS,tpad=stop={GAP_FRAMES}:stop_mode=clone[v0];"
            f"[1:v]trim=start_frame=0:end_frame={s2_core},setpts=PTS-STARTPTS,tpad=stop={GAP_FRAMES}:stop_mode=clone[v1];"
            "[2:v]setpts=PTS-STARTPTS[v2];"
            "[v0][v1][v2]concat=n=3:v=1:a=0[vout]",
            "-map", "[vout]", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
            str(med_v),
        ],
        check=True,
    )

    s1_a = TWORK / "s1_purp_blue_gap_a.m4a"
    s2_a = TWORK / "s2_real_chad_gap_a.m4a"
    s3_a = TWORK / "s3_orange_xqc_gap_a.m4a"
    med_a = TWORK / "all3_gap_a.m4a"

    make_audio(2, True, s1_a)
    make_audio(2, False, s2_a)
    make_audio(2, False, s3_a)
    all_audio = make_audio(6, True, med_a)

    mux_and_make_360(s1_v, s1_a, OUT_S1_720, OUT_S1_360)
    mux_and_make_360(s2_v, s2_a, OUT_S2_720, OUT_S2_360)
    mux_and_make_360(s3_v, s3_a, OUT_S3_720, OUT_S3_360)
    mux_and_make_360(med_v, med_a, OUT_ALL_720, OUT_ALL_360)

    print("=== FFPROBE CHECK ===")
    for p in [OUT_S1_720, OUT_S1_360, OUT_S2_720, OUT_S2_360, OUT_S3_720, OUT_S3_360, OUT_ALL_720, OUT_ALL_360]:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,sample_rate,channels",
                "-of", "json", str(p),
            ],
            text=True,
        )
        info = json.loads(out)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        a = next(s for s in info["streams"] if s["codec_type"] == "audio")
        print(f"{p.name}: {v['width']}x{v['height']} {v['r_frame_rate']} nb={v.get('nb_frames')} | {a['codec_name']} {a['sample_rate']}Hz {a['channels']}ch | dur={float(info['format']['duration']):.3f}s size={p.stat().st_size}")

    print("\n=== ALL3 AUDIO GAP RMS CHECK (expected silence for exact 2.00s at each of 5 gaps!) ===")
    gap_sec = GAP_FRAMES / 30.0
    p1a_end = 340
    p1b_end = p1a_end + GAP_FRAMES + 304
    p2a_end = p1b_end + GAP_FRAMES + 304
    p2b_end = p2a_end + GAP_FRAMES + 304
    p3a_end = p2b_end + GAP_FRAMES + 304
    p3b_end = p3a_end + GAP_FRAMES + 304
    for label, f_end in [
        ("1A->1B", p1a_end), ("Seg1->Seg2", p1b_end), ("2A->2B", p2a_end),
        ("Seg2->Seg3", p2b_end), ("3A->3B", p3a_end),
    ]:
        t_end = f_end / 30.0
        s_before = all_audio[int((t_end - 0.35) * SR):int((t_end - 0.30) * SR)]
        s_tail = all_audio[int((t_end - 0.05) * SR):int(t_end * SR)]
        s_gap = all_audio[int(t_end * SR):int((t_end + gap_sec) * SR)]
        s_next = all_audio[int((t_end + gap_sec) * SR):int((t_end + gap_sec + 0.25) * SR)]
        print(
            f"  {label} ({t_end:5.2f}s->{t_end+gap_sec:5.2f}s): "
            f"pre_rms={np.sqrt((s_before**2).mean()):.4f} "
            f"fade_end={np.sqrt((s_tail**2).mean()):.4f} "
            f"gap_max={np.abs(s_gap).max():.6f} "
            f"next_rms={np.sqrt((s_next**2).mean()):.4f}"
        )

    print("\n=== ALL3 SEAM TOP-BAND DIFF CHECK ===")
    seams = [
        p1a_end, p1a_end + GAP_FRAMES,
        p1b_end, p1b_end + GAP_FRAMES,
        p2a_end, p2a_end + GAP_FRAMES,
        p2b_end, p2b_end + GAP_FRAMES,
        p3a_end, p3a_end + GAP_FRAMES,
        p3b_end,
    ]
    for seam in seams:
        f_prev = get_frame(OUT_ALL_720, seam - 1).astype(np.float32)
        f_next = get_frame(OUT_ALL_720, seam).astype(np.float32)
        print(f"  {seam-1}->{seam} ({seam/30.0:5.2f}s): top_diff={np.abs(f_prev[:180]-f_next[:180]).mean():.4f} full_diff={np.abs(f_prev-f_next).mean():.4f}")


if __name__ == "__main__":
    main()
