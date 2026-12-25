import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com/",
}

MIXIN_KEY_ENC_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
]


def get_mixin_key(orig: str) -> str:
    return "".join(orig[i] for i in MIXIN_KEY_ENC_TAB)[:32]


def enc_wbi(params: dict, img_key: str, sub_key: str) -> dict:
    mixin_key = get_mixin_key(img_key + sub_key)
    curr_time = round(time.time())
    params = dict(params)
    params["wts"] = curr_time
    params = dict(sorted(params.items()))
    params = {
        k: "".join(ch for ch in str(v) if ch not in "!'()*")
        for k, v in params.items()
    }
    query = urllib.parse.urlencode(params)
    w_rid = hashlib.md5((query + mixin_key).encode()).hexdigest()
    params["w_rid"] = w_rid
    return params


def get_wbi_keys(session: requests.Session) -> tuple[str, str]:
    resp = session.get("https://api.bilibili.com/x/web-interface/nav", timeout=15)
    resp.raise_for_status()
    data = resp.json()["data"]["wbi_img"]
    img_key = Path(urllib.parse.urlparse(data["img_url"]).path).stem
    sub_key = Path(urllib.parse.urlparse(data["sub_url"]).path).stem
    return img_key, sub_key


def sanitize_filename(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|\r\n]+', "_", name).strip().rstrip(".")


def download_file(session: requests.Session, urls: list[str], dest: Path, label: str) -> None:
    last_err = None
    for url in urls:
        try:
            with session.get(url, stream=True, timeout=60, headers=HEADERS) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                written = 0
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)
                if total and written != total:
                    raise RuntimeError(f"Incomplete download: {written}/{total}")
                print(f"[{label}] Downloaded {written / (1024 * 1024):.2f} MB -> {dest}")
                return
        except Exception as e:
            last_err = e
            print(f"[{label}] Mirror failed: {e}", file=sys.stderr)
    raise RuntimeError(f"[{label}] All mirrors failed: {last_err}")


def prime_session(session: requests.Session, bvid: str) -> None:
    session.headers.update(HEADERS)
    session.headers["Referer"] = f"https://www.bilibili.com/video/{bvid}/"
    try:
        spi = session.get("https://api.bilibili.com/x/frontend/finger/spi", timeout=15).json()
        if spi.get("code") == 0:
            data = spi["data"]
            if data.get("b_3"):
                session.cookies.set("buvid3", data["b_3"], domain=".bilibili.com")
            if data.get("b_4"):
                session.cookies.set("buvid4", data["b_4"], domain=".bilibili.com")
    except Exception as e:
        print(f"[warn] finger/spi failed: {e}", file=sys.stderr)


def inspect(bvid: str) -> None:
    session = requests.Session()
    prime_session(session, bvid)
    resp = session.get(
        "https://api.bilibili.com/x/web-interface/view",
        params={"bvid": bvid},
        timeout=15,
    )
    resp.raise_for_status()
    j = resp.json()
    if j.get("code") != 0:
        raise RuntimeError(f"View API error: {j}")
    data = j["data"]
    print(f"Title: {data['title']}")
    print(f"Owner: {data['owner']['name']}")
    print(f"Duration: {data['duration']}s")
    print(f"Dimension: {data.get('dimension')}")
    print(f"Pages: {len(data['pages'])}")
    for p in data["pages"]:
        print(f"  P{p['page']}: cid={p['cid']} duration={p['duration']}s part={p['part']}")

    img_key, sub_key = get_wbi_keys(session)
    cid = data["pages"][0]["cid"]
    for label, extra in [
        ("DASH try_look=1 qn=80", {"qn": 80, "fnval": 4048, "fnver": 0, "fourk": 1, "try_look": 1}),
        ("DURL qn=64 try_look=1", {"qn": 64, "fnval": 1, "fnver": 0, "try_look": 1}),
    ]:
        params = enc_wbi({"bvid": bvid, "cid": cid, **extra}, img_key, sub_key)
        p_resp = session.get(
            "https://api.bilibili.com/x/player/wbi/playurl",
            params=params,
            timeout=15,
        )
        p_resp.raise_for_status()
        pj = p_resp.json()
        print(f"\n--- {label} ---")
        if pj.get("code") != 0:
            print(f"Error: {pj}")
            continue
        pdata = pj["data"]
        print("quality:", pdata.get("quality"), "accept_quality:", pdata.get("accept_quality"), "accept_description:", pdata.get("accept_description"))
        dash = pdata.get("dash")
        if dash:
            print("Video streams:")
            for v in dash.get("video", []):
                print(
                    f"  id={v['id']} {v.get('width')}x{v.get('height')} "
                    f"codecs={v.get('codecs')} fps={v.get('frameRate')} bw={v.get('bandwidth')}"
                )
            print("Audio streams:")
            for a in dash.get("audio", []):
                print(f"  id={a['id']} codecs={a.get('codecs')} bw={a.get('bandwidth')}")
        elif pdata.get("durl"):
            for d in pdata["durl"]:
                print(f"  durl size={d.get('size')} length={d.get('length')}")


def pick_best_video(videos: list[dict]) -> dict:
    # Prefer highest quality id, then H.264 (avc) for max compatibility (or highest bandwidth if same codec)
    def score(v: dict) -> tuple:
        codecs = v.get("codecs", "")
        if codecs.startswith("avc"):
            codec_rank = 3
        elif codecs.startswith("hev") or codecs.startswith("hvc"):
            codec_rank = 2
        elif codecs.startswith("av01"):
            codec_rank = 1
        else:
            codec_rank = 0
        return (v.get("id", 0), codec_rank, v.get("bandwidth", 0))

    return max(videos, key=score)


def pick_best_audio(audios: list[dict]) -> dict:
    return max(audios, key=lambda a: (a.get("id", 0), a.get("bandwidth", 0)))


def download(bvid: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)
    session.headers["Referer"] = f"https://www.bilibili.com/video/{bvid}/"

    resp = session.get(
        "https://api.bilibili.com/x/web-interface/view",
        params={"bvid": bvid},
        timeout=15,
    )
    resp.raise_for_status()
    j = resp.json()
    if j.get("code") != 0:
        raise RuntimeError(f"View API error: {j}")
    data = j["data"]
    title = sanitize_filename(data["title"])
    pages = data["pages"]
    img_key, sub_key = get_wbi_keys(session)

    for p in pages:
        page_num = p["page"]
        cid = p["cid"]
        part_name = sanitize_filename(p.get("part", ""))
        if len(pages) > 1:
            base_name = f"{title}_P{page_num:02d}_{part_name}" if part_name else f"{title}_P{page_num:02d}"
        else:
            base_name = title
        final_path = out_dir / f"{base_name}.mp4"
        if final_path.exists() and final_path.stat().st_size > 0:
            print(f"Already exists: {final_path}")
            continue

        params = enc_wbi(
            {
                "bvid": bvid,
                "cid": cid,
                "qn": 127,
                "fnval": 4048,
                "fnver": 0,
                "fourk": 1,
                "try_look": 1,
            },
            img_key,
            sub_key,
        )
        p_resp = session.get(
            "https://api.bilibili.com/x/player/wbi/playurl",
            params=params,
            timeout=15,
        )
        p_resp.raise_for_status()
        pj = p_resp.json()
        if pj.get("code") != 0:
            raise RuntimeError(f"Playurl API error for P{page_num}: {pj}")
        pdata = pj["data"]
        dash = pdata.get("dash")
        if dash and dash.get("video"):
            best_v = pick_best_video(dash["video"])
            best_a = pick_best_audio(dash["audio"]) if dash.get("audio") else None
            print(
                f"P{page_num}: Selected video id={best_v['id']} "
                f"{best_v.get('width')}x{best_v.get('height')} ({best_v.get('codecs')}), "
                f"audio id={best_a['id'] if best_a else 'none'}"
            )
            v_urls = [best_v["baseUrl"]] + list(best_v.get("backupUrl") or [])
            v_tmp = out_dir / f"{bvid}_P{page_num}_v.m4s"
            download_file(session, v_urls, v_tmp, f"P{page_num} video")

            if best_a:
                a_urls = [best_a["baseUrl"]] + list(best_a.get("backupUrl") or [])
                a_tmp = out_dir / f"{bvid}_P{page_num}_a.m4s"
                download_file(session, a_urls, a_tmp, f"P{page_num} audio")
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(v_tmp),
                    "-i",
                    str(a_tmp),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(final_path),
                ]
            else:
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(v_tmp),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(final_path),
                ]
            subprocess.run(cmd, check=True)
            v_tmp.unlink(missing_ok=True)
            if best_a:
                a_tmp.unlink(missing_ok=True)
            print(f"Saved: {final_path} ({final_path.stat().st_size / (1024 * 1024):.2f} MB)")
        elif pdata.get("durl"):
            durl = pdata["durl"][0]
            urls = [durl["url"]] + list(durl.get("backup_url") or [])
            tmp = out_dir / f"{bvid}_P{page_num}.flv"
            download_file(session, urls, tmp, f"P{page_num} stream")
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(tmp), "-c", "copy", "-movflags", "+faststart", str(final_path)],
                check=True,
            )
            tmp.unlink(missing_ok=True)
            print(f"Saved: {final_path} ({final_path.stat().st_size / (1024 * 1024):.2f} MB)")
        else:
            raise RuntimeError(f"No playable stream found for P{page_num}: {json.dumps(pdata)[:500]}")


def fetch_only(bvid: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    prime_session(session, bvid)

    resp = session.get(
        "https://api.bilibili.com/x/web-interface/view",
        params={"bvid": bvid},
        timeout=15,
    )
    resp.raise_for_status()
    j = resp.json()
    if j.get("code") != 0:
        raise RuntimeError(f"View API error: {j}")
    data = j["data"]
    title = sanitize_filename(data["title"])
    pages = data["pages"]
    img_key, sub_key = get_wbi_keys(session)

    manifest = []
    for p in pages:
        page_num = p["page"]
        cid = p["cid"]
        part_name = sanitize_filename(p.get("part", ""))
        if len(pages) > 1:
            base_name = f"{title}_P{page_num:02d}_{part_name}" if part_name else f"{title}_P{page_num:02d}"
        else:
            base_name = title
        final_path = out_dir / f"{base_name}.mp4"

        params = enc_wbi(
            {
                "bvid": bvid,
                "cid": cid,
                "qn": 80,
                "fnval": 4048,
                "fnver": 0,
                "fourk": 1,
                "try_look": 1,
            },
            img_key,
            sub_key,
        )
        p_resp = session.get(
            "https://api.bilibili.com/x/player/wbi/playurl",
            params=params,
            timeout=15,
        )
        p_resp.raise_for_status()
        pj = p_resp.json()
        if pj.get("code") != 0:
            raise RuntimeError(f"Playurl API error for P{page_num}: {pj}")
        pdata = pj["data"]
        dash = pdata.get("dash")

        # Also check DURL qn=64 try_look=1 in case DASH omits 720P
        best_v = pick_best_video(dash["video"]) if dash and dash.get("video") else None
        best_a = pick_best_audio(dash["audio"]) if dash and dash.get("audio") else None

        if best_v is None or (best_v.get("id", 0) < 64 and 64 in (pdata.get("accept_quality") or [])):
            d_params = enc_wbi(
                {"bvid": bvid, "cid": cid, "qn": 64, "fnval": 1, "fnver": 0, "try_look": 1},
                img_key,
                sub_key,
            )
            d_resp = session.get(
                "https://api.bilibili.com/x/player/wbi/playurl",
                params=d_params,
                timeout=15,
            )
            d_resp.raise_for_status()
            dj = d_resp.json()
            if dj.get("code") == 0:
                ddata = dj["data"]
                if ddata.get("quality", 0) > (best_v.get("id", 0) if best_v else 0) and ddata.get("durl"):
                    durl = ddata["durl"][0]
                    urls = [durl["url"]] + list(durl.get("backup_url") or [])
                    tmp = out_dir / f"{bvid}_P{page_num}_durl.mp4"
                    download_file(session, urls, tmp, f"P{page_num} durl qn={ddata.get('quality')}")
                    manifest.append(
                        {
                            "page": page_num,
                            "type": "durl",
                            "quality": ddata.get("quality"),
                            "video": str(tmp),
                            "audio": None,
                            "output": str(final_path),
                        }
                    )
                    continue

        if best_v:
            print(
                f"P{page_num}: Selected DASH video id={best_v['id']} "
                f"{best_v.get('width')}x{best_v.get('height')} ({best_v.get('codecs')}) "
                f"fps={best_v.get('frameRate')}, "
                f"audio id={best_a['id'] if best_a else 'none'}"
            )
            v_urls = [best_v["baseUrl"]] + list(best_v.get("backupUrl") or [])
            v_tmp = out_dir / f"{bvid}_P{page_num}_v.m4s"
            download_file(session, v_urls, v_tmp, f"P{page_num} video")
            a_tmp = None
            if best_a:
                a_urls = [best_a["baseUrl"]] + list(best_a.get("backupUrl") or [])
                a_tmp = out_dir / f"{bvid}_P{page_num}_a.m4s"
                download_file(session, a_urls, a_tmp, f"P{page_num} audio")
            manifest.append(
                {
                    "page": page_num,
                    "type": "dash",
                    "quality": best_v.get("id"),
                    "width": best_v.get("width"),
                    "height": best_v.get("height"),
                    "video": str(v_tmp),
                    "audio": str(a_tmp) if a_tmp else None,
                    "output": str(final_path),
                }
            )
        else:
            raise RuntimeError(f"No playable stream found for P{page_num}: {json.dumps(pdata)[:500]}")

    manifest_path = out_dir / f"{bvid}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Manifest saved: {manifest_path}")


if __name__ == "__main__":
    mode = sys.argv[1]
    bvid = sys.argv[2]
    if mode == "inspect":
        inspect(bvid)
    elif mode == "fetch":
        out = Path(sys.argv[3])
        fetch_only(bvid, out)
    elif mode == "download":
        out = Path(sys.argv[3])
        download(bvid, out)
    else:
        raise SystemExit(f"Unknown mode: {mode}")
