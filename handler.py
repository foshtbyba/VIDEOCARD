import base64
import os
import subprocess
import tempfile
import requests
import runpod

REPO_DIR = "/app/LatentSync"
CONFIG_PATH = os.path.join(REPO_DIR, "configs", "unet", "stage2_512.yaml")
CKPT_PATH = os.path.join(REPO_DIR, "checkpoints", "latentsync_unet.pt")


def download_file(url: str, dst_path: str, label: str) -> None:
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        ctype = (resp.headers.get("content-type") or "").lower()
        if "text/html" in ctype:
            raise ValueError(
                f"{label} URL returned HTML instead of media (auth/cookie redirect)."
            )
        first_chunk = b""
        with open(dst_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    if not first_chunk:
                        first_chunk = chunk[:64].lstrip()
                        if first_chunk.startswith((b"<!DOCTYPE", b"<html", b"<HTML")):
                            raise ValueError(
                                f"{label} URL returned an HTML page instead of a media file."
                            )
                    f.write(chunk)


def decode_base64_to_file(b64_str: str, dst_path: str) -> None:
    cleaned = b64_str.strip()
    if "," in cleaned[:128] and cleaned.startswith("data:"):
        cleaned = cleaned.split(",", 1)[1]
    raw = base64.b64decode(cleaned)
    with open(dst_path, "wb") as f:
        f.write(raw)


def filter_meaningful_logs(text: str) -> str:
    if not text:
        return ""
    skip_prefixes = (
        "ffmpeg version",
        "built with",
        "configuration:",
        "libavutil",
        "libavcodec",
        "libavformat",
        "libavdevice",
        "libavfilter",
        "libswscale",
        "libswresample",
        "libpostproc",
    )
    lines = [
        line for line in text.splitlines()
        if line.strip() and not any(line.strip().startswith(p) for p in skip_prefixes)
    ]
    cleaned = "\n".join(lines).strip()
    return cleaned[-1200:] if cleaned else text[-800:]


def handler(job):
    inp = job.get("input") or {}
    video_b64 = (inp.get("video_base64") or "").strip()
    audio_b64 = (inp.get("audio_base64") or "").strip()
    video_url = (inp.get("video_url") or "").strip()
    audio_url = (inp.get("audio_url") or "").strip()
    audio_ext = (inp.get("audio_ext") or "mp3").strip().lstrip(".") or "mp3"
    inference_steps = int(inp.get("inference_steps") or 20)
    guidance_scale = float(inp.get("guidance_scale") or 1.5)

    if not (video_b64 or video_url) or not (audio_b64 or audio_url):
        return {"error": "Provide (video_base64 or video_url) and (audio_base64 or audio_url)"}

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            in_video = os.path.join(tmpdir, "input.mp4")
            in_audio_raw = os.path.join(tmpdir, f"audio_raw.{audio_ext}")
            in_audio_wav = os.path.join(tmpdir, "audio.wav")
            out_video = os.path.join(tmpdir, "output.mp4")

            if video_b64:
                decode_base64_to_file(video_b64, in_video)
            else:
                download_file(video_url, in_video, "video")

            if audio_b64:
                decode_base64_to_file(audio_b64, in_audio_raw)
            else:
                download_file(audio_url, in_audio_raw, "audio")

            conv = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", in_audio_raw, "-vn", "-ar", "16000", "-ac", "1",
                    "-c:a", "pcm_s16le", in_audio_wav,
                ],
                capture_output=True,
                text=True,
            )
            if conv.returncode != 0 or not os.path.exists(in_audio_wav):
                return {
                    "error": f"Audio normalization failed: {filter_meaningful_logs(conv.stderr or conv.stdout)}"
                }

            cmd = [
                "python", "-m", "scripts.inference",
                "--unet_config_path", CONFIG_PATH,
                "--inference_ckpt_path", CKPT_PATH,
                "--inference_steps", str(inference_steps),
                "--guidance_scale", str(guidance_scale),
                "--enable_deepcache",
                "--video_path", in_video,
                "--audio_path", in_audio_wav,
                "--video_out_path", out_video,
            ]
            proc = subprocess.run(cmd, cwd=REPO_DIR, capture_output=True, text=True)
            if proc.returncode != 0 or not os.path.exists(out_video):
                combined = "\n".join(filter(None, [proc.stdout, proc.stderr]))
                return {"error": f"LatentSync inference failed: {filter_meaningful_logs(combined)}"}

            with open(out_video, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("ascii")

            return {"video_base64": encoded}
    except Exception as exc:
        return {"error": f"Worker error: {exc}"}


runpod.serverless.start({"handler": handler})
