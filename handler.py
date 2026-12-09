import base64
import os
import subprocess
import tempfile
import requests
import runpod

REPO_DIR = "/app/LatentSync"
CONFIG_PATH = os.path.join(REPO_DIR, "configs", "unet", "stage2_512.yaml")
CKPT_PATH = os.path.join(REPO_DIR, "checkpoints", "latentsync_unet.pt")


def download_file(url: str, dst_path: str) -> None:
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(dst_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)


def handler(job):
    inp = job.get("input") or {}
    video_url = (inp.get("video_url") or "").strip()
    audio_url = (inp.get("audio_url") or "").strip()
    inference_steps = int(inp.get("inference_steps") or 20)
    guidance_scale = float(inp.get("guidance_scale") or 1.5)

    if not video_url or not audio_url:
        return {"error": "video_url and audio_url are required"}

    with tempfile.TemporaryDirectory() as tmpdir:
        in_video = os.path.join(tmpdir, "input.mp4")
        in_audio = os.path.join(tmpdir, "audio.mp3")
        out_video = os.path.join(tmpdir, "output.mp4")

        download_file(video_url, in_video)
        download_file(audio_url, in_audio)

        cmd = [
            "python",
            "-m",
            "scripts.inference",
            "--unet_config_path",
            CONFIG_PATH,
            "--inference_ckpt_path",
            CKPT_PATH,
            "--inference_steps",
            str(inference_steps),
            "--guidance_scale",
            str(guidance_scale),
            "--enable_deepcache",
            "--video_path",
            in_video,
            "--audio_path",
            in_audio,
            "--video_out_path",
            out_video,
        ]
        proc = subprocess.run(cmd, cwd=REPO_DIR, capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.exists(out_video):
            return {
                "error": f"LatentSync inference failed: {(proc.stderr or proc.stdout)[-800:]}"
            }

        with open(out_video, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("ascii")

        return {"video_base64": encoded}


runpod.serverless.start({"handler": handler})
