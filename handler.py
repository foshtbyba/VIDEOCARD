import base64
import copy
import glob
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import requests
import runpod
import torch
from transformers import WhisperModel

REPO_DIR = "/app/MuseTalk"
os.chdir(REPO_DIR)
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from musetalk.utils.audio_processor import AudioProcessor
from musetalk.utils.blending import get_image
from musetalk.utils.face_parsing import FaceParsing
from musetalk.utils.preprocessing import coord_placeholder, get_landmark_and_bbox
from musetalk.utils.utils import datagen, load_all_model

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODELS = {}
FP_CACHE = {}


def init_models():
    if MODELS:
        return MODELS

    print(f"[MuseTalk 1.5] Loading models onto {DEVICE} (fp16)...", flush=True)
    vae, unet, pe = load_all_model(
        unet_model_path=os.path.join(REPO_DIR, "models", "musetalkV15", "unet.pth"),
        vae_type="sd-vae",
        unet_config=os.path.join(REPO_DIR, "models", "musetalkV15", "musetalk.json"),
        device=DEVICE,
    )

    if DEVICE.type == "cuda":
        pe = pe.half().to(DEVICE)
        vae.vae = vae.vae.half().to(DEVICE)
        unet.model = unet.model.half().to(DEVICE)
    else:
        pe = pe.to(DEVICE)
        vae.vae = vae.vae.to(DEVICE)
        unet.model = unet.model.to(DEVICE)

    whisper_dir = os.path.join(REPO_DIR, "models", "whisper")
    audio_processor = AudioProcessor(feature_extractor_path=whisper_dir)
    weight_dtype = unet.model.dtype
    whisper = WhisperModel.from_pretrained(whisper_dir)
    whisper = whisper.to(device=DEVICE, dtype=weight_dtype).eval()
    whisper.requires_grad_(False)

    FP_CACHE[(90, 90)] = FaceParsing(left_cheek_width=90, right_cheek_width=90)

    MODELS.update(
        {
            "vae": vae,
            "unet": unet,
            "pe": pe,
            "timesteps": torch.tensor([0], device=DEVICE),
            "audio_processor": audio_processor,
            "whisper": whisper,
            "weight_dtype": weight_dtype,
        }
    )
    print("[MuseTalk 1.5] Models ready.", flush=True)
    return MODELS


def get_face_parser(left_cheek: int, right_cheek: int) -> FaceParsing:
    key = (int(left_cheek), int(right_cheek))
    if key not in FP_CACHE:
        FP_CACHE[key] = FaceParsing(left_cheek_width=key[0], right_cheek_width=key[1])
    return FP_CACHE[key]


def download_file(url: str, dst_path: str, label: str) -> None:
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        ctype = (resp.headers.get("content-type") or "").lower()
        if "text/html" in ctype:
            raise ValueError(
                f"{label} URL returned HTML instead of media (auth/cookie redirect). "
                "Send base64 payload or a public direct media URL."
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
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if any(s.startswith(p) for p in skip_prefixes):
            continue
        lines.append(line)
    cleaned = "\n".join(lines).strip()
    return cleaned[-1200:] if cleaned else text[-800:]


@torch.no_grad()
def run_musetalk_v15(
    in_video: str,
    in_audio_wav: str,
    out_video: str,
    tmpdir: str,
    batch_size: int = 16,
    extra_margin: int = 10,
    parsing_mode: str = "jaw",
    left_cheek_width: int = 90,
    right_cheek_width: int = 90,
    bbox_shift: int = 0,
    fps: int = 25,
) -> None:
    models = init_models()
    vae = models["vae"]
    unet = models["unet"]
    pe = models["pe"]
    timesteps = models["timesteps"]
    audio_processor = models["audio_processor"]
    whisper = models["whisper"]
    weight_dtype = models["weight_dtype"]
    fp = get_face_parser(left_cheek_width, right_cheek_width)

    frames_dir = os.path.join(tmpdir, "frames_in")
    out_frames_dir = os.path.join(tmpdir, "frames_out")
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(out_frames_dir, exist_ok=True)

    # Extract frames cleanly at 25 fps (MuseTalk 1.5 native cadence)
    ext_proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            in_video,
            "-vf",
            f"fps={fps}",
            "-start_number",
            "0",
            os.path.join(frames_dir, "%08d.png"),
        ],
        capture_output=True,
        text=True,
    )
    if ext_proc.returncode != 0:
        raise RuntimeError(
            f"Frame extraction failed: {filter_meaningful_logs(ext_proc.stderr or ext_proc.stdout)}"
        )

    input_img_list = sorted(glob.glob(os.path.join(frames_dir, "*.png")))
    if not input_img_list:
        raise RuntimeError("No frames extracted from source video.")

    # Audio features -> Whisper chunks aligned to 25 fps
    whisper_input_features, librosa_length = audio_processor.get_audio_feature(in_audio_wav)
    whisper_chunks = audio_processor.get_whisper_chunk(
        whisper_input_features,
        DEVICE,
        weight_dtype,
        whisper,
        librosa_length,
        fps=fps,
        audio_padding_length_left=2,
        audio_padding_length_right=2,
    )
    if len(whisper_chunks) == 0:
        raise RuntimeError("Audio is too short for lip-sync.")

    # Detect face landmarks & bounding boxes
    coord_list, frame_list = get_landmark_and_bbox(input_img_list, bbox_shift)

    # Guarantee 1:1 alignment between frames, bboxes, and latents even if occasional frames lose face tracking
    first_valid_bbox = next((b for b in coord_list if b != coord_placeholder), None)
    if first_valid_bbox is None:
        raise RuntimeError(
            "No face detected in source video. Use a clip where the speaker's face is clearly visible."
        )

    aligned_coords = []
    valid_flags = []
    input_latent_list = []
    last_valid_bbox = first_valid_bbox

    for bbox, frame in zip(coord_list, frame_list):
        is_valid = bbox != coord_placeholder
        use_bbox = bbox if is_valid else last_valid_bbox
        if is_valid:
            last_valid_bbox = bbox

        x1, y1, x2, y2 = [int(v) for v in use_bbox]
        y2_m = min(y2 + extra_margin, frame.shape[0])
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1], max(x1 + 8, x2))
        y2_m = min(frame.shape[0], max(y1 + 8, y2_m))

        crop_frame = frame[y1:y2_m, x1:x2]
        crop_frame = cv2.resize(crop_frame, (256, 256), interpolation=cv2.INTER_LANCZOS4)
        latents = vae.get_latents_for_unet(crop_frame)

        aligned_coords.append((x1, y1, x2, y2_m))
        valid_flags.append(is_valid)
        input_latent_list.append(latents)

    # Ping-pong cycle fallback if video has fewer frames than audio
    frame_list_cycle = frame_list + frame_list[::-1]
    coord_list_cycle = aligned_coords + aligned_coords[::-1]
    valid_flags_cycle = valid_flags + valid_flags[::-1]
    input_latent_list_cycle = input_latent_list + input_latent_list[::-1]

    gen = datagen(
        whisper_chunks=whisper_chunks,
        vae_encode_latents=input_latent_list_cycle,
        batch_size=batch_size,
        delay_frame=0,
        device=DEVICE,
    )

    res_frame_list = []
    for whisper_batch, latent_batch in gen:
        audio_feature_batch = pe(whisper_batch)
        latent_batch = latent_batch.to(dtype=weight_dtype)
        pred_latents = unet.model(
            latent_batch,
            timesteps,
            encoder_hidden_states=audio_feature_batch,
        ).sample
        recon = vae.decode_latents(pred_latents)
        for res_frame in recon:
            res_frame_list.append(res_frame)

    cycle_len = len(frame_list_cycle)
    for i, res_frame in enumerate(res_frame_list):
        idx = i % cycle_len
        ori_frame = copy.deepcopy(frame_list_cycle[idx])
        x1, y1, x2, y2 = coord_list_cycle[idx]
        if valid_flags_cycle[idx] and x2 > x1 and y2 > y1:
            try:
                resized_face = cv2.resize(
                    res_frame.astype(np.uint8),
                    (x2 - x1, y2 - y1),
                    interpolation=cv2.INTER_LANCZOS4,
                )
                combine_frame = get_image(
                    ori_frame,
                    resized_face,
                    [x1, y1, x2, y2],
                    mode=parsing_mode,
                    fp=fp,
                )
            except Exception:
                combine_frame = ori_frame
        else:
            combine_frame = ori_frame

        cv2.imwrite(os.path.join(out_frames_dir, f"{str(i).zfill(8)}.png"), combine_frame)

    # Mux frames + speech audio directly into compact H.264/AAC MP4
    mux_proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            os.path.join(out_frames_dir, "%08d.png"),
            "-i",
            in_audio_wav,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            "-movflags",
            "+faststart",
            out_video,
        ],
        capture_output=True,
        text=True,
    )
    if mux_proc.returncode != 0 or not os.path.exists(out_video):
        raise RuntimeError(
            f"Final MP4 encoding failed: {filter_meaningful_logs(mux_proc.stderr or mux_proc.stdout)}"
        )


def handler(job):
    inp = job.get("input") or {}
    video_b64 = (inp.get("video_base64") or "").strip()
    audio_b64 = (inp.get("audio_base64") or "").strip()
    video_url = (inp.get("video_url") or "").strip()
    audio_url = (inp.get("audio_url") or "").strip()
    audio_ext = (inp.get("audio_ext") or "mp3").strip().lstrip(".") or "mp3"

    batch_size = max(4, min(32, int(inp.get("batch_size") or 16)))
    extra_margin = max(0, min(30, int(inp.get("extra_margin") or 10)))
    parsing_mode = str(inp.get("parsing_mode") or "jaw").strip() or "jaw"
    left_cheek_width = max(30, min(150, int(inp.get("left_cheek_width") or 90)))
    right_cheek_width = max(30, min(150, int(inp.get("right_cheek_width") or 90)))
    bbox_shift = int(inp.get("bbox_shift") or 0)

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

            # Normalize audio to clean 16kHz mono WAV for Whisper + MuseTalk 1.5
            conv = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    in_audio_raw,
                    "-vn",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    in_audio_wav,
                ],
                capture_output=True,
                text=True,
            )
            if conv.returncode != 0 or not os.path.exists(in_audio_wav):
                return {
                    "error": f"Audio normalization failed: {filter_meaningful_logs(conv.stderr or conv.stdout)}"
                }

            run_musetalk_v15(
                in_video=in_video,
                in_audio_wav=in_audio_wav,
                out_video=out_video,
                tmpdir=tmpdir,
                batch_size=batch_size,
                extra_margin=extra_margin,
                parsing_mode=parsing_mode,
                left_cheek_width=left_cheek_width,
                right_cheek_width=right_cheek_width,
                bbox_shift=bbox_shift,
                fps=25,
            )

            with open(out_video, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("ascii")

            return {"video_base64": encoded}
    except Exception as exc:
        return {"error": f"MuseTalk 1.5 error: {exc}"}
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# Pre-load MuseTalk 1.5 models once at container startup so warm jobs finish in seconds
init_models()
runpod.serverless.start({"handler": handler})
