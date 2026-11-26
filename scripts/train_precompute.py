#!/usr/bin/env python3
# Copyright (c) 2026 SandAI. All Rights Reserved.
# Apache-2.0.
"""Turn clips + captions into cached training samples.

    python scripts/train_precompute.py --data <dir> --out <dir> [--size 448x256] [--size 896x512]

``<dir>`` holds pairs ``name.mp4`` (or .mov/.mkv/.webm, with or without sound) and
``name.json`` / ``name.txt`` (the caption: MAGI-2's structured JSON, or plain text).
A clip longer than 10 s is cut to its first 10 s (``--start`` seconds in); a shorter
one is rejected, because the model works on 10 s clips.

For every clip and size one file ``<out>/<name>_<W>x<H>.pt`` is written with

* ``video``  ``[48, 32, H/16, W/16]`` fp32: Wan2.2 VAE latent of 125 frames at 12.5 fps,
  normalised (the space the denoiser works in);
* ``audio``  ``[250, 64]`` fp32: Stable Audio Open latent of the waveform stretched by
  512/441 (the inverse of the stretch the pipeline applies after decoding), or zeros
  with ``has_audio = False`` when the clip is silent or has no audio stream;
* ``text``   ``[tokens, 5120]`` bf16: Qwen3.5 features, hidden_states[-3], as at inference;
* ``caption``, ``source``, ``size`` and the conventions used.

Text features are the slow part on the CPU (15 to 40 s each); ``--text-device cuda``
puts the 52 GB encoder on the GPU instead. Existing outputs are skipped.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

SECONDS = 10.0
VIDEO_FPS = 12.5
FRAMES = 125
SAMPLE_RATE = 44100
AUDIO_LATENTS = 250
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi")


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height", "-of", "json", path],
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    kinds = [s.get("codec_type") for s in info.get("streams", [])]
    return float(info["format"]["duration"]), "audio" in kinds


def read_video(path, width, height, start):
    """125 RGB frames at 12.5 fps, scaled to cover width x height then centre-cropped."""
    vf = f"fps={VIDEO_FPS},scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height}"
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(SECONDS + 0.5), "-i", path, "-an", "-vf", vf,
           "-frames:v", str(FRAMES), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
    if frames.shape[0] < FRAMES:
        raise ValueError(f"only {frames.shape[0]} frames at {VIDEO_FPS} fps; need {FRAMES}")
    video = torch.from_numpy(frames[:FRAMES].copy()).permute(3, 0, 1, 2).float() / 127.5 - 1.0  # [3, T, H, W]
    return video.unsqueeze(0)


def read_audio(path, start):
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(SECONDS), "-i", path, "-vn", "-ac", "2", "-ar", str(SAMPLE_RATE),
           "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    wave = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
    target = int(SECONDS * SAMPLE_RATE)
    if wave.shape[0] < target:
        wave = np.concatenate([wave, np.zeros((target - wave.shape[0], 2), dtype=np.float32)])
    return wave[:target]


def stretch_for_encoder(wave):
    """The pipeline decodes 250 latents to 512,000 samples and resamples them to 441,000
    (10 s at 44.1 kHz). Training goes the other way: 441,000 -> 512,000, then encode."""
    from scipy.signal import resample

    return resample(wave, AUDIO_LATENTS * 2048, axis=0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", action="append", default=None, help="WxH, multiples of 16; repeatable (default 448x256)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--ckpt-root", default=os.environ.get("MAGI2_CKPT_ROOT", ""))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--text-device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sizes = [tuple(int(v) for v in s.lower().split("x")) for s in (args.size or ["448x256"])]
    for w, h in sizes:
        if w % 16 or h % 16:
            sys.exit(f"size {w}x{h} is not a multiple of 16")
    os.makedirs(args.out, exist_ok=True)

    clips = []
    for name in sorted(os.listdir(args.data)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in VIDEO_EXT:
            continue
        caption = next((os.path.join(args.data, stem + e) for e in (".json", ".txt") if os.path.isfile(os.path.join(args.data, stem + e))), None)
        if caption is None:
            print(f"[data] SKIP {name}: no {stem}.json or {stem}.txt caption", flush=True)
            continue
        clips.append((stem, os.path.join(args.data, name), caption))
    if not clips:
        sys.exit(f"no captioned clips in {args.data}")
    print(f"[data] {len(clips)} captioned clips, sizes {sizes}", flush=True)

    from inference.model.qwen35 import Qwen35TextEncoder
    from inference.model.vae2_2 import get_vae2_2
    from inference.pipeline.audio_decoder import SAAudioFeatureExtractor

    vae = get_vae2_2(os.path.join(args.ckpt_root, "vae", "Wan2.2_VAE.pth"), args.device, weight_dtype=torch.float32)
    audio_vae = SAAudioFeatureExtractor(os.path.join(args.ckpt_root, "stable-audio-open-1.0"))
    text_encoder = None
    torch.manual_seed(args.seed)

    done = skipped = failed = 0
    for stem, path, caption_path in clips:
        todo = [(w, h) for w, h in sizes if not os.path.isfile(os.path.join(args.out, f"{stem}_{w}x{h}.pt"))]
        if not todo:
            skipped += 1
            continue
        try:
            t0 = time.time()
            duration, has_stream = probe(path)
            if duration + 0.05 < args.start + SECONDS:
                raise ValueError(f"clip is {duration:.2f} s; need {SECONDS:.0f} s from {args.start:.1f} s")
            caption = open(caption_path, encoding="utf-8").read().strip()
            if not caption:
                raise ValueError("caption file is empty")

            wave = read_audio(path, args.start) if has_stream else np.zeros((int(SECONDS * SAMPLE_RATE), 2), dtype=np.float32)
            rms = float(np.sqrt(np.mean(wave**2)))
            has_audio = bool(has_stream and rms > 1e-5)
            if has_audio:
                stretched = torch.from_numpy(stretch_for_encoder(wave)).T.unsqueeze(0).to(audio_vae.device)  # [1, 2, 512000]
                audio = audio_vae.encode(stretched).squeeze(0).T.float().cpu()  # [L, 64]
                if audio.shape[0] != AUDIO_LATENTS:
                    raise ValueError(f"audio encoder returned {audio.shape[0]} latents, expected {AUDIO_LATENTS}")
            else:
                audio = torch.zeros(AUDIO_LATENTS, 64)

            if text_encoder is None:
                tl = time.time()
                text_encoder = Qwen35TextEncoder(model_path=os.path.join(args.ckpt_root, "text_encoder"), device=args.text_device,
                                                 precision=torch.bfloat16, skip_layer=2)
                print(f"[data] text encoder on {args.text_device} in {time.time() - tl:.1f}s", flush=True)
            text = text_encoder.encode(caption).squeeze(0).to(torch.bfloat16).cpu().clone()

            for w, h in todo:
                video = read_video(path, w, h, args.start).to(args.device)
                with torch.no_grad():
                    latent = vae.encode(video).squeeze(0).float().cpu()
                if tuple(latent.shape) != (48, 32, h // 16, w // 16):
                    raise ValueError(f"video latent {tuple(latent.shape)}, expected (48, 32, {h // 16}, {w // 16})")
                torch.save(
                    {"video": latent, "audio": audio, "has_audio": has_audio, "text": text, "caption": caption,
                     "source": os.path.basename(path), "size": (w, h), "audio_rms": rms,
                     "conventions": {"video_fps": VIDEO_FPS, "frames": FRAMES, "audio_stretch": "512/441", "text_layer": "hidden_states[-3]",
                                     "video_space": "wan2.2 normalised"}},
                    os.path.join(args.out, f"{stem}_{w}x{h}.pt"),
                )
                del video
            done += 1
            print(f"[data] {stem}: text {tuple(text.shape)} audio rms {rms:.4f} has_audio={has_audio} sizes {todo} in {time.time() - t0:.1f}s", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad clip must not stop the batch
            failed += 1
            print(f"[data] FAILED {stem}: {type(exc).__name__}: {exc}", flush=True)
    print(f"[data] done: {done} written, {skipped} already present, {failed} failed -> {args.out}", flush=True)
    sys.exit(1 if failed and not done else 0)


if __name__ == "__main__":
    main()
