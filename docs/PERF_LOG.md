# Performance log: MAGI-2-preview on 2x RTX PRO 6000 Blackwell (sm_120)

Host `BigDog`: 2x RTX PRO 6000 Blackwell Server Edition (96 GB), Threadripper 7970X, 377 GB
RAM, weights on NVMe (`/home/colin/FASTSTORE/magi2/ckpt`). Image
`sandai/magi-2-preview@sha256:a8178524...` (the digest the fork was tested on).
Reference clip: 540p, 10 s, seed 42, `prompts/fox_structured.json`.

Conventions:
- **s/step** is the median wall time of denoising steps 3 onward, taken from the arrival
  time of each tqdm update on the host (not tqdm's own running average).
- **Clip time** is launcher wall time, container start to exit (load, text encode, denoise,
  decode, save).
- **Peak GB** is the maximum `nvidia-smi` `memory.used` per GPU sampled every 2 s, in GiB. It
  includes about 0.1 GiB (GPU 0) and 3.3 to 3.6 GiB (GPU 1) held by the desktop session.
  Where the run printed it, `torch` peak reserved on rank 0 is given in Notes.
- Clips are in `/home/colin/FASTSTORE/magi2/clips/`. Visual quality is for the user to judge.

| Date | Change | Env / flags | s/step | Clip time | Peak GB (GPU0 / GPU1) | Kernel rel. error | Clip file | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-11-25 | none (a57d152), no-weights smoke | `SKIP_LOAD_MODEL=1 MAGI2_FAKE_TEXT_ENCODER=1`, 2 steps | n/a (2 steps) | 6 min 11 s | 82.9 / 85.9 | n/a | not kept (noise) | Exit 0; 896x512, 12.5 fps, 10 s, with audio track. First step 166 s (cold compile cache). |
| 2026-11-25 | none (a57d152), no-weights smoke | same, 5 steps | 12.2 to 12.5 (steps 2 to 5) | 5 min 30 s | 83.3 / 85.7 | n/a | not kept (noise) | Synthetic weights; step times are not comparable with real weights for the MoE path. |
| 2026-11-26 | **baseline**, none (a57d152) | defaults, 100 steps (`OMP_NUM_THREADS=16`) | **12.58** (mean 12.50, min 11.99, max 13.10) | **24 min 58 s** | **83.3 / 86.4** | n/a | `baseline_100.mp4` | Denoise 21 min 59 s; step 1 81.5 s (warm compile cache). Weight streaming 60.5 s, text encode 40.3 s (CPU), decode 48.6 s. torch peak reserved 82.0 GB (rank 0). Audio mean -43.4 dB, max -22.0 dB (not silent). Step time drifted upward during the run: median 12.10 s over steps 3 to 40, 12.46 s over 41 to 60, 12.8 s over 61 to 100; cause not established. A 1.5 TB file deletion on the same NVMe ran during step 63, after the drift had started. |
