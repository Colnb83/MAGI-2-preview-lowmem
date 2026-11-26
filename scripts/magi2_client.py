#!/usr/bin/env python3
"""Host-side test client for the MAGI-2 local service (briefs/API_SPEC.md v1). Stdlib only.

    scripts/magi2_client.py health
    scripts/magi2_client.py wait-ready [--timeout 600]
    scripts/magi2_client.py run --prompt "A red fox in snow" --steps 100 -o fox.mp4
    scripts/magi2_client.py submit --prompt-file prompt.json --image first.png --seed 7
    scripts/magi2_client.py status JOB
    scripts/magi2_client.py wait JOB
    scripts/magi2_client.py download JOB -o out.mp4 [--format mp4|frames|wav]
    scripts/magi2_client.py cancel JOB

`run` = submit + poll with progress + download. The service address comes from
--url or MAGI2_SERVE_URL (default http://127.0.0.1:8189).
Exit status: 0 ok, 1 job ended in error/cancelled or timed out, 2 HTTP/usage error.
"""

import argparse
import base64
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

TERMINAL = ("done", "error", "cancelled")


class ApiError(Exception):
    def __init__(self, code, message):
        super().__init__(f"HTTP {code}: {message}")
        self.code = code
        self.message = message


class Client:
    def __init__(self, url: str, timeout: float = 30.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _open(self, method: str, path: str, body=None):
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        elif method == "POST":
            data = b""
        req = urllib.request.Request(self.url + path, data=data, headers=headers, method=method)
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            text = exc.read().decode("utf-8", "replace")
            try:
                text = json.loads(text).get("error", text)
            except (ValueError, AttributeError):
                pass
            raise ApiError(exc.code, text) from None

    def _json(self, method: str, path: str, body=None):
        with self._open(method, path, body) as resp:
            return json.loads(resp.read().decode())

    def health(self) -> dict:
        return self._json("GET", "/health")

    def submit(self, job: dict) -> str:
        return self._json("POST", "/jobs", job)["job_id"]

    def status(self, job_id: str) -> dict:
        return self._json("GET", f"/jobs/{job_id}")

    def cancel(self, job_id: str) -> dict:
        return self._json("POST", f"/jobs/{job_id}/cancel")

    def download(self, job_id: str, path: str, fmt: str = "mp4") -> int:
        with self._open("GET", f"/jobs/{job_id}/result?format={fmt}") as resp, open(path, "wb") as f:
            shutil.copyfileobj(resp, f, 1024 * 1024)
        return os.path.getsize(path)


def wait_ready(client: Client, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    last = None
    while True:
        try:
            health = client.health()
            if health["status"] != last:
                last = health["status"]
                print(f"[client] service status: {last}", file=sys.stderr, flush=True)
            if health["status"] in ("ready", "busy"):
                return health
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            if last != "down":
                last = "down"
                print(f"[client] service not reachable yet ({exc})", file=sys.stderr, flush=True)
        if time.monotonic() > deadline:
            raise TimeoutError(f"service not ready after {timeout:.0f}s")
        time.sleep(1.0)


def poll(client: Client, job_id: str, interval: float, timeout: float) -> dict:
    """Poll until the job reaches a terminal state, printing each progress change."""
    deadline = time.monotonic() + timeout if timeout else None
    last = None
    while True:
        st = client.status(job_id)
        key = (st["state"], st["stage"], st["step"])
        if key != last:
            last = key
            pace = f" {st['s_per_step']:.2f} s/step" if st["s_per_step"] is not None else ""
            print(f"[client] {job_id} {st['state']:9s} {st['stage']:11s} "
                  f"{st['step']}/{st['total_steps']} elapsed {st['elapsed_s']:.1f}s{pace}",
                  file=sys.stderr, flush=True)
        if st["state"] in TERMINAL:
            return st
        if deadline and time.monotonic() > deadline:
            raise TimeoutError(f"job {job_id} still {st['state']} after {timeout:.0f}s")
        time.sleep(interval)


def build_job(args) -> dict:
    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as f:
            prompt = f.read().strip()
    elif args.prompt is not None:
        prompt = args.prompt
    else:
        raise SystemExit("give --prompt or --prompt-file")
    job = {"prompt": prompt, "seed": args.seed, "steps": args.steps}
    if args.resolution:
        job["resolution"] = args.resolution
    if args.image:
        with open(args.image, "rb") as f:
            job["image_b64"] = base64.b64encode(f.read()).decode("ascii")
    if args.refiner_steps is not None:
        job["refiner_steps"] = args.refiner_steps
    if args.video_guidance is not None:
        job["video_guidance"] = args.video_guidance
    if args.audio_guidance is not None:
        job["audio_guidance"] = args.audio_guidance
    if args.raw:
        job["raw"] = True
    return job


def add_job_args(p):
    p.add_argument("--prompt", help="plain text, or the structured-caption JSON as a string")
    p.add_argument("--prompt-file", help="file holding the prompt (text or structured JSON)")
    p.add_argument("--image", help="PNG/JPEG first frame for image-to-video")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--resolution", help="272p, 540p or 1080p (default: the service mode)")
    p.add_argument("--refiner-steps", type=int)
    p.add_argument("--video-guidance", type=float)
    p.add_argument("--audio-guidance", type=float)
    p.add_argument("--raw", action="store_true", help="also keep raw frames and wav")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("MAGI2_SERVE_URL", "http://127.0.0.1:8189"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health")
    p = sub.add_parser("wait-ready")
    p.add_argument("--timeout", type=float, default=600)
    p = sub.add_parser("submit")
    add_job_args(p)
    p = sub.add_parser("run")
    add_job_args(p)
    p.add_argument("-o", "--output", default="magi2_out.mp4")
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("--timeout", type=float, default=0, help="0 = no limit")
    for name in ("status", "cancel"):
        sub.add_parser(name).add_argument("job_id")
    p = sub.add_parser("wait")
    p.add_argument("job_id")
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("--timeout", type=float, default=0)
    p = sub.add_parser("download")
    p.add_argument("job_id")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--format", choices=["mp4", "frames", "wav"], default="mp4")
    args = ap.parse_args()

    client = Client(args.url)
    try:
        if args.cmd == "health":
            print(json.dumps(client.health()))
        elif args.cmd == "wait-ready":
            print(json.dumps(wait_ready(client, args.timeout)))
        elif args.cmd == "submit":
            print(client.submit(build_job(args)))
        elif args.cmd == "status":
            print(json.dumps(client.status(args.job_id)))
        elif args.cmd == "cancel":
            print(json.dumps(client.cancel(args.job_id)))
        elif args.cmd == "wait":
            st = poll(client, args.job_id, args.interval, args.timeout)
            print(json.dumps(st))
            return 0 if st["state"] == "done" else 1
        elif args.cmd == "download":
            size = client.download(args.job_id, args.output, args.format)
            print(f"{args.output} {size} bytes")
        elif args.cmd == "run":
            job_id = client.submit(build_job(args))
            print(f"[client] submitted {job_id}", file=sys.stderr, flush=True)
            try:
                st = poll(client, job_id, args.interval, args.timeout)
            except KeyboardInterrupt:
                print(f"[client] interrupted: cancelling {job_id}", file=sys.stderr)
                client.cancel(job_id)
                return 1
            print(json.dumps(st))
            if st["state"] != "done":
                return 1
            size = client.download(job_id, args.output)
            print(f"[client] {args.output} {size} bytes", file=sys.stderr)
            if st["result"]["has_raw"]:
                base = os.path.splitext(args.output)[0]
                client.download(job_id, base + ".rgb", "frames")
                try:
                    client.download(job_id, base + ".wav", "wav")
                except ApiError as exc:
                    print(f"[client] no wav: {exc}", file=sys.stderr)
                    os.remove(base + ".wav")
    except ApiError as exc:
        print(f"[client] {exc}", file=sys.stderr)
        return 2
    except TimeoutError as exc:
        print(f"[client] {exc}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, ConnectionError) as exc:
        print(f"[client] cannot reach {args.url}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
