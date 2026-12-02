#!/usr/bin/env python3
"""Estimate MAGI-2 memory plans from an NVFP4 checkpoint manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GIB = 2**30


def checkpoint_sizes(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    layers = []
    for layer in manifest["layers"]:
        tensors = layer["tensors"]
        layers.append({
            "layer": int(layer["layer"]),
            "nvfp4_bytes": sum(int(t["nvfp4_bytes"]) for t in tensors.values()),
            "bf16_bytes": sum(int(t["source_bytes"]) for t in tensors.values()),
        })
    if not layers:
        raise ValueError(f"No quantized MoE layers in {manifest_path}")
    total = int(manifest["sizes"]["total_tensor_bytes"])
    experts = sum(layer["nvfp4_bytes"] for layer in layers)
    return {
        "format": manifest["format"],
        "format_version": int(manifest["format_version"]),
        "total_bytes": total,
        "expert_bytes": experts,
        "nonexpert_bytes": total - experts,
        "layers": layers,
        "max_layer_nvfp4_bytes": max(layer["nvfp4_bytes"] for layer in layers),
        "max_layer_bf16_bytes": max(layer["bf16_bytes"] for layer in layers),
    }


def evaluate_plan(sizes: dict, store: str, prefetch: bool, activation_gib: float,
                  text_gib: float, runtime_ram_gib: float) -> dict:
    layer = sizes["max_layer_nvfp4_bytes"] / GIB
    nonexpert = sizes["nonexpert_bytes"] / GIB
    experts = sizes["expert_bytes"] / GIB
    staged = 2 if prefetch or store == "ssd" else 1
    vram = nonexpert + staged * layer + sizes["max_layer_bf16_bytes"] / GIB + activation_gib
    if store == "resident":
        vram = sizes["total_bytes"] / GIB + activation_gib
    host_experts = experts if store == "ram" else 0.0
    ram = host_experts + (2 * layer if store == "ssd" else 0.0) + text_gib + runtime_ram_gib
    return {
        "store": store,
        "prefetch": bool(prefetch or store == "ssd"),
        "estimated_vram_gib": round(vram, 2),
        "estimated_host_ram_gib": round(ram, 2),
        "estimated_host_expert_store_gib": round(host_experts, 2),
        "assumes_full_dequantized_layer": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--vram-gib", type=float, default=32.0)
    parser.add_argument("--ram-gib", type=float, default=128.0)
    parser.add_argument("--activation-gib", type=float, default=13.0)
    parser.add_argument("--text-encoder-gib", type=float, default=52.0)
    parser.add_argument("--runtime-ram-gib", type=float, default=8.0)
    parser.add_argument("--mode", choices=("auto", "resident", "ram", "ssd"), default="auto")
    parser.add_argument("--no-prefetch", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    sizes = checkpoint_sizes(args.manifest)
    prefetch = not args.no_prefetch
    modes = ("resident", "ram", "ssd") if args.mode == "auto" else (args.mode,)
    plans = [evaluate_plan(sizes, mode, prefetch, args.activation_gib, args.text_encoder_gib, args.runtime_ram_gib) for mode in modes]
    for plan in plans:
        plan["fits_vram_budget"] = plan["estimated_vram_gib"] <= args.vram_gib
        plan["fits_ram_budget"] = plan["estimated_host_ram_gib"] <= args.ram_gib
        plan["fits"] = plan["fits_vram_budget"] and plan["fits_ram_budget"]
    selected = next((plan for plan in plans if plan["fits"]), None)
    if selected is None and args.mode == "auto":
        selected = next((plan for plan in reversed(plans) if plan["fits_vram_budget"]), plans[-1])
    result = {
        "checkpoint": {
            "format": sizes["format"],
            "format_version": sizes["format_version"],
            "total_gib": round(sizes["total_bytes"] / GIB, 2),
            "expert_gib": round(sizes["expert_bytes"] / GIB, 2),
            "nonexpert_gib": round(sizes["nonexpert_bytes"] / GIB, 2),
            "moe_layers": len(sizes["layers"]),
            "max_layer_nvfp4_gib": round(sizes["max_layer_nvfp4_bytes"] / GIB, 2),
            "max_layer_bf16_gib": round(sizes["max_layer_bf16_bytes"] / GIB, 2),
        },
        "budgets_gib": {"vram": args.vram_gib, "host_ram": args.ram_gib},
        "assumptions_gib": {
            "activation": args.activation_gib,
            "text_encoder": args.text_encoder_gib,
            "runtime_ram": args.runtime_ram_gib,
        },
        "plans": plans,
        "selected": selected,
        "environment": None if selected is None else {
            "MAGI2_MOE_QUANT": "nvfp4",
            "MAGI2_MOE_CPU_OFFLOAD": "0" if selected["store"] == "resident" else "1",
            "MAGI2_MOE_EXPERT_STORE": "ram" if selected["store"] == "resident" else selected["store"],
            "MAGI2_MOE_PREFETCH": "1" if selected["prefetch"] else "0",
        },
        "warning": "Estimates exclude unknown model-specific activation peaks; validate with the memory logger before production use.",
    }
    print(json.dumps(result, indent=2) if args.json else _text_report(result))
    return 0


def _text_report(result: dict) -> str:
    lines = [
        f"Checkpoint: {result['checkpoint']['total_gib']:.2f} GiB; "
        f"experts {result['checkpoint']['expert_gib']:.2f} GiB; "
        f"layers {result['checkpoint']['moe_layers']}",
        f"Budgets: {result['budgets_gib']['vram']:g} GiB VRAM, {result['budgets_gib']['host_ram']:g} GiB RAM",
    ]
    for plan in result["plans"]:
        lines.append(
            f"{plan['store']:8s} prefetch={str(plan['prefetch']):5s} "
            f"estimated VRAM={plan['estimated_vram_gib']:6.2f} GiB "
            f"RAM={plan['estimated_host_ram_gib']:6.2f} GiB fits={plan['fits']}"
        )
    if result["selected"] is not None:
        lines.append("Selected: " + " ".join(f"{key}={value}" for key, value in result["environment"].items()))
    lines.append(result["warning"])
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
