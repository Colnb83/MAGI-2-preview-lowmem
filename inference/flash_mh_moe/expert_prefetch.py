# Copyright (c) 2026 SandAI. All Rights Reserved.
# Apache-2.0.
"""Double-buffered host-to-GPU staging for NVFP4 MoE expert banks."""

from __future__ import annotations

import os

import torch


class LazyNVFP4Source:
    """File locations for one quantized expert bank in a safetensors checkpoint."""

    def __init__(self, key: str, file_map: dict[str, str], cold: bool = False) -> None:
        self.paths = {
            suffix: file_map[f"{key}{suffix}"]
            for suffix in (".weight", ".weight_scale", ".weight_scale_2")
        }
        self.key = key
        self.cold = cold

    def load(self, module: torch.nn.Module, name: str, device: torch.device) -> tuple[torch.Tensor, ...]:
        from safetensors import safe_open
        from inference.flash_mh_moe.nvfp4 import device_layout_from_file

        handles = {
            path: safe_open(path, framework="pt")
            for path in set(self.paths.values())
        }
        try:
            weight = handles[self.paths[".weight"]].get_tensor(f"{self.key}.weight")
            weight_scale = handles[self.paths[".weight_scale"]].get_tensor(f"{self.key}.weight_scale")
            scale = handles[self.paths[".weight_scale_2"]].get_tensor(f"{self.key}.weight_scale_2")
            param = getattr(module, name)
            bscale = getattr(module, f"{name}_bscale")
            codes = torch.empty(param.shape, dtype=torch.uint8, device=device)
            blocks = torch.empty(bscale.shape, dtype=torch.uint8, device=device)
            for e0 in range(0, param.shape[0], 256):
                packed, block_codes = device_layout_from_file(
                    weight[e0:e0 + 256].to(device),
                    weight_scale[e0:e0 + 256].to(device),
                )
                codes[e0:e0 + 256].copy_(packed)
                blocks[e0:e0 + 256].copy_(block_codes)
            return codes, blocks, scale.to(device=device, dtype=torch.float32).reshape(-1)
        finally:
            handles.clear()
            if self.cold:
                for path in set(self.paths.values()):
                    fd = os.open(path, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)


class ExpertPrefetcher:
    def __init__(self) -> None:
        self.copy_stream: torch.cuda.Stream | None = None
        self.staged: dict[int, dict[str, tuple[torch.Tensor, ...]]] = {}
        self.events: dict[int, torch.cuda.Event] = {}
        self.modules: dict[int, torch.nn.Module] = {}
        self.recycle: dict[str, list[tuple[torch.Tensor, ...]]] = {}
        self.hits = 0
        self.misses = 0

    def _schedule(self, module: torch.nn.Module, device: torch.device) -> None:
        key = module._moe_key
        if key in self.staged:
            return
        if self.copy_stream is None:
            self.copy_stream = torch.cuda.Stream(device)
        with torch.cuda.stream(self.copy_stream):
            tensors = {}
            for name in module._EXPERT_PARAM_NAMES:
                if module.ssd_experts:
                    tensors[name] = module._lazy_expert_sources[name].load(module, name, device)
                elif module.prefetch_late and self.recycle.get(name):
                    if not tensors:
                        self.copy_stream.wait_stream(torch.cuda.current_stream(device))
                    target = self.recycle[name].pop()
                    for tensor, suffix in zip(target, ("", "_bscale", "_scale")):
                        source = getattr(module, f"{name}{suffix}")
                        tensor.copy_(source, non_blocking=source.is_pinned())
                    tensors[name] = target
                else:
                    tensors[name] = tuple(
                        getattr(module, f"{name}{suffix}").to(
                            device, non_blocking=getattr(module, f"{name}{suffix}").is_pinned()
                        )
                        for suffix in ("", "_bscale", "_scale")
                    )
            self.staged[key] = tensors
            event = torch.cuda.Event()
            event.record(self.copy_stream)
            self.events[key] = event

    def begin(self, module: torch.nn.Module, next_module: torch.nn.Module | None) -> None:
        key = module._moe_key
        device = torch.device("cuda", torch.cuda.current_device())
        if key in self.staged:
            self.hits += 1
        else:
            self.misses += 1
        self.modules[key] = module
        if next_module is not None:
            self.modules[next_module._moe_key] = next_module
        self._schedule(module, device)
        event = self.events.pop(key, None)
        if event is not None:
            torch.cuda.current_stream(device).wait_event(event)
        module._staged_experts = self.staged[key]

        keep = {key}
        schedule_next = next_module
        if module.ssd_experts and os.environ.get("MAGI2_MOE_SSD_LOOKAHEAD") == "0":
            schedule_next = None
        if schedule_next is not None:
            keep.add(schedule_next._moe_key)
        for old_key in list(self.staged):
            if old_key not in keep:
                old_module = self.modules.get(old_key)
                if old_module is not None:
                    old_module._staged_experts = {}
                self.staged.pop(old_key)
                self.events.pop(old_key, None)
        if schedule_next is not None and not module.prefetch_late:
            self._schedule(schedule_next, device)

    def end(self, module: torch.nn.Module, next_module: torch.nn.Module | None) -> None:
        if not module.prefetch_late:
            return
        key = module._moe_key
        module._staged_experts = {}
        tensors = self.staged.pop(key, None)
        if tensors is not None:
            for name, tensor_tuple in tensors.items():
                if not module.ssd_experts:
                    self.recycle.setdefault(name, []).append(tensor_tuple)
        self.events.pop(key, None)
        if next_module is not None:
            self._schedule(next_module, torch.device("cuda", torch.cuda.current_device()))

    def release(self, module: torch.nn.Module, name: str, tensors: tuple[torch.Tensor, ...]) -> None:
        if not module.prefetch_late:
            return
        module._staged_experts.pop(name, None)
        current = self.staged.get(module._moe_key)
        if current is not None:
            current.pop(name, None)
        if not module.ssd_experts:
            self.recycle.setdefault(name, []).append(tensors)

    def reset(self) -> None:
        for module in self.modules.values():
            module._staged_experts = {}
        self.staged.clear()
        self.recycle.clear()
        self.events.clear()
        self.modules.clear()
        self.hits = 0
        self.misses = 0


expert_prefetcher = ExpertPrefetcher()
