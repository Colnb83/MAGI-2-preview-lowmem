# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
import os
import time

import torch
from safetensors import safe_open


class Qwen35SSDTextModel(torch.nn.Module):
    def __init__(self, model_path: str, precision: torch.dtype, skip_layer: int):
        super().__init__()
        from transformers.cache_utils import DynamicCache
        from transformers.masking_utils import create_causal_mask
        try:
            from transformers.masking_utils import create_recurrent_attention_mask
        except ImportError:
            def create_recurrent_attention_mask(attention_mask, past_key_values, **_kwargs):
                if (past_key_values is not None and past_key_values.has_previous_state()) or (
                    attention_mask is not None and torch.all(attention_mask == 1)
                ):
                    return None
                return attention_mask
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer,
            Qwen3_5RMSNorm,
            Qwen3_5TextRotaryEmbedding,
        )

        self.model_path = os.path.realpath(model_path)
        self.precision = precision
        self.skip_layer = skip_layer
        self.config = Qwen3_5TextConfig.from_pretrained(self.model_path)
        self.config._attn_implementation = "sdpa"
        self.layer_count = self.config.num_hidden_layers - skip_layer
        if self.layer_count <= 0 or self.layer_count > self.config.num_hidden_layers:
            raise ValueError(f"Text encoder skip_layer={skip_layer} is outside the model")

        with open(os.path.join(self.model_path, "model.safetensors.index.json")) as f:
            self._weight_map = json.load(f)["weight_map"]
        self._decoder_layer_cls = Qwen3_5DecoderLayer
        self._dynamic_cache_cls = DynamicCache
        self._create_causal_mask = create_causal_mask
        self._create_recurrent_attention_mask = create_recurrent_attention_mask

        with torch.device("meta"):
            self.embed_tokens = torch.nn.Embedding(
                self.config.vocab_size, self.config.hidden_size, self.config.pad_token_id
            )
            self.norm = Qwen3_5RMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps) if skip_layer == 0 else None
        self.embed_tokens.load_state_dict(
            {"weight": self._read_tensor("model.language_model.embed_tokens.weight").to(precision)},
            strict=True,
            assign=True,
        )
        if self.norm is not None:
            self.norm.load_state_dict(
                {"weight": self._read_tensor("model.language_model.norm.weight").to(precision)},
                strict=True,
                assign=True,
            )
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config=self.config)

    def _read_tensors(self, keys: list[str]) -> dict[str, torch.Tensor]:
        by_shard = {}
        for key in keys:
            by_shard.setdefault(self._weight_map[key], []).append(key)
        tensors = {}
        for filename, shard_keys in by_shard.items():
            with safe_open(
                os.path.join(self.model_path, filename), framework="pt", device="cpu"
            ) as handle:
                for key in shard_keys:
                    tensors[key] = handle.get_tensor(key).clone()
        return tensors

    def _read_tensor(self, key: str) -> torch.Tensor:
        return self._read_tensors([key])[key]

    def _load_layer(self, layer_idx: int) -> torch.nn.Module:
        prefix = f"model.language_model.layers.{layer_idx}."
        with torch.device("meta"):
            layer = self._decoder_layer_cls(self.config, layer_idx)
        device = self.embed_tokens.weight.device
        keys = [key for key in self._weight_map if key.startswith(prefix)]
        tensors = self._read_tensors(keys)
        state = {
            key.removeprefix(prefix): tensor.to(device=device, dtype=self.precision)
            for key, tensor in tensors.items()
        }
        layer.load_state_dict(state, strict=True, assign=True)
        del state
        layer.eval()
        layer.requires_grad_(False)
        return layer

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **_kwargs,
    ) -> torch.Tensor:
        started = time.monotonic()
        hidden_states = self.embed_tokens(input_ids)
        use_cache = self.config.use_cache if use_cache is None else use_cache
        past_key_values = self._dynamic_cache_cls(config=self.config) if use_cache else None

        position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device)
        position_ids = position_ids.view(1, 1, -1).expand(4, hidden_states.shape[0], -1)
        text_position_ids = position_ids[0]
        rotary_position_ids = position_ids[1:]

        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": hidden_states,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": text_position_ids,
        }
        masks = {
            "full_attention": self._create_causal_mask(**mask_kwargs),
            "linear_attention": self._create_recurrent_attention_mask(**mask_kwargs),
        }
        position_embeddings = self.rotary_emb(hidden_states, rotary_position_ids)

        print(
            f"[text-ssd] encoding {hidden_states.shape[1]} tokens through {self.layer_count} layers "
            f"on {hidden_states.device}",
            flush=True,
        )
        for layer_idx in range(self.layer_count):
            layer = self._load_layer(layer_idx)
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=masks[self.config.layer_types[layer_idx]],
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
            del layer
            if layer_idx == 0 or (layer_idx + 1) % 8 == 0 or layer_idx + 1 == self.layer_count:
                print(
                    f"[text-ssd] layer {layer_idx + 1}/{self.layer_count}, "
                    f"{time.monotonic() - started:.1f}s",
                    flush=True,
                )
        if self.norm is not None:
            hidden_states = self.norm(hidden_states)
        return hidden_states
