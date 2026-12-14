from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .hooks import apply_single_neuron_intervention


@dataclass(frozen=True)
class Intervention:
    layer: int
    neuron: int
    mode: str
    value: float | None
    generated_only: bool = True


def torch_dtype(name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]


class ModelRunner:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        model_cfg = cfg["model"]
        self.device = torch.device(model_cfg.get("device", "cuda:0" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_cfg["name"],
            revision=model_cfg.get("revision"),
            local_files_only=bool(model_cfg.get("local_files_only", False)),
            trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
        )
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_cfg["name"],
            revision=model_cfg.get("revision"),
            dtype=torch_dtype(model_cfg.get("dtype", "bfloat16")),
            local_files_only=bool(model_cfg.get("local_files_only", False)),
            trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
        )
        if cfg.get('determinism',{}).get('enabled',False):
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
            self.model.set_attn_implementation(cfg['determinism'].get('attention','eager'))
        self.model.to(self.device)
        self.model.eval()
        self.layers = self._find_transformer_layers()

    def _find_transformer_layers(self):
        candidates = [
            ("model.layers", getattr(getattr(self.model, "model", None), "layers", None)),
            ("transformer.h", getattr(getattr(self.model, "transformer", None), "h", None)),
            ("gpt_neox.layers", getattr(getattr(self.model, "gpt_neox", None), "layers", None)),
        ]
        for name, layers in candidates:
            if layers is not None and len(layers) > 0:
                self.layer_path = name
                return layers
        raise RuntimeError("Could not find transformer layers on the loaded model")

    def resolve_layer(self, spec: str | int) -> int:
        if isinstance(spec, int):
            return spec
        n_layers = len(self.layers)
        if spec == "auto_two_thirds":
            return min(n_layers - 1, max(0, int(round((n_layers - 1) * 2 / 3))))
        if spec == "auto_half":
            return min(n_layers - 1, max(0, int(round((n_layers - 1) / 2))))
        if spec == "auto_one_third":
            return min(n_layers - 1, max(0, int(round((n_layers - 1) / 3))))
        return int(spec)

    def down_proj(self, layer_index: int):
        mlp = getattr(self.layers[layer_index], "mlp", None)
        if mlp is None:
            raise RuntimeError(f"Layer {layer_index} has no mlp module")
        down = getattr(mlp, "down_proj", None)
        if down is None:
            raise RuntimeError(f"Layer {layer_index} mlp has no down_proj module")
        return down

    def format_prompt_for_model(self, prompt: str) -> str:
        model_cfg = self.cfg["model"]
        if not model_cfg.get("use_chat_template", False):
            return prompt
        if not getattr(self.tokenizer, "chat_template", None):
            return prompt
        kwargs = dict(model_cfg.get("chat_template_kwargs") or {})
        messages = [{"role": "user", "content": prompt}]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **kwargs,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    @contextlib.contextmanager
    def capture_down_proj_input(self, layer_index: int) -> Iterator[list[torch.Tensor]]:
        captured: list[torch.Tensor] = []

        def hook(_module, inputs):
            act = inputs[0]
            captured.append(act[:, -1, :].detach().float().cpu())

        handle = self.down_proj(layer_index).register_forward_pre_hook(hook)
        try:
            yield captured
        finally:
            handle.remove()

    @contextlib.contextmanager
    def apply_intervention(self, intervention: Intervention, prompt_length: int) -> Iterator[None]:
        def hook(_module, inputs):
            act = inputs[0]
            mode = "zero" if intervention.mode == "zero" else "clamp"
            changed = apply_single_neuron_intervention(
                act,
                intervention.neuron,
                mode,
                intervention.value,
                prompt_length=prompt_length,
                generated_only=intervention.generated_only,
            )
            return (changed,) + tuple(inputs[1:])

        handle = self.down_proj(intervention.layer).register_forward_pre_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    def collect_last_token_activations(self, prompts: list[str], layer_index: int) -> np.ndarray:
        rows: list[np.ndarray] = []
        with torch.inference_mode():
            for prompt in prompts:
                formatted = self.format_prompt_for_model(prompt)
                encoded = self.tokenizer(formatted, return_tensors="pt").to(self.device)
                with self.capture_down_proj_input(layer_index) as captured:
                    _ = self.model(**encoded)
                if not captured:
                    raise RuntimeError("Activation hook did not fire")
                rows.append(captured[-1][0].numpy())
        return np.stack(rows, axis=0)

    def generate_batch(self, prompts: list[str], intervention: Intervention | None = None) -> list[str]:
        if not prompts:
            return []
        gen_cfg = self.cfg["generation"]
        if gen_cfg.get("do_sample", False):
            raise ValueError("This pilot uses greedy decoding only")

        formatted = [self.format_prompt_for_model(prompt) for prompt in prompts]
        encoded = self.tokenizer(formatted, return_tensors="pt", padding=True)
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        prompt_length = input_ids.shape[1]

        generate_kwargs = {
            "input_ids": input_ids,
            "do_sample": False,
            "max_new_tokens": int(gen_cfg.get("max_new_tokens", 64)),
            "use_cache": True,
        }
        if attention_mask is not None:
            generate_kwargs["attention_mask"] = attention_mask
        if self.tokenizer.eos_token_id is not None:
            generate_kwargs["eos_token_id"] = self.tokenizer.eos_token_id
        if self.tokenizer.pad_token_id is not None:
            generate_kwargs["pad_token_id"] = self.tokenizer.pad_token_id

        ctx = self.apply_intervention(intervention, prompt_length) if intervention is not None else contextlib.nullcontext()
        with torch.inference_mode():
            with ctx:
                output_ids = self.model.generate(**generate_kwargs)
        generated = output_ids[:, prompt_length:]
        return [text.strip() for text in self.tokenizer.batch_decode(generated, skip_special_tokens=True)]

    def generate(self, prompt: str, intervention: Intervention | None = None) -> str:
        return self.generate_batch([prompt], intervention=intervention)[0]

    def hardware_info(self) -> dict:
        info = {
            "model_name": self.cfg["model"]["name"],
            "device": str(self.device),
            "layer_path": getattr(self, "layer_path", None),
            "num_layers": len(self.layers),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        if self.device.type == "cuda":
            info["cuda_device_index"] = self.device.index
            info["cuda_device_name"] = torch.cuda.get_device_name(self.device)
        return info
