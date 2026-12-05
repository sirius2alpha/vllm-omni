# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend native MX execution for ModelSlim H3 component deliveries.

Delivery dual-scale FP4 uses groups of 32, unlike the runtime's dual-level
kernel (512). The reader reconstructs FP32 weights using both scales, which are
narrowed to BF16 during weight staging (matching H3's runtime ``params_dtype``)
before single-scale MX encoding. That BF16 staging step is an accepted part of
the error budget relative to 4/8-bit MX group quantization. No floating GEMM
fallback is used.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from types import MethodType
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.utils import replace_parameter

from vllm_omni.quantization.int8_config import LazyWeightMixin

from .offline_quantization import (
    MX4_DUAL_SCHEME,
    MX4_SINGLE_SCHEME,
    MX4_W4A8_SCHEMES,
    MX8_SCHEME,
    MX_SCHEMES,
    require_native_family,
)

if TYPE_CHECKING:
    from .offline_quantization import OfflineComponentCheckpoint

logger = init_logger(__name__)
_OUTPUT_CHUNK = 32768
_EXECUTED_MODES: set[tuple[int, int]] = set()


def _target_spec(scheme: str) -> tuple[int, int] | None:
    if scheme in {MX4_SINGLE_SCHEME, MX4_DUAL_SCHEME}:
        return (4, 4)
    if scheme in MX4_W4A8_SCHEMES:
        return (4, 8)
    return (8, 8) if scheme == MX8_SCHEME else None


def _target_bits(scheme: str) -> int | None:
    spec = _target_spec(scheme)
    return spec[0] if spec is not None else None


@torch.no_grad()
def quantize_mx_weight(weight: torch.Tensor, bits: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a reconstructed matrix once; return plain transportable bytes."""
    import torch_npu

    if device.type != "npu" or bits not in (4, 8):
        raise ValueError("H3 native MX requires an NPU and bits=4 or bits=8")
    require_native_family("mx", device)
    if weight.ndim != 2 or min(weight.shape) <= 0 or not torch.isfinite(weight).all():
        raise ValueError("native MX weight must be a finite matrix")
    padded_k = (weight.shape[1] + 63) // 64 * 64
    dtype = torch_npu.float4_e2m1fn_x2 if bits == 4 else torch_npu.float8_e4m3fn
    weights, scales = [], []
    for chunk in weight.split(_OUTPUT_CHUNK, dim=0):
        chunk = chunk.to(device=device, dtype=torch.bfloat16)
        chunk = nn.functional.pad(chunk, (0, padded_k - weight.shape[1]))
        q, scale = torch_npu.npu_dynamic_mx_quant(
            chunk, dst_type=dtype, axis=-1, block_size=32, round_mode="rint", scale_alg=0
        )
        weights.append(q.view(torch.uint8))
        scales.append(scale.reshape(chunk.shape[0], -1, 2))
    return torch.cat(weights).contiguous(), torch.cat(scales).contiguous()


def native_mx_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bits: int,
    bias: torch.Tensor | None,
    *,
    act_bits: int | None = None,
    mul_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dynamic MX activations and native low-bit GEMM, including W4A8 and wide H3 AdaLN."""
    a_bits = bits if act_bits is None else act_bits
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(
            "native MX activations must be FP16, BF16, or FP32; packed weight dtype is not an activation dtype"
        )

    import torch_npu

    if x.device.type != "npu" or weight.device != x.device or scale.device != x.device:
        raise ValueError("native MX inputs, weight, and scale must reside on the same NPU")
    require_native_family("mx", x.device)
    if bits not in (4, 8) or a_bits not in (4, 8) or x.ndim < 1 or weight.ndim != 2 or weight.dtype != torch.uint8:
        raise ValueError("native MX requires bits=4/8, byte matrix storage, and a floating activation")
    if scale.dtype != torch.uint8 or scale.shape != (
        weight.shape[0],
        (weight.shape[1] * (2 if bits == 4 else 1)) // 64,
        2,
    ):
        raise ValueError("native MX scale layout must match weight output rows and K groups")
    if bias is not None and (
        bias.shape != (weight.shape[0],) or not bias.is_floating_point() or bias.device != x.device
    ):
        raise ValueError("native MX bias must match floating output channels on the same NPU")
    if mul_scale is not None:
        if mul_scale.device != x.device or mul_scale.ndim != 1 or mul_scale.shape[0] != x.shape[-1]:
            raise ValueError("native MX mul_scale must match input channels on the same NPU")
        x = x * mul_scale.to(dtype=x.dtype)
    shape, output_dtype = x.shape, x.dtype
    padded_k = weight.shape[1] * (2 if bits == 4 else 1)
    if shape[-1] > padded_k:
        raise ValueError("native MX input exceeds the prepared weight width")
    x = x.reshape(-1, shape[-1]).to(torch.bfloat16)
    x = nn.functional.pad(x, (0, padded_k - shape[-1]))
    act_mx_dtype = torch_npu.float4_e2m1fn_x2 if a_bits == 4 else torch_npu.float8_e4m3fn
    w_mx_dtype = torch_npu.float4_e2m1fn_x2 if bits == 4 else torch_npu.float8_e4m3fn
    xq, xs = torch_npu.npu_dynamic_mx_quant(
        x, dst_type=act_mx_dtype, axis=-1, block_size=32, round_mode="rint", scale_alg=0
    )
    outputs = []
    for offset in range(0, weight.shape[0], _OUTPUT_CHUNK):
        w = weight[offset : offset + _OUTPUT_CHUNK]
        if bits == 4 and w.storage_offset() != 0:
            # The FP4 override reinterprets uint8 storage offsets in nibble
            # units. Rebase DLO views and later AdaLN chunks before dispatch;
            # contiguous() can return the same view with its nonzero offset.
            # Copy at most one output chunk, keeping native low-bit compute.
            w = w.clone()
        elif bits == 8:
            w = w.view(torch.float8_e4m3fn)
        # Keep BF16 output for the documented native MX kernel contract. Audio
        # VAE's public FP32 boundary is restored after the low-bit multiply.
        mm_kwargs: dict[str, object] = {
            "x2_dtype": w_mx_dtype,
            "scale_dtype": torch_npu.float8_e8m0fnu,
            "pertoken_scale": xs,
            "pertoken_scale_dtype": torch_npu.float8_e8m0fnu,
            "output_dtype": torch.bfloat16,
            "group_sizes": [0, 0, 32] if (bits == 4 and a_bits == 8) else [1, 1, 32],
        }
        if not (bits == 4 and a_bits == 8):
            mm_kwargs["x1_dtype"] = act_mx_dtype
        y = torch_npu.npu_quant_matmul(
            xq,
            w.transpose(0, 1),
            scale[offset : offset + _OUTPUT_CHUNK].transpose(0, 1),
            **mm_kwargs,
        )
        outputs.append(y)
    output = torch.cat(outputs, dim=-1).to(output_dtype)
    mode_key = (bits, a_bits)
    if mode_key not in _EXECUTED_MODES:
        logger.info(
            "H3 native MX executed W%dA%d: npu_dynamic_mx_quant + npu_quant_matmul; "
            "activation=%s weight_storage=%s output=%s group=32",
            bits,
            a_bits,
            xq.dtype,
            weight.dtype,
            output.dtype,
        )
        _EXECUTED_MODES.add(mode_key)
    if bias is not None:
        output = output + bias.to(output_dtype)
    return output.reshape(*shape[:-1], weight.shape[0])


class NativeMXLinear(nn.Module):
    """VAE Linear with byte storage and a floating input/output contract.

    ``weight.dtype`` describes packed storage, never the activation dtype.
    Checkpoint callers that inspect it must use the adapter installed below.
    """

    def __init__(self, linear: nn.Linear, bits: int, device: torch.device) -> None:
        super().__init__()
        self.in_features, self.out_features, self.bits = linear.in_features, linear.out_features, bits
        weight, scale = quantize_mx_weight(linear.weight, bits, device)
        storage_device = linear.weight.device
        self.weight = nn.Parameter(weight.to(storage_device), requires_grad=False)
        self.weight_scale = nn.Parameter(scale.to(storage_device), requires_grad=False)
        self.register_parameter("bias", linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError("native MX input does not match logical Linear width")
        return native_mx_linear(x, self.weight, self.weight_scale, self.bits, self.bias)


def _with_native_mx_activation_dtype(original: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    @wraps(original)
    def linear_with_module_dtype(
        linear: nn.Module, tensor: torch.Tensor, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        if not isinstance(linear, NativeMXLinear):
            return original(linear, tensor, out_dtype)
        # Do not infer activation precision from uint8 MX weight storage. The
        # cast must be avoided here: converting back inside forward is too late.
        output = linear(tensor)
        return output if out_dtype is None else output.to(out_dtype)

    setattr(linear_with_module_dtype, "_h3_native_mx_activation_aware", True)
    return linear_with_module_dtype


def _native_mx_causal_attention(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Checkpoint audio attention, routing QKV through the native module.

    The checkpoint uses F.linear(qkv.weight, external_bias), bypassing forward.
    Its QKV has no internal bias; apply its separate Q/K/V biases exactly once.
    Attention itself and the checkpoint's head reduction remain floating point.
    """
    batch, sequence, _ = x.shape
    qkv = self.qkv(x)
    bias = torch.cat((self.q_bias, self.zero_k_bias, self.v_bias))
    qkv = qkv + bias.to(dtype=qkv.dtype)
    q, k, v = qkv.reshape(batch, sequence, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    x = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
    if self.in_dim > self.out_dim:
        x = torch.mean(x, dim=1)
        if self.in_dim // self.num_heads != self.out_dim:
            x = nn.functional.adaptive_avg_pool1d(x, self.out_dim)
    else:
        x = x.transpose(1, 2).reshape(batch, sequence, -1)
    return self.proj(x)


def _install_native_mx_vae_callers(model: nn.Module) -> None:
    for module in model.modules():
        # Remote video VAE functions share their checkpoint module namespace.
        # Dispatch only NativeMXLinear differently; floating models using that
        # same namespace still delegate to the original helper unchanged.
        namespace = getattr(type(module).forward, "__globals__", {})
        helper = namespace.get("_linear_with_module_dtype")
        if callable(helper) and not getattr(helper, "_h3_native_mx_activation_aware", False):
            namespace["_linear_with_module_dtype"] = _with_native_mx_activation_dtype(helper)

        qkv = getattr(module, "qkv", None)
        if not isinstance(qkv, NativeMXLinear) or not hasattr(module, "q_bias"):
            continue
        required = ("zero_k_bias", "v_bias", "in_dim", "out_dim", "num_heads", "head_dim", "proj")
        if not all(hasattr(module, attr) for attr in required) or qkv.bias is not None:
            raise ValueError(
                "unsupported native MX audio attention contract: expected bias-free QKV and external biases"
            )
        if qkv.in_features != module.in_dim or qkv.out_features != 3 * module.num_heads * module.head_dim:
            raise ValueError("unsupported native MX audio attention QKV shape")
        module.forward = MethodType(_native_mx_causal_attention, module)


def install_native_mx_vae(model: nn.Module, checkpoint: OfflineComponentCheckpoint, device: torch.device) -> int:
    """Replace only delivery-quantized Linear modules before staging is built."""
    count = 0
    for name in checkpoint.tensors:
        if not name.endswith(".weight"):
            continue
        bits = _target_bits(checkpoint.description.get(name, "FLOAT"))
        if bits is None:
            continue
        path = name.removesuffix(".weight")
        linear = model.get_submodule(path)
        if not isinstance(linear, nn.Linear):
            raise ValueError(f"native MX VAE weight does not target Linear: {path}")
        parent_path, _, child = path.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, child, NativeMXLinear(linear, bits, device))
        count += 1
    if count:
        _install_native_mx_vae_callers(model)
    logger.info("Installed H3 native MX VAE mode=%s matrices=%d", checkpoint.execution_mode, count)
    return count


class NativeMXLinearMethod(LazyWeightMixin, LinearMethodBase):
    """TP-aware lazy loading followed by native MX conversion once per layer."""

    def __init__(self, bits: int, act_bits: int | None = None, *, has_mul_scale: bool = False) -> None:
        self.bits = bits
        self.act_bits = bits if act_bits is None else act_bits
        self.has_mul_scale = has_mul_scale

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        layer._native_mx_storage_device = layer._load_device
        if self.has_mul_scale:
            mul_param = nn.Parameter(
                torch.ones(input_size_per_partition, device=layer._load_device, dtype=torch.float32),
                requires_grad=False,
            )

            def _load_mul_scale(
                param: nn.Parameter,
                loaded_weight: torch.Tensor,
                loaded_shard_id: str | int | None = None,
            ) -> None:
                del loaded_shard_id
                if loaded_weight.shape[0] > input_size_per_partition:
                    tp_rank = getattr(layer, "_tp_rank", 0)
                    start_idx = tp_rank * input_size_per_partition
                    loaded_weight = loaded_weight.narrow(0, start_idx, input_size_per_partition)
                param.data.copy_(loaded_weight.to(device=param.device, dtype=param.dtype))

            mul_param.weight_loader = _load_mul_scale  # type: ignore[attr-defined]
            layer.register_parameter("mul_scale", mul_param)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        from vllm_omni.diffusion.distributed.utils import get_local_device

        storage_device = layer._native_mx_storage_device
        weight, scale = quantize_mx_weight(layer.weight, self.bits, get_local_device())
        replace_parameter(layer, "weight", weight.to(storage_device))
        layer.register_parameter("weight_scale", nn.Parameter(scale.to(storage_device), requires_grad=False))
        layer._already_called_process_weights_after_loading = True

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim < 1 or x.shape[-1] != layer.input_size_per_partition:
            raise ValueError("native MX input does not match logical TP width")
        return native_mx_linear(
            x,
            layer.weight,
            layer.weight_scale,
            self.bits,
            bias,
            act_bits=self.act_bits,
            mul_scale=getattr(layer, "mul_scale", None),
        )


class H3NativeMXConfig(QuantizationConfig):
    """Delivery-driven model-local MX config; no global quantization override."""

    delivery_schemes = MX_SCHEMES

    def __init__(self, targets: dict[str, int]) -> None:
        super().__init__()
        self.targets = targets

    def get_name(self) -> str:
        return "h3_native_mx"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> H3NativeMXConfig:
        raise ValueError("H3 native MX is selected through offline_quantization.execution_mode")

    def get_quant_method(self, layer: nn.Module, prefix: str) -> LinearMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        bits = self.targets.get(prefix.removeprefix("transformer."))
        return NativeMXLinearMethod(bits) if bits else UnquantizedLinearMethod()

    def validate_model_targets(self, model: nn.Module) -> None:
        installed = {
            name: module.quant_method.bits
            for name, module in model.named_modules()
            if isinstance(getattr(module, "quant_method", None), NativeMXLinearMethod)
        }
        if installed != self.targets:
            missing = sorted(self.targets.keys() - installed.keys())
            mismatched = sorted(
                name for name in self.targets.keys() & installed.keys() if installed[name] != self.targets[name]
            )
            extra = sorted(installed.keys() - self.targets.keys())
            raise ValueError(
                f"native MX targets must all use native methods; "
                f"missing={missing} bits_mismatch={mismatched} extra={extra}"
            )

    @classmethod
    def from_checkpoint(cls, checkpoint: OfflineComponentCheckpoint) -> H3NativeMXConfig:
        from .fasth3 import _resolve_native_target

        schemes: dict[str, set[str]] = {}
        for name in checkpoint.tensors:
            if not name.endswith(".weight"):
                continue
            module = name.removesuffix(".weight")
            if checkpoint.diffusers_weights:
                target = _resolve_native_target(module)
                if target is None:
                    raise ValueError(f"unsupported native MX H3 projection: {module}")
                module = target[0]
            scheme = checkpoint.description.get(name, "FLOAT")
            allowed = cls.delivery_schemes
            if scheme != "FLOAT" and scheme not in allowed:
                raise ValueError(f"{cls.__name__} incompatible delivery format: {scheme}")
            schemes.setdefault(module, set()).add(scheme)
        targets = {}
        for name, values in schemes.items():
            if len(values) != 1:
                raise ValueError(f"native MX fused projections must share one delivery scheme: {name}")
            if (bits := _target_bits(next(iter(values)))) is not None:
                targets[name] = bits
        logger.info("H3 native MX mode=%s target_modules=%d", checkpoint.execution_mode, len(targets))
        return cls(targets)


class H3TextEncoderNativeMXConfig(H3NativeMXConfig):
    """Delivery-driven native MX config for 50-layer MiniMax-H3 Qwen3-VL text encoder."""

    delivery_schemes = MX_SCHEMES

    def __init__(
        self,
        targets: dict[str, tuple[int, int]],
        mul_scale_targets: set[str] | None = None,
    ) -> None:
        QuantizationConfig.__init__(self)
        self.targets = targets
        self.mul_scale_targets = mul_scale_targets or set()

    def get_name(self) -> str:
        return "h3_text_encoder_native_mx"

    def get_quant_method(self, layer: nn.Module, prefix: str) -> LinearMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        key = prefix.removeprefix("text_encoder.")
        spec = self.targets.get(key)
        if spec is None:
            return UnquantizedLinearMethod()
        w_bits, a_bits = spec
        return NativeMXLinearMethod(w_bits, a_bits, has_mul_scale=(key in self.mul_scale_targets))

    def validate_model_targets(self, model: nn.Module) -> None:
        installed = {
            name: (module.quant_method.bits, module.quant_method.act_bits)
            for name, module in model.named_modules()
            if isinstance(getattr(module, "quant_method", None), NativeMXLinearMethod)
        }
        if installed != self.targets:
            missing = sorted(self.targets.keys() - installed.keys())
            mismatched = sorted(
                name for name in self.targets.keys() & installed.keys() if installed[name] != self.targets[name]
            )
            extra = sorted(installed.keys() - self.targets.keys())
            raise ValueError(
                f"text_encoder native MX targets mismatch; "
                f"missing={missing[:8]} bits_mismatch={mismatched[:8]} extra={extra[:8]}"
            )

    @classmethod
    def from_checkpoint(cls, checkpoint: OfflineComponentCheckpoint) -> H3TextEncoderNativeMXConfig:
        import re as _re

        from .encoder import MINIMAX_H3_QWEN3VL_SELECTED_LM_LAYER

        schemes: dict[str, set[str]] = {}
        mul_scale_targets: set[str] = set()
        for name in checkpoint.tensors:
            if not name.startswith("model.language_model.layers."):
                continue
            rest = name[len("model.language_model.") :]
            m_layer = _re.match(r"layers\.(\d+)\.", rest)
            if m_layer is None or int(m_layer.group(1)) >= MINIMAX_H3_QWEN3VL_SELECTED_LM_LAYER:
                continue
            kind = rest.rpartition(".")[2]
            if kind not in {"weight", "mul_scale"}:
                continue
            mod_rel = rest.rpartition(".")[0]
            if mod_rel.endswith((".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj")):
                target_mod = "text_model." + mod_rel.rpartition(".")[0] + ".qkv_proj"
            elif mod_rel.endswith((".mlp.gate_proj", ".mlp.up_proj")):
                target_mod = "text_model." + mod_rel.rpartition(".")[0] + ".gate_up_proj"
            else:
                target_mod = "text_model." + mod_rel
            if kind == "mul_scale":
                mul_scale_targets.add(target_mod)
                continue
            scheme = checkpoint.description.get(name, "FLOAT")
            if scheme != "FLOAT" and scheme not in cls.delivery_schemes:
                raise ValueError(f"{cls.__name__} incompatible delivery format: {scheme}")
            schemes.setdefault(target_mod, set()).add(scheme)

        targets: dict[str, tuple[int, int]] = {}
        for mod_name, values in schemes.items():
            if len(values) != 1:
                raise ValueError(
                    f"text_encoder native MX fused projections must share one delivery scheme: {mod_name}: {values}"
                )
            spec = _target_spec(next(iter(values)))
            if spec is not None:
                targets[mod_name] = spec

        w4a8_n = sum(1 for v in targets.values() if v == (4, 8))
        w8a8_n = sum(1 for v in targets.values() if v == (8, 8))
        w4a4_n = sum(1 for v in targets.values() if v == (4, 4))
        logger.info(
            "H3 text_encoder native MX mode=%s target_modules=%d w4a8=%d w8a8=%d w4a4=%d mul_scale=%d",
            checkpoint.execution_mode,
            len(targets),
            w4a8_n,
            w8a8_n,
            w4a4_n,
            len(mul_scale_targets),
        )
        return cls(targets, mul_scale_targets=mul_scale_targets)
