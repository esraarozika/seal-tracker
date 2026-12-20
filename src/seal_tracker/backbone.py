"""Strictly frozen Meta DINOv3 backbone loader, patch-grid preprocessing, and feature cache."""

from __future__ import annotations

import hashlib
import math
import os
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np
import torch
from torch import Tensor, nn

from seal_tracker._io import atomic_write_path
from seal_tracker.config import BackboneConfig

DEFAULT_IMAGE_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
DEFAULT_IMAGE_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


@runtime_checkable
class PatchBackbone(Protocol):
    """Minimal protocol shared by `FrozenDinoV3Backbone` and CPU test doubles."""

    @property
    def hidden_size(self) -> int: ...

    @property
    def patch_size(self) -> int: ...

    @property
    def config(self) -> BackboneConfig: ...

    def extract_patch_features(self, frames_bgr: Sequence[np.ndarray]) -> Tensor: ...

    def parameters(self, recurse: bool = True) -> Any: ...


def _snap_to_multiple(value: float, multiple: int) -> int:
    snapped = int(math.floor(value / multiple + 0.5)) * multiple
    return max(multiple, snapped)


def compute_snapped_hw(
    height: int,
    width: int,
    max_long_side: int,
    patch_size: int = 16,
) -> tuple[int, int]:
    """Compute aspect-ratio-preserving `(H, W)` snapped to multiples of `patch_size`."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Frame dimensions must be positive, got ({height}, {width})")
    if max_long_side <= 0:
        raise ValueError(f"max_long_side must be positive, got {max_long_side}")
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")

    long_side = max(height, width)
    if long_side > max_long_side:
        scaled_h = (height * max_long_side) / long_side
        scaled_w = (width * max_long_side) / long_side
    else:
        scaled_h = float(height)
        scaled_w = float(width)
    out_h = _snap_to_multiple(scaled_h, patch_size)
    out_w = _snap_to_multiple(scaled_w, patch_size)
    return out_h, out_w


def preprocess_frames_bgr(
    frames_bgr: Sequence[np.ndarray],
    *,
    max_long_side: int,
    patch_size: int = 16,
    image_mean: Sequence[float] = DEFAULT_IMAGE_MEAN,
    image_std: Sequence[float] = DEFAULT_IMAGE_STD,
) -> tuple[Tensor, tuple[int, int]]:
    """Resize BGR frames preserving aspect ratio, normalize, and return `(B, 3, H, W)` float32."""
    if not frames_bgr:
        raise ValueError("frames_bgr must contain at least one frame")

    first = frames_bgr[0]
    if first.ndim != 3 or first.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR frame (H, W, 3), got shape {first.shape}")
    height, width = int(first.shape[0]), int(first.shape[1])

    for idx, frame in enumerate(frames_bgr[1:], start=1):
        if frame.shape != (height, width, 3):
            raise ValueError(
                f"All frames in a batch must share shape ({height}, {width}, 3); "
                f"frame {idx} has shape {frame.shape}"
            )

    target_h, target_w = compute_snapped_hw(
        height=height,
        width=width,
        max_long_side=max_long_side,
        patch_size=patch_size,
    )
    interp = cv2.INTER_AREA if (target_h < height or target_w < width) else cv2.INTER_LINEAR

    mean = np.asarray(image_mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(image_std, dtype=np.float32).reshape(1, 1, 3)

    batch: list[np.ndarray] = []
    for frame in frames_bgr:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if (rgb.shape[0], rgb.shape[1]) != (target_h, target_w):
            rgb = cv2.resize(rgb, (target_w, target_h), interpolation=interp)
        norm = (rgb.astype(np.float32) / 255.0 - mean) / std
        batch.append(np.transpose(norm, (2, 0, 1)))

    tensor = torch.from_numpy(np.stack(batch, axis=0)).to(dtype=torch.float32)
    return tensor, (target_h // patch_size, target_w // patch_size)


def resolve_device_and_dtype(config: BackboneConfig) -> tuple[torch.device, torch.dtype]:
    """Resolve runtime device and compute dtype with safe CUDA/CPU fallbacks."""
    device_str = config.device
    if device_str is None:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    if device.type == "cpu":
        return device, torch.float32

    requested = _DTYPE_MAP[config.dtype]
    if device.type == "cuda" and requested == torch.bfloat16:
        if not torch.cuda.is_bf16_supported():
            return device, torch.float16
    return device, requested


def assert_backbone_frozen(backbone: nn.Module) -> None:
    """Assert every parameter in the backbone is frozen (`requires_grad=False`) and in eval mode."""
    if backbone.training:
        raise AssertionError("Backbone must remain in eval() mode, not train() mode")
    unfrozen = [name for name, p in backbone.named_parameters() if p.requires_grad]
    if unfrozen:
        raise AssertionError(
            f"Backbone must remain strictly frozen; found trainable parameters: {unfrozen[:5]}"
        )


def _is_auth_error(exc: Exception) -> bool:
    if type(exc).__name__ == "GatedRepoError":
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) in (401, 403):
        return True
    msg = str(exc).lower()
    return any(
        phrase in msg
        for phrase in (
            "401",
            "403",
            "gated",
            "unauthorized",
            "access to model",
            "hf_token",
            "access token",
            "invalid token",
            "authentication",
        )
    )


class FrozenDinoV3Backbone(nn.Module):
    """Strictly frozen Meta DINOv3 feature extractor returning dense `(B, C, H_p, W_p)` maps."""

    def __init__(
        self,
        model: nn.Module,
        config: BackboneConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        image_mean: Sequence[float] = DEFAULT_IMAGE_MEAN,
        image_std: Sequence[float] = DEFAULT_IMAGE_STD,
        cast_model_dtype: bool = True,
    ) -> None:
        super().__init__()
        self._config = config
        self.model = model
        self.device = device
        self.dtype = dtype
        self.image_mean = tuple(float(v) for v in image_mean)
        self.image_std = tuple(float(v) for v in image_std)

        model_cfg = getattr(model, "config", None)
        if model_cfg is None or not hasattr(model_cfg, "hidden_size"):
            raise ValueError("Loaded DINOv3 model must expose `model.config.hidden_size`")

        self._hidden_size = int(model_cfg.hidden_size)
        self._patch_size = int(getattr(model_cfg, "patch_size", 16))
        self.num_register_tokens = int(getattr(model_cfg, "num_register_tokens", 0))

        if cast_model_dtype:
            self.model.to(device=self.device, dtype=self.dtype)
        else:
            # AutoModel.from_pretrained already loaded weights in `dtype` while keeping
            # float32 buffers (e.g., 2D RoPE `inv_freq`) intact; only move device here.
            self.model.to(device=self.device)
        self._enforce_frozen()

    @property
    def config(self) -> BackboneConfig:
        return self._config

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def patch_size(self) -> int:
        return self._patch_size

    def _enforce_frozen(self) -> None:
        self.model.requires_grad_(False)
        for param in self.model.parameters():
            param.requires_grad = False
        super().train(False)
        self.model.eval()

    def train(self, mode: bool = True) -> FrozenDinoV3Backbone:
        """Override `nn.Module.train` so the DINOv3 backbone can never leave `eval()` mode."""
        super().train(False)
        self.model.eval()
        return self

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        config: BackboneConfig | None = None,
        *,
        image_mean: Sequence[float] = DEFAULT_IMAGE_MEAN,
        image_std: Sequence[float] = DEFAULT_IMAGE_STD,
    ) -> FrozenDinoV3Backbone:
        """Wrap an already-instantiated model (used for CPU tests without network calls)."""
        cfg = config if config is not None else BackboneConfig(device="cpu", dtype="float32")
        device, dtype = resolve_device_and_dtype(cfg)
        return cls(
            model=model,
            config=cfg,
            device=device,
            dtype=dtype,
            image_mean=image_mean,
            image_std=image_std,
            cast_model_dtype=True,
        )

    @classmethod
    def from_pretrained(
        cls,
        config: BackboneConfig | None = None,
        *,
        token: str | None = None,
    ) -> FrozenDinoV3Backbone:
        """Lazy-import `transformers` and load the frozen Meta DINOv3 checkpoint."""
        from transformers import AutoImageProcessor, AutoModel

        cfg = config if config is not None else BackboneConfig()
        device, dtype = resolve_device_and_dtype(cfg)
        hf_token = (
            token
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        )

        image_mean: Sequence[float] = DEFAULT_IMAGE_MEAN
        image_std: Sequence[float] = DEFAULT_IMAGE_STD
        try:
            processor = AutoImageProcessor.from_pretrained(cfg.model_id, token=hf_token)
            if hasattr(processor, "image_mean") and processor.image_mean is not None:
                image_mean = processor.image_mean
            if hasattr(processor, "image_std") and processor.image_std is not None:
                image_std = processor.image_std
        except Exception as exc:
            if _is_auth_error(exc):
                raise RuntimeError(
                    f"Failed to authenticate with Hugging Face for gated model {cfg.model_id!r}. "
                    "Set the HF_TOKEN environment variable (or Colab Secret 'HF_TOKEN') using an "
                    "approved Hugging Face access token."
                ) from exc
            warnings.warn(
                f"AutoImageProcessor.from_pretrained({cfg.model_id!r}) failed ({exc}); "
                "falling back to default ImageNet normalization statistics.",
                RuntimeWarning,
                stacklevel=2,
            )

        load_kwargs: dict[str, Any] = {
            "token": hf_token,
            "attn_implementation": cfg.attn_implementation,
            "dtype": dtype,
        }
        try:
            try:
                model = AutoModel.from_pretrained(cfg.model_id, **load_kwargs)
            except TypeError as type_exc:
                if "dtype" in str(type_exc):
                    load_kwargs.pop("dtype", None)
                    load_kwargs["torch_dtype"] = dtype
                    model = AutoModel.from_pretrained(cfg.model_id, **load_kwargs)
                else:
                    raise
        except Exception as exc:
            if _is_auth_error(exc):
                raise RuntimeError(
                    f"Failed to load gated Meta DINOv3 model {cfg.model_id!r}. "
                    "Ensure HF_TOKEN is set (via environment variable or Colab Secrets) and your "
                    "Hugging Face account has access to this repository."
                ) from exc
            raise

        return cls(
            model=model,
            config=cfg,
            device=device,
            dtype=dtype,
            image_mean=image_mean,
            image_std=image_std,
            cast_model_dtype=False,
        )

    def extract_patch_features(self, frames_bgr: Sequence[np.ndarray]) -> Tensor:
        """Extract dense `(B, C, H_p, W_p)` spatial patch embeddings with prefix tokens stripped."""
        pixel_values, (hp, wp) = preprocess_frames_bgr(
            frames_bgr,
            max_long_side=self._config.max_long_side,
            patch_size=self._patch_size,
            image_mean=self.image_mean,
            image_std=self.image_std,
        )
        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)

        with torch.no_grad():
            outputs = self.model(pixel_values=pixel_values)
            tokens = outputs.last_hidden_state
            prefix_tokens = 1 + self.num_register_tokens
            patch_tokens = tokens[:, prefix_tokens:, :]

            expected_patches = hp * wp
            if patch_tokens.shape[1] != expected_patches:
                raise RuntimeError(
                    f"Unexpected DINOv3 patch token count: got {patch_tokens.shape[1]} "
                    f"(total={tokens.shape[1]}, prefix={prefix_tokens}), "
                    f"expected {hp}x{wp}={expected_patches}"
                )

            bsz, _, channels = patch_tokens.shape
            feature_map = patch_tokens.reshape(bsz, hp, wp, channels).permute(0, 3, 1, 2)
            return feature_map.contiguous()


class FeatureCache:
    """Deterministic disk cache for half-precision frozen DINOv3 patch features."""

    def __init__(
        self,
        cache_dir: Path | str,
        *,
        model_id: str,
        max_long_side: int,
        storage_dtype: str = "bfloat16",
    ) -> None:
        if storage_dtype not in _DTYPE_MAP:
            raise ValueError(
                f"storage_dtype must be one of {sorted(_DTYPE_MAP)}, got {storage_dtype!r}"
            )
        self.cache_dir = Path(cache_dir)
        self.model_id = model_id
        self.max_long_side = int(max_long_side)
        self.storage_dtype_name = storage_dtype
        self.storage_dtype = _DTYPE_MAP[storage_dtype]

    def _entry_path(self, frame_bgr: np.ndarray, transform_tag: str) -> Path:
        hasher = hashlib.sha256()
        hasher.update(self.model_id.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(self.max_long_side).encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(transform_tag.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(self.storage_dtype_name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(frame_bgr.shape).encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(frame_bgr.tobytes())
        digest = hasher.hexdigest()[:32]
        return self.cache_dir / f"{digest}.pt"

    def get_or_compute(
        self,
        frame_bgr: np.ndarray,
        transform_tag: str,
        compute_fn: Callable[[], Tensor],
    ) -> Tensor:
        """Load cached CPU feature tensor or compute, cast to `storage_dtype`, and save."""
        path = self._entry_path(frame_bgr, transform_tag)
        if path.is_file():
            cached = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(cached, Tensor):
                return cached

        computed = compute_fn().detach().to(device="cpu", dtype=self.storage_dtype).contiguous()
        atomic_write_path(path, lambda tmp_path: torch.save(computed, tmp_path))
        return computed
