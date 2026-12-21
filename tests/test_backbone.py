"""Unit tests for frozen Meta DINOv3 backbone wrapper, preprocessing, and FeatureCache."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from seal_tracker.backbone import (
    FeatureCache,
    FrozenDinoV3Backbone,
    compute_snapped_hw,
    preprocess_frames_bgr,
    resolve_device_and_dtype,
)
from seal_tracker.config import BackboneConfig


class _FakeDinoV3Model(nn.Module):
    """Minimal mocked Hugging Face DINOv3 model returning CLS + register + patch tokens."""

    def __init__(
        self,
        hidden_size: int = 96,
        patch_size: int = 16,
        num_register_tokens: int = 4,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            patch_size=patch_size,
            num_register_tokens=num_register_tokens,
        )
        self.patch_embed = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.ones(1, 1, hidden_size) * 999.0)
        self.register_tokens = nn.Parameter(
            torch.ones(1, num_register_tokens, hidden_size) * -999.0
        )

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        grid = self.patch_embed(pixel_values)  # (B, C, H_p, W_p)
        bsz, ch, hp, wp = grid.shape
        patch_tokens = grid.flatten(2).transpose(1, 2)  # (B, H_p*W_p, C)
        cls = self.cls_token.expand(bsz, -1, -1)
        regs = self.register_tokens.expand(bsz, -1, -1)
        hidden = torch.cat([cls, regs, patch_tokens], dim=1)
        return SimpleNamespace(last_hidden_state=hidden)


@pytest.mark.parametrize(
    ("height", "width", "max_long_side", "patch_size", "expected_hw"),
    [
        (720, 1280, 896, 16, (512, 896)),  # 16:9 drone landscape
        (1280, 720, 896, 16, (896, 512)),  # 9:16 iPhone portrait
        (360, 640, 896, 16, (368, 640)),  # smaller than max_long_side: snap cleanly
        (100, 100, 224, 16, (96, 96)),  # small square
        (10, 12, 64, 16, (16, 16)),  # minimum 1 patch per side
    ],
)
def test_compute_snapped_hw_preserves_aspect_ratio_and_patch_multiples(
    height: int,
    width: int,
    max_long_side: int,
    patch_size: int,
    expected_hw: tuple[int, int],
) -> None:
    out_h, out_w = compute_snapped_hw(
        height=height,
        width=width,
        max_long_side=max_long_side,
        patch_size=patch_size,
    )
    assert out_h % patch_size == 0
    assert out_w % patch_size == 0
    assert (out_h, out_w) == expected_hw


def test_preprocess_frames_bgr_normalizes_and_snaps_without_squashing() -> None:
    frame = np.full((180, 320, 3), (10, 128, 240), dtype=np.uint8)
    tensor, (hp, wp) = preprocess_frames_bgr(
        [frame, frame],
        max_long_side=256,
        patch_size=16,
    )

    assert tensor.shape == (2, 3, hp * 16, wp * 16)
    assert wp > hp  # aspect ratio preserved (landscape stays landscape)
    assert tensor.dtype == torch.float32
    # BGR (10, 128, 240) -> RGB (240, 128, 10): Red channel > Blue channel after normalization
    assert float(tensor[0, 0].mean()) > float(tensor[0, 2].mean())


def test_backbone_module_lazy_imports_transformers() -> None:
    # Importing seal_tracker.backbone should not eagerly import transformers at module load.
    assert "seal_tracker.backbone" in sys.modules
    # Direct unit construction from injected model never needs network or transformers import.
    fake_model = _FakeDinoV3Model(hidden_size=48, patch_size=16, num_register_tokens=4)
    backbone = FrozenDinoV3Backbone.from_model(
        model=fake_model,
        config=BackboneConfig(max_long_side=128, device="cpu", dtype="float32"),
    )

    assert backbone.hidden_size == 48
    assert backbone.patch_size == 16
    assert backbone.num_register_tokens == 4
    assert backbone.training is False
    assert all(p.requires_grad is False for p in backbone.parameters())

    # Attempting to switch to train mode must keep backbone strictly frozen in eval mode
    backbone.train(True)
    assert backbone.training is False
    assert fake_model.training is False


def test_frozen_backbone_strips_cls_and_register_tokens_across_varied_aspect_ratios() -> None:
    fake_model = _FakeDinoV3Model(hidden_size=64, patch_size=16, num_register_tokens=4)
    backbone = FrozenDinoV3Backbone.from_model(
        model=fake_model,
        config=BackboneConfig(max_long_side=160, device="cpu", dtype="float32"),
    )

    landscape = np.random.default_rng(0).integers(0, 255, size=(90, 160, 3), dtype=np.uint8)
    portrait = np.random.default_rng(1).integers(0, 255, size=(160, 90, 3), dtype=np.uint8)

    feat_land = backbone.extract_patch_features([landscape, landscape])
    feat_port = backbone.extract_patch_features([portrait])

    assert feat_land.shape == (2, 64, 6, 10)  # 96x160 / 16
    assert feat_port.shape == (1, 64, 10, 6)  # 160x96 / 16
    assert feat_land.requires_grad is False
    # CLS/register sentinel values (+/-999) were cleanly stripped
    assert float(feat_land.abs().max()) < 100.0


def test_from_pretrained_uses_hf_token_and_raises_clear_error_on_gated_auth_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_calls: dict[str, object] = {}

    class _MockAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> _FakeDinoV3Model:
            recorded_calls["model_id"] = model_id
            recorded_calls["model_kwargs"] = kwargs
            return _FakeDinoV3Model(hidden_size=32, patch_size=16, num_register_tokens=4)

    class _MockAutoProcessor:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> SimpleNamespace:
            recorded_calls["proc_kwargs"] = kwargs
            return SimpleNamespace(
                image_mean=[0.485, 0.456, 0.406],
                image_std=[0.229, 0.224, 0.225],
            )

    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token")
    fake_transformers = SimpleNamespace(
        AutoModel=_MockAutoModel,
        AutoImageProcessor=_MockAutoProcessor,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    cfg = BackboneConfig(
        model_id="facebook/dinov3-vith16plus-pretrain-lvd1689m",
        device="cpu",
        dtype="bfloat16",
    )
    backbone = FrozenDinoV3Backbone.from_pretrained(cfg)
    assert recorded_calls["model_id"] == cfg.model_id
    assert recorded_calls["model_kwargs"]["token"] == "hf_test_secret_token"  # type: ignore[index]
    assert backbone.hidden_size == 32
    assert all(not p.requires_grad for p in backbone.parameters())

    # Simulate 401 gated repo failure without token
    class _FailingAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> None:
            raise OSError("401 Client Error: GatedRepoError for url")

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModel=_FailingAutoModel, AutoImageProcessor=_MockAutoProcessor),
    )
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        FrozenDinoV3Backbone.from_pretrained(cfg)


def test_feature_cache_roundtrips_half_precision_keyed_by_model_content_and_tag(
    tmp_path: Path,
) -> None:
    cache = FeatureCache(
        cache_dir=tmp_path / "cache",
        model_id="facebook/dinov3-vith16plus-pretrain-lvd1689m",
        max_long_side=896,
        storage_dtype="float16",
    )

    frame_a = np.zeros((64, 96, 3), dtype=np.uint8)
    frame_b = np.ones((64, 96, 3), dtype=np.uint8)
    calls = 0

    def _compute(frame: np.ndarray) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return torch.full((1, 16, 4, 6), float(frame.mean() + calls), dtype=torch.float32)

    first = cache.get_or_compute(frame_a, "orig", lambda: _compute(frame_a))
    second = cache.get_or_compute(frame_a, "orig", lambda: _compute(frame_a))
    hflip = cache.get_or_compute(frame_a, "hflip", lambda: _compute(frame_a))
    other_frame = cache.get_or_compute(frame_b, "orig", lambda: _compute(frame_b))

    assert calls == 3  # second call hit disk cache
    assert first.dtype == torch.float16
    assert torch.equal(first, second)
    assert not torch.equal(first, hflip)
    assert not torch.equal(first, other_frame)

    # Different model_id must not collide with existing cache entry
    other_model_cache = FeatureCache(
        cache_dir=tmp_path / "cache",
        model_id="facebook/dinov3-vitl16-pretrain-lvd1689m",
        max_long_side=896,
        storage_dtype="float16",
    )
    recomputed = other_model_cache.get_or_compute(frame_a, "orig", lambda: _compute(frame_a))
    assert calls == 4
    assert not torch.equal(first, recomputed)


def test_resolve_device_and_dtype_falls_back_to_float32_on_cpu() -> None:
    device, dtype = resolve_device_and_dtype(BackboneConfig(device="cpu", dtype="bfloat16"))
    assert device == torch.device("cpu")
    assert dtype == torch.float32


def test_from_pretrained_passes_dtype_first_and_falls_back_to_torch_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    class _ModernAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> _FakeDinoV3Model:
            calls.append(dict(kwargs))
            return _FakeDinoV3Model(hidden_size=32, patch_size=16, num_register_tokens=4)

    class _MockAutoProcessor:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                image_mean=[0.485, 0.456, 0.406],
                image_std=[0.229, 0.224, 0.225],
            )

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModel=_ModernAutoModel, AutoImageProcessor=_MockAutoProcessor),
    )
    cfg = BackboneConfig(model_id="facebook/dinov3-vith16plus-pretrain-lvd1689m", device="cpu")
    FrozenDinoV3Backbone.from_pretrained(cfg)
    assert len(calls) == 1
    assert "dtype" in calls[0]
    assert "torch_dtype" not in calls[0]

    # Legacy signature rejecting `dtype` falls back cleanly to `torch_dtype`
    legacy_calls: list[dict[str, object]] = []

    class _LegacyAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> _FakeDinoV3Model:
            legacy_calls.append(dict(kwargs))
            if "dtype" in kwargs:
                raise TypeError("from_pretrained() got an unexpected keyword argument 'dtype'")
            return _FakeDinoV3Model(hidden_size=32, patch_size=16, num_register_tokens=4)

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModel=_LegacyAutoModel, AutoImageProcessor=_MockAutoProcessor),
    )
    FrozenDinoV3Backbone.from_pretrained(cfg)
    assert len(legacy_calls) == 2
    assert "torch_dtype" in legacy_calls[1]


def test_from_pretrained_does_not_misclassify_non_auth_token_errors_and_warns_on_processor_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingProcessor:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> SimpleNamespace:
            raise ValueError("unexpected preprocessor_config schema")

    class _TokenKeywordErrorModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> _FakeDinoV3Model:
            raise ValueError("invalid num_register_tokens in config")

    class _WorkingAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> _FakeDinoV3Model:
            return _FakeDinoV3Model(hidden_size=32, patch_size=16, num_register_tokens=4)

    cfg = BackboneConfig(model_id="facebook/dinov3-vith16plus-pretrain-lvd1689m", device="cpu")

    # Non-auth model error containing the word "tokens" must not be rewritten as an HF_TOKEN error
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoModel=_TokenKeywordErrorModel,
            AutoImageProcessor=_FailingProcessor,
        ),
    )
    with pytest.warns(RuntimeWarning, match="AutoImageProcessor"), pytest.raises(
        ValueError, match="num_register_tokens"
    ):
        FrozenDinoV3Backbone.from_pretrained(cfg)

    # Non-auth processor failure emits a warning when falling back to ImageNet normalization
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModel=_WorkingAutoModel, AutoImageProcessor=_FailingProcessor),
    )
    with pytest.warns(RuntimeWarning, match="AutoImageProcessor"):
        backbone = FrozenDinoV3Backbone.from_pretrained(cfg)
    assert backbone.image_mean == (0.485, 0.456, 0.406)


def test_feature_cache_defaults_to_bfloat16_and_avoids_fp16_overflow(tmp_path: Path) -> None:
    cache = FeatureCache(
        cache_dir=tmp_path / "default_cache",
        model_id="facebook/dinov3-vith16plus-pretrain-lvd1689m",
        max_long_side=896,
    )
    frame = np.zeros((32, 48, 3), dtype=np.uint8)
    tensor = cache.get_or_compute(
        frame,
        "orig",
        lambda: torch.full((1, 8, 2, 3), 70_000.0, dtype=torch.float32),
    )

    assert cache.storage_dtype == torch.bfloat16
    assert tensor.dtype == torch.bfloat16
    assert torch.isfinite(tensor).all()


def test_resolve_device_and_dtype_handles_cuda_bfloat16_and_float16_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    device, dtype = resolve_device_and_dtype(BackboneConfig(device=None, dtype="bfloat16"))
    assert device == torch.device("cuda")
    assert dtype == torch.bfloat16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    device, dtype = resolve_device_and_dtype(BackboneConfig(device=None, dtype="bfloat16"))
    assert device == torch.device("cuda")
    assert dtype == torch.float16

    device_fp32, dtype_fp32 = resolve_device_and_dtype(
        BackboneConfig(device="cuda:0", dtype="float32")
    )
    assert device_fp32 == torch.device("cuda:0")
    assert dtype_fp32 == torch.float32


def test_from_pretrained_preserves_float32_rope_buffers_when_loading_bfloat16(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers.models.dinov3_vit import DINOv3ViTConfig, DINOv3ViTModel

    from seal_tracker import backbone as backbone_mod

    tiny_cfg = DINOv3ViTConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        patch_size=16,
        num_register_tokens=4,
    )
    model_dir = tmp_path / "tiny_dinov3"
    DINOv3ViTModel(tiny_cfg).save_pretrained(model_dir)

    # Simulate a CUDA bfloat16 runtime on CPU so AutoModel.from_pretrained loads weights in bf16
    # while keeping RoPE inv_freq buffers in float32.
    monkeypatch.setattr(
        backbone_mod,
        "resolve_device_and_dtype",
        lambda _cfg: (torch.device("cpu"), torch.bfloat16),
    )

    with pytest.warns(RuntimeWarning, match="AutoImageProcessor"):
        backbone = FrozenDinoV3Backbone.from_pretrained(
            BackboneConfig(model_id=str(model_dir), max_long_side=64, dtype="bfloat16")
        )

    assert backbone.model.embeddings.patch_embeddings.weight.dtype == torch.bfloat16
    inv_freq_buffers = [
        buf for name, buf in backbone.model.named_buffers() if name.split(".")[-1] == "inv_freq"
    ]
    assert inv_freq_buffers, "Expected at least one RoPE inv_freq buffer on DINOv3ViTModel"
    assert all(buf.dtype == torch.float32 for buf in inv_freq_buffers)
    assert all(not p.requires_grad for p in backbone.parameters())

    frame = np.full((32, 64, 3), 120, dtype=np.uint8)
    feats = backbone.extract_patch_features([frame])
    assert feats.shape == (1, 32, 2, 4)
    assert feats.dtype == torch.bfloat16
    assert torch.isfinite(feats).all()


