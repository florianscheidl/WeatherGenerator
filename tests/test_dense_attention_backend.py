"""Tests for the dense attention backend switches and the Transformer Engine setup.

Transformer Engine is replaced by a stub module, so the tests run without a GPU and without
Transformer Engine installed.
"""

import os
import sys
import types

import pytest
import torch

from weathergen.model import attention
from weathergen.model.attention import MultiSelfAttentionHead, dense_attention_backend


class _StubDotProductAttention(torch.nn.Module):
    """Records its arguments and returns the values, flattened over the heads like TE."""

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs

    def forward(self, q, k, v):
        return v.flatten(-2)


@pytest.fixture
def stub_transformer_engine(monkeypatch):
    pytorch_module = types.ModuleType("transformer_engine.pytorch")
    pytorch_module.DotProductAttention = _StubDotProductAttention
    package = types.ModuleType("transformer_engine")
    package.pytorch = pytorch_module
    monkeypatch.setitem(sys.modules, "transformer_engine", package)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", pytorch_module)
    for name in [*attention._TE_FUSED_ATTENTION_ENV, *attention._TE_TOOLKIT_LIBRARY_HOMES]:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    attention._prepare_te_environment.cache_clear()


def test_missing_switch_means_flash():
    assert dense_attention_backend({}, "ae_global_dense_attention_backend") == "flash"


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="fe_dense_attention_backend"):
        dense_attention_backend(
            {"fe_dense_attention_backend": "sdpa"}, "fe_dense_attention_backend"
        )


def test_transformer_engine_head_requires_fused_attention(stub_transformer_engine):
    head = MultiSelfAttentionHead(
        64, num_heads=4, dropout_rate=0.1, attention_backend="transformer_engine"
    )

    assert head.te_attention.kwargs == {
        "num_attention_heads": 4,
        "kv_channels": 16,
        "attention_dropout": 0.1,
        "qkv_format": "bshd",
        "attn_mask_type": "no_mask",
    }
    assert {name: os.environ[name] for name in attention._TE_FUSED_ATTENTION_ENV} == (
        attention._TE_FUSED_ATTENTION_ENV
    )


def test_environment_overrides_are_kept(stub_transformer_engine, monkeypatch):
    monkeypatch.setenv("NVTE_FLASH_ATTN", "1")
    MultiSelfAttentionHead(64, num_heads=4, attention_backend="transformer_engine")
    assert os.environ["NVTE_FLASH_ATTN"] == "1"


def test_transformer_engine_rejects_softcap(stub_transformer_engine):
    with pytest.raises(ValueError, match="softcap"):
        MultiSelfAttentionHead(
            64, num_heads=4, softcap=30.0, attention_backend="transformer_engine"
        )


def test_flash_head_has_no_transformer_engine_module():
    assert MultiSelfAttentionHead(64, num_heads=4).te_attention is None


def test_transformer_engine_finds_the_pip_cuda_libraries(
    stub_transformer_engine, monkeypatch, tmp_path
):
    (tmp_path / "nvidia" / "cuda_nvrtc").mkdir(parents=True)
    (tmp_path / "nvidia" / "curand").mkdir()
    monkeypatch.setattr(attention.sysconfig, "get_path", lambda name: str(tmp_path))
    MultiSelfAttentionHead(64, num_heads=4, attention_backend="transformer_engine")
    assert os.environ["NVRTC_HOME"] == str(tmp_path / "nvidia" / "cuda_nvrtc")
    assert os.environ["CURAND_HOME"] == str(tmp_path / "nvidia" / "curand")
