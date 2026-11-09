import pytest
import torch

from weathergen.train.trainer_base import parse_slurm_tasks_per_node
from weathergen.utils.device import (
    empty_cache,
    get_device,
    get_device_type,
    non_blocking_copy,
    set_device_type,
    supports_float64,
    supports_memory_pinning,
    synchronize,
)


@pytest.fixture(autouse=True)
def _reset_device_type():
    yield
    set_device_type("auto")


def test_get_device_without_accelerator(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    assert get_device_type() == "cpu"
    assert get_device(3) == torch.device("cpu")


def test_get_device_with_accelerator(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("mps"))
    assert get_device(0) == torch.device("mps", 0)


def test_set_device_type_forces_cpu(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
    set_device_type("cpu")
    assert get_device(1) == torch.device("cpu")
    set_device_type("auto")
    assert get_device(1) == torch.device("cuda", 1)


def test_set_device_type_rejects_unavailable_or_unknown(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    with pytest.raises(ValueError):
        set_device_type("cuda")
    with pytest.raises(ValueError):
        set_device_type("tpu")


@pytest.mark.parametrize(
    "device, expected",
    [("cuda:1", True), ("xpu", True), ("mps", False), ("cpu", False)],
)
def test_async_copy_device_types(device, expected):
    assert supports_memory_pinning(device) == expected
    assert non_blocking_copy(torch.device(device)) == expected


@pytest.mark.parametrize("device, expected", [("cuda:0", True), ("cpu", True), ("mps", False)])
def test_supports_float64(device, expected):
    assert supports_float64(device) == expected


def test_synchronize_and_empty_cache_cpu_are_noops():
    synchronize(torch.device("cpu"))
    empty_cache("cpu")


@pytest.mark.parametrize(
    "tasks_per_node, expected",
    [("1", 1), ("4", 4), ("16", 16), ("8(x4)", 8), ("12(x2),4", 12)],
)
def test_parse_slurm_tasks_per_node(tasks_per_node, expected):
    assert parse_slurm_tasks_per_node(tasks_per_node) == expected


def test_parse_slurm_tasks_per_node_invalid():
    with pytest.raises(ValueError):
        parse_slurm_tasks_per_node("")
