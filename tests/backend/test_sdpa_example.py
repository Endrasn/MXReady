from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

EXAMPLE = (
    Path(__file__).resolve().parents[2] / "examples/verification/flash-attention-sdpa/check.py"
)


@pytest.fixture
def check():
    spec = importlib.util.spec_from_file_location("sdpa_example", EXAMPLE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reference_cli_uses_no_site_packages_and_has_independent_anchors(tmp_path):
    run = subprocess.run(
        [sys.executable, "-I", "-S", str(EXAMPLE), "reference"],
        cwd=tmp_path,
        capture_output=True,
        check=False,
        text=True,
        timeout=20,
    )
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result["mode"] == "reference-only"
    assert result["execution_status"] == "not-run"
    assert result["executed_device"] is None
    assert result["comparison"]["status"] == "not-run"
    assert result["case"]["shape_bhld"] == [1, 2, 3, 64]
    assert len(result["fixture_sha256"]) == len(result["script_sha256"]) == 64
    values = result["reference_output_bhld"]
    assert len(values) == 1
    assert len(values[0]) == 2
    assert all(len(row) == 64 for head in values[0] for row in head)
    # Causal position zero has a single visible key, so it gives V[0] exactly.
    assert values[0][0][0] == [1.0, -1.0, 0.5, 2.0] * 16
    assert values[0][1][0] == [-1.0, 2.0, 1.0, 0.5] * 16
    # Head 0, position 1 sees logits (1, -1), but never the third value.
    assert values[0][0][1][0] == pytest.approx((math.e**2 + 3) / (math.e**2 + 1))
    # Head 0, position 2 sees logits (0, 1, -1), which also checks the final causal row.
    assert values[0][0][2][0] == pytest.approx(
        (1 + 3 * math.e - 2 / math.e) / (1 + math.e + 1 / math.e)
    )


def test_sdpa_requires_explicit_device(check):
    with pytest.raises(SystemExit) as raised:
        check.main(["sdpa"])
    assert raised.value.code == 2


def test_missing_pytorch_keeps_execution_unclaimed(check, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert check.main(["sdpa", "--device", "cpu"]) == 3
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "cpu-sdpa"
    assert result["execution_status"] == "not-run"
    assert result["executed_device"] is None
    assert result["reason"] == "pytorch-unavailable"
    assert result["comparison"]["status"] == "not-run"


def fake_torch(monkeypatch, check, *, device="cpu", available=True, change=None):
    calls = []
    output = check.reference_output()
    if change is not None:
        output[0][0][0][0] = change

    def tensor(values, *, dtype, device):
        calls.append(("tensor", values, dtype, device))
        return SimpleNamespace(device=device, dtype=dtype)

    def sdpa(q, k, v, **options):
        calls.append(("sdpa", (q, k, v), options))
        return SimpleNamespace(
            device=device, dtype="float16", shape=(1, 2, 3, 64), cpu=lambda: output_tensor
        )

    output_tensor = SimpleNamespace(tolist=lambda: output)
    torch = SimpleNamespace(
        __version__="mock-only",
        version=SimpleNamespace(cuda=None, hip=None),
        cuda=SimpleNamespace(
            is_available=lambda: available,
            device_count=lambda: 1,
            get_device_name=lambda _: "Synthetic device",
        ),
        device=lambda selected: selected,
        float16="float16",
        tensor=tensor,
        nn=SimpleNamespace(functional=SimpleNamespace(scaled_dot_product_attention=sdpa)),
        inference_mode=nullcontext,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    return calls


@pytest.mark.parametrize(
    ("change", "code", "status"),
    [(None, 0, "passed"), (1.5, 1, "failed"), (float("nan"), 1, "failed")],
)
def test_sdpa_exit_codes_and_mismatch_measurement(check, monkeypatch, capsys, change, code, status):
    calls = fake_torch(monkeypatch, check, change=change)
    assert check.main(["sdpa", "--device", "cpu"]) == code
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "cpu-sdpa"
    assert result["execution_status"] == "completed"
    assert result["executed_device"] == "cpu"
    comparison = result["comparison"]
    assert comparison["status"] == status
    assert comparison["mismatched_values"] == (0 if change is None else 1)
    if change == 1.5:
        assert comparison["max_absolute_error"] == pytest.approx(0.5)
        assert comparison["max_relative_error"] == pytest.approx(0.5)
    if change is not None and math.isnan(change):
        assert comparison["nonfinite_values"] == 1
        assert comparison["max_absolute_error"] is None
    assert [call[2:] for call in calls[:3]] == [("float16", "cpu")] * 3
    assert calls[3][2] == {"attn_mask": None, "dropout_p": 0.0, "is_causal": True, "scale": 0.125}


@pytest.mark.parametrize(
    ("device", "available", "extra", "expected"),
    [
        ("cuda:0", False, [], "device-unavailable"),
        ("cuda:1", True, [], "device-unavailable"),
        ("cuda:0", True, ["--expect-device-name", "C500"], "device-name-mismatch"),
    ],
)
def test_unavailable_or_wrong_device_never_calls_torch(
    check, monkeypatch, capsys, device, available, extra, expected
):
    calls = fake_torch(monkeypatch, check, available=available)
    assert check.main(["sdpa", "--device", device, *extra]) == 3
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "device-sdpa"
    assert result["requested_device"] == device
    assert result["executed_device"] is None
    assert result["execution_status"] == "not-run"
    assert result["comparison"]["status"] == "not-run"
    assert result["reason"] == expected
    assert not calls


def test_unexpected_cpu_output_does_not_claim_device_execution(check, monkeypatch, capsys):
    fake_torch(monkeypatch, check, device="cpu")
    assert check.main(["sdpa", "--device", "cuda:0"]) == 3
    result = json.loads(capsys.readouterr().out)
    assert result["execution_status"] == "failed"
    assert result["reason"] == "unexpected-output"
    assert result["executed_device"] is None
    assert result["comparison"]["status"] == "not-run"


def test_explicit_device_is_forwarded_and_reported(check, monkeypatch, capsys):
    calls = fake_torch(monkeypatch, check, device="cuda:0")
    assert check.main(["sdpa", "--device", "cuda:0", "--expect-device-name", "synthetic"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "device-sdpa"
    assert result["execution_status"] == "completed"
    assert result["executed_device"] == "cuda:0"
    assert result["environment"]["reported_device_name"] == "Synthetic device"
    assert [call[2:] for call in calls[:3]] == [("float16", "cuda:0")] * 3


def test_operator_error_keeps_execution_unclaimed(check, monkeypatch, capsys):
    fake_torch(monkeypatch, check)

    def unsupported(*_args, **_kwargs):
        raise NotImplementedError

    sys.modules["torch"].nn.functional.scaled_dot_product_attention = unsupported
    assert check.main(["sdpa", "--device", "cpu"]) == 3
    result = json.loads(capsys.readouterr().out)
    assert result["reason"] == "sdpa-error"
    assert result["error_type"] == "NotImplementedError"
    assert result["execution_status"] == "failed"
    assert result["executed_device"] is None
    assert result["comparison"]["status"] == "not-run"
