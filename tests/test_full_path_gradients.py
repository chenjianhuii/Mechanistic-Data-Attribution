"""Regression tests for the MDA full-path attention backward implementation.

The tests execute the *actual AST branch* extracted from the vendored
AbstractAttention source. No pretrained checkpoint, CUDA, or transformers
download is required; only torch, einops and pytest are needed.

A toy projection cannot replace a complete checkpoint-level reproduction,
but it detects the original selective-head backward regression.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import einops
import pytest
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]


def _actual_compact_attention(z, w_o, bias, head_index, hook):
    """Run the real source branch with a minimal attention object."""
    src = (ROOT / "libs/transformer_lens/components/abstract_attention.py").read_text(
        encoding="utf-8"
    )
    module_ast = ast.parse(src)
    candidates = [
        n
        for n in ast.walk(module_ast)
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.UnaryOp)
        and isinstance(n.test.op, ast.Not)
        and isinstance(n.test.operand, ast.Attribute)
        and n.test.operand.attr == "use_attn_result"
    ]
    assert len(candidates) == 1, "Expected exactly one attention projection dispatch"
    fragment = ast.fix_missing_locations(
        ast.Module(body=[candidates[0]], type_ignores=[])
    )
    self_obj = SimpleNamespace(
        cfg=SimpleNamespace(
            use_attn_result=False,
            load_in_4bit=False,
            track_head_grad_idx=head_index,
            n_heads=z.shape[2],
            d_head=z.shape[3],
        ),
        W_O=w_o,
        b_O=bias,
        hook_result=hook,
    )
    ns = {
        "self": self_obj,
        "z": z,
        "einops": einops,
        "F": F,
        "torch": torch,
    }
    exec(compile(fragment, filename=str(ROOT / "libs/transformer_lens/components/abstract_attention.py"),
                 mode="exec"), ns)
    return ns["out"]


@pytest.mark.parametrize("head", [0, 1, 2])
def test_forward_and_all_head_jacobians_match_full_reference(head):
    torch.manual_seed(101)
    z = torch.randn(2, 5, 3, 4, dtype=torch.float64, requires_grad=True)
    w = torch.randn(3, 4, 7, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(7, dtype=torch.float64, requires_grad=True)

    captured = []
    out = _actual_compact_attention(z, w, bias, head, lambda a: (captured.append(a), a)[1])
    ref = torch.einsum("bshd,hdm->bsm", z, w) + bias
    torch.testing.assert_close(out, ref, rtol=1e-12, atol=1e-12)

    output_loss = (out * out).sum()
    reference_loss = (ref * ref).sum()
    # The output-projection gradient back to EVERY head must be present.
    actual_grad = torch.autograd.grad(
        output_loss, (z, w, bias), retain_graph=True
    )
    expected_grad = torch.autograd.grad(reference_loss, (z, w, bias))
    for actual, expected in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)

    # EK-FAC needs d(loss)/d(cached target-head result) to be nonzero.
    assert len(captured) == 1
    result_grad, = torch.autograd.grad(output_loss, captured[0])
    assert result_grad.abs().sum() > 0
    for other in range(3):
        assert actual_grad[0][:, :, other, :].abs().sum() > 0


@pytest.mark.parametrize("target_head", [0, 1])
def test_qkvo_parameter_gradients_keep_non_target_heads(target_head):
    torch.manual_seed(102)
    x = torch.randn(1, 6, 9, dtype=torch.float64)
    w_q = torch.randn(9, 3, 4, dtype=torch.float64, requires_grad=True)
    w_k = torch.randn(9, 3, 4, dtype=torch.float64, requires_grad=True)
    w_v = torch.randn(9, 3, 4, dtype=torch.float64, requires_grad=True)
    w_o = torch.randn(3, 4, 9, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(9, dtype=torch.float64)

    q = torch.einsum("bsi,ihd->bshd", x, w_q)
    k = torch.einsum("bsi,ihd->bshd", x, w_k)
    v = torch.einsum("bsi,ihd->bshd", x, w_v)
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / 2
    mask = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask[None, None], -10000)
    attn = scores.softmax(-1)
    z = torch.einsum("bhqk,bkhd->bqhd", attn, v)

    got = _actual_compact_attention(z, w_o, bias, target_head, lambda a: a)
    reference = torch.einsum("bshd,hdm->bsm", z, w_o) + bias
    params = [w_q, w_k, w_v, w_o]
    grads_got = torch.autograd.grad(got.square().mean(), params, retain_graph=True)
    grads_ref = torch.autograd.grad(reference.square().mean(), params)
    for computed, expected in zip(grads_got, grads_ref):
        torch.testing.assert_close(computed, expected, rtol=1e-10, atol=1e-10)
        assert computed.isfinite().all()


def test_target_ablation_preserves_other_head_gradients():
    torch.manual_seed(103)
    z = torch.randn(1, 4, 3, 5, dtype=torch.float64, requires_grad=True)
    w = torch.randn(3, 5, 7, dtype=torch.float64)
    bias = torch.randn(7, dtype=torch.float64)
    selected = 1
    out = _actual_compact_attention(z, w, bias, selected, torch.zeros_like)
    expected = (torch.einsum("bshd,hdm->bsm", z, w) + bias
                - z[:, :, selected, :] @ w[selected])
    torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)
    g, = torch.autograd.grad(out.square().sum(), z)
    torch.testing.assert_close(g[:, :, selected, :], torch.zeros_like(g[:, :, selected, :]))
    assert g[:, :, 0, :].abs().sum() > 0
    assert g[:, :, 2, :].abs().sum() > 0


def test_ekfac_cache_version_and_model_identity():
    text = (ROOT / "scripts/run_influence.py").read_text(encoding="utf-8")
    t = ast.parse(text)
    fn = next(n for n in t.body if isinstance(n, ast.FunctionDef)
              and n.name == "_ekfac_cache_path")
    ns = {"os": os, "json": json, "hashlib": hashlib}
    exec(compile(ast.fix_missing_locations(
        ast.Module(body=[fn], type_ignores=[])), "<cache>", "exec"), ns)
    cfg = {
        "model": {"path": "model-A"},
        "data": {"npy_path": "data.npy", "seq_length": 64,
                 "num_train_samples": 80, "batch_size_ekfac": 4},
        "target": {"layer": 2, "head": 1, "mode": "qkvo"},
        "ekfac": {"damping": 1e-5},
        "dtype": "float32",
    }
    fn_cache = ns["_ekfac_cache_path"]
    a = fn_cache("results", cfg, world_size=1)
    assert "fullpath" in a
    assert fn_cache("results", cfg, world_size=2) != a
    cfg["model"]["path"] = "model-B"
    assert fn_cache("results", cfg, world_size=1) != a


def test_optional_previous_token_qkvo_accumulates_qk():
    text = (ROOT / "probes/prev_attn.py").read_text(encoding="utf-8")
    # Regression guard against the previous missing-accumulation bug.
    qkvo = text[text.index("        else:  # qkvo"):]
    assert "v_acc_qk.add_(torch.cat([gq, gk], dim=-1))" in qkvo
    assert "v_acc_v.add_(gv)" in qkvo
    assert "v_acc_o.add_(go)" in qkvo
