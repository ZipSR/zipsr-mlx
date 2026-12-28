# Copyright 2026 ZipSR-MLX Authors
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
"""Sparse-tile state helpers and Schema v1 state_dict serialization for ZipSRMuon."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from ..core.policy import is_no_decay_param
from ._muon_pe_ops import apply_normuon_post_ortho, polar_express_ortho
from ._muon_sparse_tile import (
    apply_sparse_normuon_post_ortho,
    gather_sparse_subtile,
    muon_param_seed,
    prevalidate_muon_ckpt,
    resolve_muon_eff_lr_and_decay,
    select_sparse_tile_indices,
    writeback_muon_sparse_tile,
)

_MUON_CKPT_FORMAT = "zipsr_mlx_muon_v1"
_MUON_SCHEMA_VERSION = 1


def get_sparse_ages(
    sparse_ages: dict[str, tuple[np.ndarray, np.ndarray]],
    sparse_steps: dict[str, int],
    name: str,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    if name not in sparse_ages:
        n_cb = (shape[1] + 127) // 128
        sparse_ages[name] = (
            np.zeros((shape[0],), dtype=np.uint32),
            np.zeros((n_cb,), dtype=np.uint32),
        )
        sparse_steps[name] = 0
    return sparse_ages[name]


def write_sparse_subtile(
    opt: Any,
    name: str,
    p: Any,
    o_sub: Any,
    luts: tuple[np.ndarray, np.ndarray],
    step_bc: int,
    lr_f: float,
    mx: Any,
) -> Any:
    cfg = opt.config
    eff_lr, decay = resolve_muon_eff_lr_and_decay(
        lr_f,
        (int(o_sub.shape[0]), int(o_sub.shape[1])),
        o_sub,
        cfg.adjust_lr_mode,
        cfg.weight_decay,
        mx,
    )
    use_cwd = bool(
        cfg.cwd_2d_only and not is_no_decay_param(name, (int(p.shape[0]), int(p.shape[1])))
    )
    return writeback_muon_sparse_tile(
        p,
        o_sub,
        luts[0],
        luts[1],
        decay=decay,
        eff_lr=eff_lr,
        seed=muon_param_seed(cfg.seed, name, cfg.seed_mode),
        step_bc=step_bc,
        n_rounds=cfg.n_rounds,
        use_cwd=use_cwd,
        mx=mx,
    )


def step_muon_sparse_tile(
    opt: Any, name: str, p: Any, upd_u16: Any, step_bc: int, lr_f: float, mx: Any
) -> Any:
    cfg, shape = opt.config, (int(p.shape[0]), int(p.shape[1]))
    r_age, c_age = get_sparse_ages(opt._sparse_ages, opt._sparse_steps, name, shape)
    r_idx, c_idx, r_lut, c_lut = select_sparse_tile_indices(
        r_age,
        c_age,
        shape,
        frac=cfg.sparse_tile_frac,
        mode=cfg.sparse_tile_mode,
        step_idx=opt._sparse_steps[name],
    )
    opt._sparse_steps[name] += 1
    o_sub = polar_express_ortho(
        gather_sparse_subtile(upd_u16.view(mx.bfloat16), r_idx, c_idx, mx),
        variant=cfg.polar_express_variant,
        steps=cfg.ortho_steps,
        work_dtype=cfg.work_dtype,
        ortho_method=cfg.ortho_method,
        ortho_precond=cfg.ortho_precond,
    )
    if cfg.use_normuon:
        o_sub, v_out = apply_sparse_normuon_post_ortho(
            o_sub,
            opt.normuon_v.pop(name, None),
            r_idx,
            r_lut,
            normuon_fn=apply_normuon_post_ortho,
            beta2=cfg.normuon_beta2,
            eps=cfg.normuon_eps,
            v_dtype=cfg.normuon_dtype,
            mx=mx,
        )
        mx.eval(o_sub, v_out)
        opt.normuon_v[name] = v_out
    return write_sparse_subtile(opt, name, p, o_sub, (r_lut, c_lut), step_bc, lr_f, mx)


def _flatten_muon_tensors(opt: Any, mx: Any) -> tuple[dict[str, Any], dict[str, list[int]]]:
    tensors: dict[str, Any] = {}
    moe3d_shapes: dict[str, list[int]] = {}
    for name in sorted(opt.muon_state):
        mq, ms = opt.muon_state[name]
        if len(mq.shape) == 3:
            sh = [int(mq.shape[0]), int(mq.shape[1]), int(mq.shape[2])]
            moe3d_shapes[name] = sh
            mq = mx.reshape(mq, (sh[0] * sh[1], sh[2]))
            ms = mx.reshape(ms, (sh[0] * sh[1], (sh[2] + 127) // 128))
        tensors[f"muon.{name}.mq"], tensors[f"muon.{name}.ms"] = mq, ms
    for name in sorted(opt.normuon_v):
        tensors[f"normuon.{name}.v"] = opt.normuon_v[name]
    return tensors, moe3d_shapes


def export_muon_state_dict(opt: Any, mx: Any) -> dict[str, Any]:
    """Export Schema v1 pure-JSON metadata + flat MLX tensor dict (zero pickle)."""
    tensors, moe3d_shapes = _flatten_muon_tensors(opt, mx)
    if tensors:
        mx.eval(*tensors.values())
    meta: dict[str, Any] = {
        "schema_version": _MUON_SCHEMA_VERSION,
        "format": _MUON_CKPT_FORMAT,
        "step_num": int(opt.step_num),
        "last_lr": float(opt._last_lr),
        "config": dataclasses.asdict(opt.config),
        "muon_keys": sorted(opt.muon_state),
        "normuon_keys": sorted(opt.normuon_v),
        "weight_bytes": dict(opt._muon_weight_bytes),
    }
    if moe3d_shapes:
        meta["moe3d_shapes"] = moe3d_shapes
    if opt._sparse_ages:
        meta["sparse_ages"] = {
            k: [r.tolist(), c.tolist()] for k, (r, c) in sorted(opt._sparse_ages.items())
        }
        meta["sparse_steps"] = {k: int(v) for k, v in sorted(opt._sparse_steps.items())}
    return {"meta": meta, "tensors": tensors, "aux": opt.aux_optimizer.state_dict()}


def _restore_moe3d_shapes(
    muon_state: dict[str, tuple[Any, Any]], moe3d_shapes: dict[str, Any]
) -> dict[str, tuple[Any, Any]]:
    if not moe3d_shapes:
        return muon_state
    from ._shared import import_mlx_utils as _import_mlx_utils

    mx = _import_mlx_utils()[0]
    restored = dict(muon_state)
    for name, raw_sh in moe3d_shapes.items():
        if name not in restored:
            raise ValueError(f"Missing MoE 3D state tensor for {name!r}")
        e_dim, d_out, d_in = int(raw_sh[0]), int(raw_sh[1]), int(raw_sh[2])
        mq, ms = restored[name]
        if int(mq.shape[0]) != e_dim * d_out or int(mq.shape[1]) != d_in:
            raise ValueError(f"MoE 3D shape mismatch for {name!r}: {mq.shape} vs {raw_sh}")
        n_blk = (d_in + 127) // 128
        restored[name] = (
            mx.reshape(mq, (e_dim, d_out, d_in)),
            mx.reshape(ms, (e_dim, d_out, n_blk)),
        )
    return restored


def import_muon_state_dict(opt: Any, state: dict[str, Any], *, strict_config: bool = True) -> None:
    """Fail-closed atomic restore of Muon, NorMuon, sparse ages, and aux AdamW."""
    meta, parsed = prevalidate_muon_ckpt(state, _MUON_SCHEMA_VERSION, _MUON_CKPT_FORMAT)
    if strict_config and meta.get("config") != dataclasses.asdict(opt.config):
        raise ValueError("ZipSRMuon checkpoint config mismatch")
    restored_muon = _restore_moe3d_shapes(parsed["muon_state"], meta.get("moe3d_shapes") or {})
    opt.aux_optimizer.load_state_dict(state["aux"], strict_config=strict_config)
    opt.muon_state = restored_muon
    opt.normuon_v = parsed["normuon_v"]
    opt._muon_weight_bytes = parsed["weight_bytes"]
    opt._sparse_ages = parsed["sparse_ages"]
    opt._sparse_steps = parsed["sparse_steps"]
    opt.step_num, opt._last_lr = parsed["step_num"], parsed["last_lr"]
    opt._moe_last_step = {}
    opt._moe_lazy_dirty = {}
    opt._moe_lazy_sched = None
    opt._moe_lazy_sched_nd = None
