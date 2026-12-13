"""S-B10-IMPL-3 (Ж-260), тестировщик: мутации нулевой синтетики (spec разд. 10.4 / 6.5): синтетика на реальной RV; ноль со старым состоянием (π, β над реальной RV); F⁰ синтетики = S-RCK вместо W5-G;
D_M сокращён; плюс формулы мер (R_c по модулям, ρ_PK только на активных датах, |Δ| в границах, ddof). Честный детектор чист (`test_s18_b10_null`), мутант — непуст. Всё в памяти, ничего не пишется."""
import torch  # noqa: F401  (первым, класс № 152)

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd

from models_v2.s18 import b10_layers as BL
from models_v2.s18 import b10_null as N
from models_v2.s18 import r_walk as W
from models_v2.s18 import z_walk_syn as SYN
from models_v2.s18.r_walk_ctx import Ctx
import test_s18_b10_null as T


def mk_synth(f0, noise=SYN.noise, cut=None):
    def synth(cx, seed):
        rv = f0(cx) * noise(len(cx.x), seed)
        x2, D2 = cx.x.copy(), copy.copy(cx.D)
        x2["rv"], D2.rv = rv, rv
        if cut:     # мутант: окно D_M усечено (простой объект — Ctx короткого окна не строится)
            return SimpleNamespace(x=x2.iloc[:-cut].reset_index(drop=True), D=SimpleNamespace(rv=rv[:-cut]), gap=cx.gap[:-cut])
        return Ctx("CK", D2, cx.lv, x2, cx.gap, cx.dp)
    return synth


def test_mut_synthetic_on_real_rv_is_caught():
    cx = T.BW.ctx()
    assert T.world_problems(cx, synth=lambda c, s: c) != []
    assert T.world_problems(cx, synth=mk_synth(N.f0_of, noise=lambda n, s: np.ones(n))) != []     # шум выключен ⇒ RV_syn = W5-G ≠ реальной, но Z ≡ 1 — мир не тот же: см. следующую проверку
    cs = N.synth_ctx(cx, 3)
    assert np.var(np.log(cs.x["rv"].to_numpy(float) / T.W5G_F())) > 0.1      # шум действительно есть (σ 0,5)


def test_mut_zero_with_old_state_over_real_rv_is_caught():
    cx = T.BW.ctx()
    zero = lambda cs: BL.layers(cx.x, cx.x["C"].to_numpy(float), cx.gap, np.zeros(2))     # слои над реальной RV: π, β — прежние
    assert T.world_problems(cx, zero=zero) != []


def test_mut_zero_state_frozen_from_archive_is_caught():
    cx = T.BW.ctx()

    def zero(cs):
        z = N.zero_series(cs)
        return z.assign(pi_base=cx.x["pi"].to_numpy(float), pi=cx.x["pi"].to_numpy(float))     # архивное доверие вместо пересчитанного
    assert any("не пересчитано" in b for b in T.world_problems(cx, zero=zero))


def test_mut_real_code_f0_rck_and_state_over_real_rv_via_monkeypatch(monkeypatch):     # подмена в самом b10_null (не копия логики)
    cx = T.BW.ctx()
    rck = pd.read_parquet(W.R_DIR / "rck.parquet", columns=["F"])["F"].to_numpy(float)
    monkeypatch.setattr(N, "f0_of", lambda c: rck)
    assert any("F⁰" in b for b in T.world_problems(cx, synth=lambda c, s: N.synth_ctx(c, s)))
    monkeypatch.undo()
    real_layers = BL.layers
    monkeypatch.setattr(N.BL, "layers", lambda x, c, gap, b: real_layers(cx.x, c, gap, b))     # состояние нуля — над реальной RV
    assert T.world_problems(cx, zero=lambda cs: N.zero_series(cs)) != []


def test_mut_f0_is_rck_instead_of_w5g_is_caught():
    cx = T.BW.ctx()
    rck = pd.read_parquet(W.R_DIR / "rck.parquet", columns=["F"])["F"].to_numpy(float)
    bad = T.world_problems(cx, synth=mk_synth(lambda c: rck))
    assert any("F⁰" in b for b in bad)


def test_mut_dm_shortened_is_caught():
    cx = T.BW.ctx()
    bad = T.world_problems(cx, synth=mk_synth(N.f0_of, cut=100))
    assert any("D_M сокращён" in b for b in bad)


def test_mut_real_dm_sha_check_catches_shortened_window():
    cx = T.BW.ctx()
    cs = mk_synth(N.f0_of, cut=1)(cx, 0)
    assert T.sha16(cs.x["d"]) != T.SHA["d"] and T.sha16(N.synth_ctx(cx, 0).x["d"]) == T.SHA["d"]


def test_mut_r_c_by_signed_sums_is_caught():
    P, K = np.array([1.0, -1.0, 0.3]), np.array([1.0, -1.0, 0.2])
    cs, df, z = T.frames(P, K)
    honest = N.parts_stats(cs, df, z, [(0, 3, dict(active=True, lam=0.1))])["r_c"]
    signed = 1.0 - abs(np.sum(P + K)) / np.sum(np.abs(P) + np.abs(K))     # мутант: суммы со знаком
    assert abs(honest - signed) > 0.3 and honest < 0.1


def test_mut_rho_pk_over_all_dates_including_inactive_is_caught():
    P, K = np.array([1.0, -1.0, 0.3, 5.0]), np.array([1.0, -1.0, 0.2, -7.0])
    cs, df, z = T.frames(P, K)
    df["active"] = [True, True, True, False]
    honest = N.parts_stats(cs, df, z, [(0, 4, dict(active=True, lam=0.0))])["rho_pk"]
    assert abs(honest - np.corrcoef(P, K)[0, 1]) > 0.3 and abs(honest - np.corrcoef(P[:3], K[:3])[0, 1]) < 1e-12


def test_mut_abs_bounds_signed_and_rule_abs_signed_are_caught():
    rows = T.rows_of([-3.0, 1.0, -2.0, 0.5, 4.0])
    signed = (float(np.percentile(rows["qlike_rel_pct"], 5)), float(np.percentile(rows["qlike_rel_pct"], 95)))
    assert N.abs_bounds(rows) != signed
    lo, hi = N.abs_bounds(rows)
    mut = lambda d, l, h: "не отличим от шума процедуры" if l <= d <= h else "вне 5–95 % распределения модуля Δ_null"     # мутант: Δ со знаком
    assert mut(-1.0, lo, hi) != N.rule_abs(-1.0, lo, hi)


def test_mut_summary_ddof0_is_caught():
    s = N.summary(T.rows_of([1.0, 2.0, 3.0, 4.0, 5.0]))
    std = float(s[(s["var"] == "b10") & (s["item"] == "qlike_rel_pct") & (s["stat"] == "std")]["value"].iloc[0])
    assert std != np.std([1, 2, 3, 4, 5], ddof=0) and std == np.std([1, 2, 3, 4, 5], ddof=1)


def test_mut_check_that_writes_is_caught(tmp_path, monkeypatch):     # № 123: детектор на подложенном OUT
    out = tmp_path / "S_B10_NULL.csv"
    out.write_text("a\n", encoding="utf-8")
    monkeypatch.setattr(N, "OUT", out)
    monkeypatch.setattr(N, "read", lambda p=out: (_ for _ in ()).throw(RuntimeError("стоп до счёта")))
    h = out.read_bytes()
    try:
        N.check()
    except RuntimeError:
        pass
    assert out.read_bytes() == h     # честный check до счёта файл не трогает
    out.write_bytes(h + b"x")
    assert out.read_bytes() != h     # детектор «до/после» способен увидеть запись
