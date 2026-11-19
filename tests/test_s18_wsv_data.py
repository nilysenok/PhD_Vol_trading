"""W15-SV, склад полудисперсий (`wsv_data`): известный ответ на синтетических барах, тождества, перестановка знаков, PIT, запись. Мутанты D1…D9 — копии в tmp.
Идентификаторы SV-D*. Контроль стенда: неизменённая копия проходит все проверки. Реальные данные не читаются (синтетические бары, index_days=None)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import s18_wsv_helpers as H

BARS = H.synth_bars()


def a_known(W):
    got = W.from_bars(BARS, None).set_index("date")
    ref = H.oracle_days(BARS)
    assert list(got.index) == list(ref.index)
    for c in ("rv", "yp", "ym", "rho"):
        assert np.allclose(got[c].to_numpy(), ref[c].to_numpy(), rtol=1e-12, atol=0), c
    for c in ("n_pos", "n_neg", "n_zero"):
        assert (got[c].to_numpy() == ref[c].to_numpy()).all(), c
    assert (got["n_zero"] > 0).any()                         # проверка не слепа к барам r = 0
    assert np.allclose(got["a"], (ref["yp"] - ref["ym"]) / ref["rv"], rtol=1e-12, atol=0)


def a_identity(W):
    df = W.from_bars(BARS, None)
    assert not W.identity_bad(df)
    rv = df["rv"].to_numpy()
    assert (np.abs(df["yp"] + df["ym"] - rv) <= 1e-12 * rv).all()          # Y⁺ + Y⁻ = Y
    assert (np.abs(df["ypp"] + df["ymp"] - rv) <= 1e-12 * rv).all()        # перестановка сохраняет RV


def a_identity_detector(W):
    """Детектор тождеств не слеп: подпорченный склад отказан."""
    df = W.from_bars(BARS, None)
    for col, k in (("yp", 1.001), ("ym", 0.99), ("ypp", 1.01)):
        d2 = df.copy()
        d2[col] = d2[col] * k
        assert W.identity_bad(d2), col


def a_perm(W):
    """Перестановка знаков: Σ q сохраняется, числа знаков сохраняются (q ≡ 1), перестановка действует (не тождественна)."""
    rng = np.random.default_rng(H.SEEDS["bars"])
    x = rng.normal(size=53)
    x[::7] = 0.0
    q = x * x
    for day in ("2019-03-04", "2019-03-05", "2019-03-06"):
        p, m = W._perm(x, q, day)
        assert abs(p + m - q.sum()) <= 1e-12 * q.sum()
        n1, n2 = W._perm(x, np.ones(53), day)
        assert (n1, n2) == (float((x > 0).sum()), float((x < 0).sum()))
    ch = [W._perm(x, q, d)[0] != float(np.sum(np.where(x > 0, q, 0.0))) for d in ("2019-03-04", "2019-03-05", "2019-03-06")]
    assert any(ch)                                             # перестановка меняет Y⁺ (иначе контроль = основной ряд)
    a1, b1 = W._perm(x, q, "2019-03-04")
    a2, b2 = W._perm(x, q, "2019-03-04")
    assert (a1, b1) == (a2, b2)                                # ключ [PERM_SEED, дата] — одна фиксированная перестановка


def a_pit(W):
    """Порча баров сессий > s* не меняет строк ≤ s* ни в одной колонке; строку s* + 1 меняет."""
    base = W.from_bars(BARS, None).set_index("date")
    s = base.index[6]
    b = BARS.copy()
    late = (b["begin"].dt.normalize() > s).to_numpy()
    for c in ("open", "high", "low", "close"):
        b.loc[late, c] = b.loc[late, c].to_numpy() * np.linspace(0.9, 1.3, int(late.sum()))
    c2 = W.from_bars(b, None).set_index("date")
    up = base.index <= s
    for col in W.COLS[1:]:
        assert np.array_equal(base[col][up].to_numpy(), c2[col].reindex(base.index[up]).to_numpy()), col
    nxt = base.index[~up][0]
    assert not np.array_equal(base.loc[nxt, ["a", "rho", "rv"]].to_numpy(float), c2.loc[nxt, ["a", "rho", "rv"]].to_numpy(float))


def a_write(W, tmp):
    days = W.from_bars(BARS, None)
    p = tmp / "s" / "wsv_days.parquet"
    assert W.write(p, (days, "sha1")) is True
    assert W.write(p, (days, "sha1")) is False                 # то же содержимое — файл не тронут
    d2 = days.copy()
    d2.loc[0, "yp"] = d2.loc[0, "yp"] * 0.5
    d2.loc[0, "ym"] = d2.loc[0, "rv"] - d2.loc[0, "yp"]        # тождества целы, содержимое иное
    d2["ypp"], d2["ymp"] = days["ypp"], days["ymp"]
    assert H.caught(W.write, p, (d2, "sha1")), "перезапись иного содержимого не отказана (№ 174)"
    bad = days.copy()
    bad["yp"] = bad["yp"] * 1.5
    q = tmp / "b" / "wsv_days.parquet"
    assert H.caught(W.write, q, (bad, "sha1")), "тождества нарушены, запись не отказана"
    assert not q.exists()


CHECKS = (a_known, a_identity, a_identity_detector, a_perm, a_pit)
SIGN = "    g[[\"yp\", \"ym\"]] *= DY.SCALE"
MUTS = {
    "SV-D1_ym_po_znaku_plyus": ([('"ym": np.where(x < 0, q, 0.0)', '"ym": np.where(x > 0, q, 0.0)')], (a_known, a_identity)),
    "SV-D2_perm_vklyuchaet_nulevye_bary": ([("nz = np.flatnonzero(x != 0)", "nz = np.arange(len(x))")], (a_identity, a_perm)),
    "SV-D3_perm_sluchajnye_znaki": ([("    sg[nz] = sg[nz][np.random.default_rng([PERM_SEED, int(pd.Timestamp(day).strftime(\"%Y%m%d\"))]).permutation(len(nz))]",
                                      "    sg[nz] = np.random.default_rng([PERM_SEED, int(pd.Timestamp(day).strftime(\"%Y%m%d\"))]).choice([-1.0, 1.0], len(nz))")], (a_perm,)),
    "SV-D4_perm_tozhdestvennaya": ([("    sg[nz] = sg[nz][np.random.default_rng([PERM_SEED, int(pd.Timestamp(day).strftime(\"%Y%m%d\"))]).permutation(len(nz))]", "    sg[nz] = sg[nz]")], (a_perm,)),
    "SV-D5_a_so_sdvigom_vpered": ([('out["a"] = (out["yp"] - out["ym"]) / out["rv"]', 'out["a"] = ((out["yp"] - out["ym"]) / out["rv"]).shift(-1).fillna(0.0)')], (a_known, a_pit)),
    "SV-D6_rho_bez_kornya": ([('out["rho"] = g["rs"].to_numpy(float) / np.sqrt(g["qs"].to_numpy(float))', 'out["rho"] = g["rs"].to_numpy(float) / g["qs"].to_numpy(float)')], (a_known,)),
    "SV-D7_bez_masshtaba": ([(SIGN, "    pass")], (a_known, a_identity)),
    "SV-D8_vybroshen_bar_v_yp": ([('"yp": np.where(x > 0, q, 0.0)', '"yp": np.where((x > 0) & (np.arange(len(x)) % 53 != 5), q, 0.0)')], (a_known, a_identity)),
}


def test_control_copy_is_clean(tmp_path):
    W = H.load_copy(tmp_path, "wsv_data", [(SIGN, SIGN)], "ctl")
    for c in CHECKS:
        c(W)
    a_write(W, tmp_path)


def test_real_module_passes(tmp_path):
    for c in CHECKS:
        c(H.WD)
    a_write(H.WD, tmp_path)


@pytest.mark.parametrize("mid", sorted(MUTS))
def test_mutant_is_caught(mid, tmp_path):
    pairs, checks = MUTS[mid]
    W = H.load_copy(tmp_path, "wsv_data", pairs, "m")
    assert any(H.caught(c, W) for c in checks), mid


def test_mutant_write_overwrite_allowed_is_caught(tmp_path):
    W = H.load_copy(tmp_path, "wsv_data", [("        if not same:\n            raise SystemExit(\"склад SV существует с иным содержимым — перезапись запрещена\")", "        same = True")], "w")
    assert H.caught(a_write, W, tmp_path / "m1")


def test_mutant_write_without_identity_guard_is_caught(tmp_path):
    W = H.load_copy(tmp_path, "wsv_data", [("    if bad:\n        raise SystemExit(\"склад SV: %s — запись отказана\" % \"; \".join(bad))", "    pass")], "w2")
    assert H.caught(a_write, W, tmp_path / "m2")


def test_write_is_atomic_no_tmp_left(tmp_path):
    days = H.WD.from_bars(BARS, None)
    p = tmp_path / "x" / "wsv_days.parquet"
    H.WD.write(p, (days, "s"))
    assert [f.name for f in p.parent.iterdir()] == ["wsv_days.parquet"]
    assert H.WD.read_meta(p)["v"] == H.WD.VERSION
    assert H.WD.load(p).equals(days)


def test_load_refuses_wrong_version(tmp_path):
    days = H.WD.from_bars(BARS, None)
    p = tmp_path / "v" / "wsv_days.parquet"
    H.WD.write(p, (days, "s"))
    import pyarrow.parquet as pq
    t = pq.read_table(p)
    pq.write_table(t.replace_schema_metadata({b"v": b"wsv-days-0"}), p)
    with pytest.raises(SystemExit):
        H.WD.load(p)


@pytest.mark.skipif(not H.HAS_STORE, reason="нет склада scratchpad автора")
def test_scratch_store_identities_and_v2_columns():
    st = H.WD.load(H.WD.SCR_STORE)
    assert not H.WD.identity_bad(st)
    assert len(st) == 3124 and st["date"].is_monotonic_increasing and st["date"].is_unique
