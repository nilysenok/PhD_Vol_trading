"""Ц17в: отбор бумаг `c_otbor_bumag` (C_KONTRAKT_DOP5.md, раздел 2). Синтетика с известным ответом, чистые функции.

Мутации — подложенные подменой текста модуля в памяти (каждая обязана ронять `proverki`; список — в GATES_C17v.md):
окно включает первый день периода; окно по концу периода; равенство — обратный алфавит; `>=` вместо `>`; `top_n` остаётся в бумажном описании.
"""
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SK = os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap")
sys.path.insert(0, SK)
import c_otbor_bumag as OB  # noqa: E402

K = pd.date_range("2020-01-01", "2021-12-31", freq="D")


def _net(**dni):
    """net: {'A': {'2020-02-10': 5.0, ...}, ...} — остальное 0."""
    t = pd.DataFrame(0.0, index=K, columns=["A", "B", "C"])
    for tk, d in dni.items():
        for den, x in d.items():
            t.loc[den, tk] = x
    return t


def _ob(shag="kvartal", okno=None, min_mes=6, **kw):
    ob = {"shag": shag, "okno_mes": okno, "min_mes": min_mes}
    ob.update(kw if kw else {"porog": 0.0})
    return ob


def _dop(M, net, ob, den):
    m, _ = M.dopusk(net, K, ob)
    return list(m.loc[den])


def mod_s_zamenoj(staroe, novoe):
    src = (Path(SK) / "c_otbor_bumag.py").read_text(encoding="utf-8")
    assert staroe in src, staroe
    m = types.ModuleType("c_otbor_bumag_mut")
    exec(compile(src.replace(staroe, novoe), "c_otbor_bumag_mut", "exec"), m.__dict__)
    return m


def proverki(M):
    # порог: строго больше; 0 не проходит; I кв. 2021: A +1, B -1, C 0
    net = _net(A={"2020-03-05": 1.0}, B={"2020-05-05": -1.0})
    assert _dop(M, net, _ob(), "2021-01-15") == [True, False, False]
    # окно: вся история против 12 мес. (P0 = 01.04.2021, окно [01.04.2020, 01.04.2021)); B +1 внутри окна, A +5 до него
    net = _net(A={"2020-02-10": 5.0, "2020-11-10": -1.0}, B={"2020-05-01": 1.0})
    assert _dop(M, net, _ob(), "2021-04-20") == [True, True, False]
    assert _dop(M, net, _ob(okno=12), "2021-04-20") == [False, True, False]
    # день P0 в сумму не входит
    net2 = net.copy()
    net2.loc["2021-04-01", "C"] = 100.0
    assert _dop(M, net2, _ob(okno=12), "2021-04-20") == [False, True, False]
    # top_k: равенство сумм — по алфавиту (A и B по 1, C -1; допущена A), знак не проверяется
    net = _net(A={"2020-03-05": 1.0}, B={"2020-03-06": 1.0}, C={"2020-03-07": -1.0})
    assert _dop(M, net, _ob(top_k=1), "2021-01-15") == [True, False, False]
    assert _dop(M, net, _ob(top_k=3), "2021-01-15") == [True, True, True]
    neg = _net(A={"2020-03-05": -2.0}, B={"2020-03-06": -1.0}, C={"2020-03-07": -3.0})
    assert _dop(M, neg, _ob(top_k=1), "2021-01-15") == [False, True, False]


def test_proverki_na_nastoyashchem_kode():
    proverki(OB)


@pytest.mark.parametrize("staroe,novoe", [
    ("cs[K.searchsorted(p0, side=\"left\")] - cs[", "cs[K.searchsorted(p0, side=\"right\")] - cs["),
    ("else p0 - pd.DateOffset(months=int(okno))", "else p0 + pd.DateOffset(months=_SHAG[ob[\"shag\"]]) - pd.DateOffset(months=int(okno))"),
    ("key=lambda i: (-S[i], imena[i])", "key=lambda i: (-S[i], [-ord(ch) for ch in imena[i]])"),
    ("return S > float(", "return S >= float("),
])
def test_mutaciya_otbora_lovitsya(staroe, novoe):
    with pytest.raises(AssertionError):
        proverki(mod_s_zamenoj(staroe, novoe))


def test_min_mes_granica_i_tri_shaga():
    net = _net(A={"2020-01-10": 1.0}, B={"2020-01-10": -1.0})
    # месяц: P0 = 01.06.2020, K[0] = 01.01.2020 > 01.12.2019 — истории мало, допущены все
    assert _dop(OB, net, _ob("mesyac"), "2020-06-15") == [True, True, True]
    # P0 = 01.07.2020: K[0] > 01.01.2020 ложно — отбор уже действует (граница включительно)
    assert _dop(OB, net, _ob("mesyac"), "2020-07-15") == [True, False, False]
    assert _dop(OB, net, _ob("mesyac", min_mes=7), "2020-07-15") == [True, True, True]
    # полугодие: 30.06 — ещё I полугодие 2021 не наступило, 01.07.2021 — новый период, сумма до 01.07
    net = _net(A={"2020-09-01": 1.0, "2021-07-01": -9.0}, B={"2020-09-01": -1.0, "2021-07-01": 9.0})
    assert _dop(OB, net, _ob("polgoda"), "2021-06-30") == [True, False, False]
    m, tab = OB.dopusk(net, K, _ob("polgoda"))
    assert _dop(OB, net, _ob("polgoda"), "2021-07-01") == [True, False, False]
    assert _dop(OB, net, _ob("polgoda"), "2021-12-31") == [True, False, False]
    assert sorted(tab["period_s"].unique()) == [pd.Timestamp(x) for x in ("2020-01-01", "2020-07-01", "2021-01-01", "2021-07-01")]
    assert list(tab.columns) == ["period_s", "ticker", "summa", "dopushchena"] and len(tab) == 12


def test_porcha_net_ot_P0_ne_menyaet_dopusk():
    rng = np.random.default_rng(7)
    net = pd.DataFrame(rng.normal(size=(len(K), 3)), index=K, columns=["A", "B", "C"])
    for ob in (_ob(), _ob(okno=6), _ob("mesyac", okno=3, porog=0.1), _ob(top_k=2), _ob("polgoda", okno=12, top_k=1)):
        m1, t1 = OB.dopusk(net, K, ob)
        isporch = net.copy()
        isporch.loc["2021-04-01":] = rng.normal(size=(len(isporch.loc["2021-04-01":]), 3)) * 100
        m2, t2 = OB.dopusk(isporch, K, ob)
        # дни периода, начавшегося не позже 01.04.2021: до конца периода-квартала/месяца/полугодия, содержащего P0 <= 01.04.2021
        pd.testing.assert_frame_equal(m1.loc[:"2021-04-01"], m2.loc[:"2021-04-01"])
        assert t1[t1["period_s"] <= "2021-04-01"].reset_index(drop=True).equals(t2[t2["period_s"] <= "2021-04-01"].reset_index(drop=True))


def test_bumazhnoe_snimaet_rovno_polya_razdela_2():
    op = {"strategiya": "S5", "tf": "M10", "top_n": 5, "ves": "1/N", "razmer": 0.5, "predel_nochi": 3, "predel_ubytka_dnya_pct": 2.0,
          "ves_atr": {"dnej": 20, "predel": None}, "otbor_bumag": _ob(), "stop_pct": 1.0, "vhod_s": "x", "tf_sobytij": "M30",
          "chast_vyhod": {"cel_atr": 0.3, "dolya": 0.5},
          "vtoroe": {"opisanie": {"top_n": 2, "cel_atr": 0.5, "propusk_indeks": {"porog_pct": -1.0}}, "ves_pervogo": 0.5}}
    kopiya = repr(op)
    b = OB.bumazhnoe(op)
    assert repr(op) == kopiya  # вход не меняется
    ozhid = {"strategiya": "S5", "tf": "M10", "top_n": None, "ves": "1/17", "razmer": 1.0, "stop_pct": 1.0, "vhod_s": "x",
             "tf_sobytij": "M30", "chast_vyhod": {"cel_atr": 0.3, "dolya": 0.5},
             "vtoroe": {"opisanie": {"cel_atr": 0.5, "propusk_indeks": {"porog_pct": -1.0}}, "ves_pervogo": 0.5}}
    assert b == ozhid


@pytest.mark.parametrize("staroe,novoe", [
    ('b["top_n"] = None', 'b["top_n"] = op.get("top_n")'),
    ('vt["opisanie"].pop("top_n", None)', "pass"),
])
def test_mutaciya_top_n_ostayotsya_lovitsya(staroe, novoe):
    M = mod_s_zamenoj(staroe, novoe)
    op = {"top_n": 5, "vtoroe": {"opisanie": {"top_n": 2}, "ves_pervogo": 1.0}}
    with pytest.raises(AssertionError):
        b = M.bumazhnoe(op)
        assert b["top_n"] is None and "top_n" not in b["vtoroe"]["opisanie"]
