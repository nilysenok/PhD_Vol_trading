"""Р3-NN: таблицы отчёта на синтетике (знак «простой − основной», DM к FINAL, Холм по N), N по своим id, строка КЛ1. Тест в сеть не ходит."""
from __future__ import annotations

import models_v2.s14  # noqa: F401  № 152: torch на 1 поток до любых вычислений torch (lightgbm/xgboost в том же процессе)

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data as D
from models_v2.gl3v.common import reestr, stats
from models_v2.gl3v.m7z import nn3_report as RP
from models_v2.gl3v.m7z import nn3_tab as TB

TK = list(D.TICKERS)


def _frames(noise: dict, n=260, years=9):
    """noise: имя ряда -> СКО ln-шума прогноза; один rv у всех рядов (2017–2025)."""
    rng = np.random.default_rng(5)
    d = pd.bdate_range("2017-01-02", periods=n * years)
    rv = {t: np.exp(rng.normal(0, 0.5, len(d))) * 1e-4 for t in TK}
    out = {}
    for k, s in noise.items():
        out[k] = pd.concat([pd.DataFrame({"date": d, "ticker": t, "rv": rv[t],
                                          "f": rv[t] * np.exp(np.random.default_rng(TK.index(t) + 1000 * int(s * 1000)).normal(0, s, len(d)))}) for t in TK], ignore_index=True)
    return out


def _patch(monkeypatch, fr):
    monkeypatch.setattr(TB, "load", lambda name, scope, h: fr[name].copy())


NOISE = {"lstm": 0.40, "lstms": 0.30, "gru": 0.41, "grus": 0.31, "final": 0.50}


def test_pair_table_known_answer_and_sign_mutation(monkeypatch):
    _patch(monkeypatch, _frames(NOISE))
    P = TB.pair_table(TB.rows_table())
    assert (P["diff"] < 0).all() and (P["pct"] < 0).all()  # простой лучше основного → разность отрицательна
    assert np.allclose(P["pct"], 100 * (P["m17_simple"] / P["m17_main"] - 1))
    swapped = dict(NOISE, lstm=NOISE["lstms"], lstms=NOISE["lstm"], gru=NOISE["grus"], grus=NOISE["gru"])  # мутант: роли основного и простого перепутаны
    _patch(monkeypatch, _frames(swapped))
    assert (TB.pair_table(TB.rows_table())["diff"] > 0).all()


def test_stats_sign_holm_n_and_mutation(monkeypatch):
    _patch(monkeypatch, _frames(NOISE))
    S = TB.stats_table(37656)
    assert len(S) == 24 and (S["t_nw"] > 0).all() and (S["mean_diff"] > 0).all()  # все четыре строки лучше FINAL
    for w, g in S.groupby("window"):
        assert len(g) == 12
        p1 = g["p1"].to_numpy()
        assert np.allclose(g["p_holm_m12"], stats.holm(p1), rtol=1e-9, atol=0) and np.allclose(g["p_holm_N"], stats.holm(p1, 37656), rtol=1e-9, atol=0)
        assert (g["p_holm_N"] >= g["p_holm_m12"]).all() and (g["p_holm_N"] > g["p_holm_m12"]).any()  # N программы больше m = 12 — поправка сильнее (часть p = 0 по недотоку)
        assert (g["p_holm_N"] >= g["p_holm_m12"] - 1e-15).all()
    bad = dict(NOISE, final=0.20)  # мутант: FINAL точнее всех → знак перевёрнут
    _patch(monkeypatch, _frames(bad))
    assert (TB.stats_table(37656)["t_nw"] < 0).all()


def _rows(pairs):
    """(kind, id, h) -> строки реестра."""
    return [{"kind": k, "id": i, "scope": "dev", "h": str(h)} for k, i, h in pairs]


def test_n_own_counts_only_own_ids_not_later_m7r3(monkeypatch):
    mine = next(iter(RP.TR.IDS["lstm"].values()))
    rows = _rows([("reg", "A", 1), ("reg", mine, 1), ("reg", mine, 5), ("reg", "M7r3.GARCHS.dev", 1), ("reg", "M7r3.LATER", 1)])
    monkeypatch.setattr(reestr, "read", lambda *a, **k: rows)
    monkeypatch.setattr(reestr, "n_prior", lambda *a, **k: 100)
    assert RP.n_own() == 100 + 3  # A, mine@1, mine@5; регистрации чужих M7r3.* после своей не входят (мутант startswith дал бы 5)


def test_kal_row_known_and_six_rows():
    k = TB.kal_table()
    r = k[(k["model"] == "LSTM") & (k["h"] == 1)].iloc[0]
    assert len(k) == 6 and r["chosen"] == "КЛ1" and r["m17_full_kl0"] == "0.5000" and r["m17_full_chosen"] == "0.4375" and r["accepted"] == "да"


def test_kal_table_refuses_changed_layout(monkeypatch, tmp_path):
    p = tmp_path / "KAL.md"
    p.write_text("| LSTM | 1 | КЛ1 | 0.5 |\n", encoding="utf-8")
    monkeypatch.setattr(TB, "KAL", p)
    with pytest.raises(SystemExit):
        TB.kal_table()
