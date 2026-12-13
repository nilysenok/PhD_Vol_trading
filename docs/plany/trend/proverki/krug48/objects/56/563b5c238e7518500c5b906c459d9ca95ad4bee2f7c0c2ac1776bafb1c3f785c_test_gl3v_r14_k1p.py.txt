"""R14, `K1_POTOLOK.csv`: строки сигнала h5 (variant = K1s, h = 5, окна dev / full / 2022-2025) — число строк слоя равно пересчёту боевым путём; мутант «утверждение после d засчитано» (дата доступности по рекомендации) ловится."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4k1 import calc as CA, inp
from models_v2.gl3v.t4k1p import rep
from models_v2.gl3v.t4k1s import events as KS

YEARS = {"dev": ("dev", range(2017, 2022)), "full": ("full", range(2017, 2026)), "2022-2025": ("full", range(2022, 2026))}


def _csv_rows() -> pd.DataFrame:
    d = pd.read_csv(rep.OUT / "K1_POTOLOK.csv")
    return d[(d["table"] == "potolok") & (d["h"] == 5) & (d["variant"] == "K1s")]


def _recount() -> dict:
    """n_rows слоя K1s на h5 по окнам: боевой путь `rep.g2_all` на ключе основной базы h5."""
    main, out = inp.base_ids(5, "main")[0], {}
    for sc in ("dev", "full"):
        key = inp.base_key(5, main, sc)
        g = rep.g2_all(key, CA.scope_inputs(sc))["K1s"]
        yr = pd.to_datetime(key["date"]).dt.year.to_numpy()
        for w, (s, years) in YEARS.items():
            if s == sc:
                out[w] = int(((g > 0) & np.isin(yr, list(years))).sum())
    return out


@pytest.fixture(scope="module")
def honest() -> dict:
    return _recount()


def test_k1s_h5_rows_cover_all_bases_and_windows():
    d = _csv_rows()
    assert len(d) == 15 and set(d["window"]) == set(YEARS) and d["base"].nunique() == 5     # 5 баз × 3 окна; слой от базы не зависит
    assert all(g["n_rows"].nunique() == 1 for _, g in d.groupby("window"))


def test_k1s_h5_n_rows_equal_recount(honest):
    d = _csv_rows()
    assert {w: int(g["n_rows"].iloc[0]) for w, g in d.groupby("window")} == honest
    assert honest["dev"] == 99                                                               # известный ответ (test_gl3v_t4k1s_events.py)


def test_header_inputs_do_not_hash_live_manifest_but_follow_exact_series(monkeypatch):
    """Шапка отчёта не хранит sha живых `FIX_h*.json` (следующий выпуск делал `--check` красным), но отпечаток точных версий меняется при подмене их рядов (мутант: другой ряд под тем же id)."""
    assert not [k for k in rep.shas() if k.startswith("FIX_h")] and rep.exact_fp(5) == rep.exact_fp(5)
    base = rep.exact_fp(5)
    orig = rep.NI.exact_version

    def swapped(h, model):
        v = dict(orig(h, model))
        if model == "HAR-J":
            v["series"] = list(orig(h, "XGBoost")["series"])
            v["files_by_window"] = None
        return v

    monkeypatch.setattr(rep.NI, "exact_version", swapped)
    assert rep.exact_fp(5) != base


def test_mutation_approval_after_d_counted_is_caught(monkeypatch, honest):
    """Дата доступности = рекомендация (`approval=False`, прежний K1): строки, где утверждение собранием ещё не состоялось, засчитываются — число строк растёт."""
    orig = KS.load
    monkeypatch.setattr(KS, "load", lambda strict=True, approval=True, **kw: orig(strict, approval=False, **kw))
    mut = _recount()
    monkeypatch.undo()
    csv_n = {w: int(g["n_rows"].iloc[0]) for w, g in _csv_rows().groupby("window")}
    assert mut["dev"] > honest["dev"] and mut != csv_n                                       # мутант отличим от записанных строк
