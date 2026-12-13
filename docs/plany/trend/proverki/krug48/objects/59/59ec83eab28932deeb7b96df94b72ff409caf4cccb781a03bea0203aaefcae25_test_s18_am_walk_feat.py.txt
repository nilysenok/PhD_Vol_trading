"""AM-SYN, тестировщик (находка 1 проверки): матрица признаков ctx каждого ряда = колонки своего `AM/feat_<kind>.parquet` (AMX — календарные `CM/feat.parquet`).
Известный ответ — своя выборка колонок по датам окна M; мутация «S-AM получает признаки AMT» ловится."""
import numpy as np
import pandas as pd
import pytest

import test_s18_am_walk_h as H
from models_v2.s18 import am_data as AD
from models_v2.s18 import am_walk as AW
from models_v2.s18 import cm_feat as CF

Y = H.y_null(0)
_feat0 = AW.feat


def file_of(kind) -> pd.DataFrame:
    return CF.load_feat() if kind == "AMX" else pd.read_parquet(AD.AM_DIR / ("feat_%s.parquet" % kind.lower()))


def expected(kind) -> dict:
    f, x = file_of(kind), H.stub().x
    i = f.index.get_indexer(pd.DatetimeIndex(x["d"]))
    g = lambda k: f[k].to_numpy(float)[i]
    return dict(Hc=g("Hc"), Hp=g("Hp"), sc=g("sc"), sp=g("sp"), su=g("su"), zc=np.log(g("c") / g("c_m")), zp=np.log(g("p") / g("p_m")))


def matches(kind) -> bool:
    D, e = AW.ctx(kind, Y).D, expected(kind)
    return all(np.array_equal(getattr(D, k), v) for k, v in e.items())


@pytest.mark.parametrize("kind", AW.KINDS)
def test_ctx_features_equal_own_file_columns_bitwise(kind):
    assert matches(kind)


def test_kinds_really_differ_in_features():
    """Контроль силы: признаки AM, AMT, AMP попарно различны (иначе проверка пустая)."""
    e = {k: expected(k) for k in ("AM", "AMT", "AMP")}
    for a, b in (("AM", "AMT"), ("AM", "AMP"), ("AMT", "AMP")):
        assert not all(np.array_equal(e[a][k], e[b][k]) for k in e[a])


@pytest.mark.parametrize("wrong", ["AMT", "AMP"])
def test_mutation_am_gets_other_kind_features_is_caught(monkeypatch, wrong):
    monkeypatch.setattr(AW, "feat", lambda k: _feat0(wrong if k == "AM" else k))
    assert not matches("AM") and matches("AMT" if wrong != "AMT" else "AMP")
