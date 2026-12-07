"""Формы T2a и T2v на ступенях круга 11 (лист ИТ-Л5; замечание проверяющего К11, п. 6: три подложенные ошибки ловили только тесты прежних кругов). Синтетика с известным ответом, ступень — из круга 11
(`T28lxc62gv100`, реестр `st35_stages.register`), строки — читателями круга 11 (`ocenka.read_stage` + `st35_forms.form_frames`). Каждая подложенная ошибка — копия пакета с одной правкой:
(1) T2a без дисперсии (`ocenka.form_frames`), (2) T2v без дисперсии (`st6_forms`), (3) окно остатков T2v захватывает будущие якоря (`st6_pick.s2_pooled`, `st6_ostatki.s2v_map`).
Живой код проходит проверку, мутант — нет (проверка — одна функция на обоих).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
from test_gl3v_xgbtik_st32_formy import restore, rows17  # noqa: F401  (фикстура restore, синтетические строки 17 бумаг)
from test_gl3v_xgbtik_st35_helpers import reg  # noqa: F401  (фикстура reg: ступени круга 11 в реестрах процесса)

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import ocenka, st6_ostatki as O, st14_forms, st35_forms as F, store
from models_v2.gl3v.xgbtik.consts import EPS

STAGE, H5, YEARS = "T28lxc62gv100", 5, (2017, 2018, 2019)
TK = list(data.TICKERS)


def sd(k: int, y: int) -> float:
    return (0.2 + 0.03 * k) * 3.0 ** (y - 2017)  # у бумаги и года свой разброс остатков: перепутанное окно или бумага видны


def make_resid() -> dict:
    rng = np.random.default_rng(11)
    return {(t, y): rng.normal(0.0, sd(k, y), 40) for k, t in enumerate(TK) for y in YEARS}


def write_stage(root, resid, st_mod=store, o_mod=O) -> None:
    """Ячейки ступени STAGE (h5, якоря 2017–2019: по две строки прогноза на бумагу) и остатки валидации resid[(бумага, якорь)] при ŷ = 0; пишут модули st_mod / o_mod (у мутанта — свои ключи)."""
    for t in TK:
        for y in YEARS:
            d = pd.to_datetime([f"{y}-03-01", f"{y}-03-02"])
            rows = pd.DataFrame({"ticker": t, "date": d, "tdate": d + pd.Timedelta(days=7), "rv": [1.0, 2.0], "y": np.log([1.0, 2.0]),
                                 "yhat": [0.3, -0.2], "s2_tr": [0.8, 0.4], "s2_val": [0.2, 0.6]})
            st_mod.save(rows, {"stage": STAGE, "ticker": t, "h": H5, "year": y}, f"key{t}{y}", root)
            vd = pd.date_range(f"{y - 1}-01-10", periods=len(resid[(t, y)]))
            o_mod.save(pd.DataFrame({"ticker": t, "date": vd, "tdate": vd, "rv": 1.0, "y": resid[(t, y)], "yhat": 0.0}), STAGE, t, H5, y, root)


def expected_s2(resid, t, y) -> float:
    return float(np.var(np.concatenate([resid[(t, a)] for a in range(2017, y + 1)]), ddof=1))  # только остатки якорей 2017…y этой бумаги, ddof 1


# ---------- (1) T2a: exp(ŷ + s²_обуч/2) ----------

def rows_t2a(n_days: int) -> pd.DataFrame:
    r = rows17(n_days)
    r["s2_tr"] = r["ticker"].map({t: 0.1 + 0.05 * k for k, t in enumerate(TK)})  # у бумаги своя дисперсия обучения, не равная s2_val
    return r


def check_t2a(frames_of_rows) -> None:
    r = rows_t2a(300)
    fr = frames_of_rows(r)["T2a"]
    np.testing.assert_allclose(fr["f"].to_numpy(), np.clip(np.exp(r["yhat"] + r["s2_tr"] / 2), EPS, None).to_numpy(), rtol=1e-12)
    assert not np.allclose(fr["f"], np.exp(r["yhat"]))  # не «как есть»: поправка ненулевая


def test_t2a_on_round11_stage(reg, restore):  # noqa: F811
    check_t2a(lambda r: F.form_frames(STAGE, r.assign(s2_v=0.25)))
    r = rows_t2a(2400)
    out = F.pair_readings(STAGE, r.assign(s2_v=0.25))["T2a"]  # метрика формы — независимый QLIKE той же формулы
    d = r[(r["date"].dt.year <= 2021) & (r["tdate"] <= pd.Timestamp("2021-12-31"))]
    per = []
    for _, g in d.groupby("ticker"):
        x = g["rv"] / np.exp(g["yhat"] + g["s2_tr"] / 2)
        per.append(float((x - np.log(x) - 1.0).mean()))
    assert abs(out["dev"] - float(np.mean(per))) < 1e-12


def test_mutant_t2a_without_variance_is_caught(tmp_path):
    mut = H.mod(H.mutant(tmp_path, "ocenka.py", '("T2a", rows["s2_tr"] / 2)', '("T2a", rows["s2_tr"] * 0)'), "ocenka")
    with pytest.raises(AssertionError):
        check_t2a(mut.form_frames)


# ---------- (2) T2v: exp(ŷ + s²_в/2) ----------

def t2v_run(oc, root, form_frames=None):
    rows = oc.read_stage(STAGE, H5, YEARS, None, root)
    return rows, (form_frames or oc.form_frames)(rows)


def check_t2v(rows, frames, resid) -> None:
    assert "T2v" in frames
    for k, t in enumerate(TK):
        for y in YEARS:
            sel = ((rows["ticker"] == t) & (rows["date"].dt.year == y)).to_numpy()
            exp = np.clip(np.exp(rows.loc[sel, "yhat"] + expected_s2(resid, t, y) / 2), EPS, None)
            np.testing.assert_allclose(frames["T2v"].loc[sel, "f"].to_numpy(), exp.to_numpy(), rtol=1e-12)
    assert not np.allclose(frames["T2v"]["f"], np.exp(rows["yhat"]))  # не «как есть»
    assert not np.allclose(frames["T2v"]["f"], frames["T2b"]["f"])  # не T2b: остатки всех якорей до года, а не одного


@pytest.fixture
def live(tmp_path, reg, restore):  # noqa: F811
    st14_forms.enable()
    resid = make_resid()
    write_stage(tmp_path / "cells", resid)
    return tmp_path / "cells", resid


def test_t2v_on_round11_stage(live):
    root, resid = live
    rows, _ = t2v_run(ocenka, root)
    fr = F.form_frames(STAGE, rows)  # путь обёртки круга 11
    check_t2v(rows, fr, resid)
    assert set(fr) == set(st14_forms.FORMS11)


def mutant_run(tmp_path, fname, old, new):
    """Копия пакета с одной правкой: ступень STAGE зарегистрирована в её реестре, файлы пишутся её модулями (ключ остатков зависит от кода), формы включены её `st6_forms.enable()`."""
    pkg = H.mutant(tmp_path, fname, old, new)
    mc, mo, ms, mf, moc = (H.mod(pkg, n) for n in ("consts", "st6_ostatki", "store", "st6_forms", "ocenka"))
    mc.STAGES[STAGE] = ("P20", False, None)
    mf.enable()
    resid = make_resid()
    root = tmp_path / "mut" / "cells"  # остатки лежат рядом с cells (`root.parent / "ostatki"`): у мутанта свой родительский каталог
    write_stage(root, resid, ms, mo)
    return resid, root, moc, mo


def test_mutant_t2v_without_variance_is_caught(live, tmp_path):
    resid, root, moc, _ = mutant_run(tmp_path, "st6_forms.py", 'np.exp(rows["yhat"] + rows["s2_v"] / 2)', 'np.exp(rows["yhat"])')
    rows, fr = t2v_run(moc, root)
    with pytest.raises(AssertionError):
        check_t2v(rows, fr, resid)
    rows, fr = t2v_run(ocenka, live[0])  # тот же тест на живом коде — проходит
    check_t2v(rows, fr, live[1])


# ---------- (3) окно остатков T2v: только якоря 2017…Y этой бумаги ----------

def check_window(rows, resid) -> None:
    for t in TK:
        for y in YEARS:
            s = rows.loc[(rows["ticker"] == t) & (rows["date"].dt.year == y), "s2_v"].to_numpy()
            assert len(s) == 2 and np.allclose(s, expected_s2(resid, t, y), rtol=1e-12), (t, y)  # будущие якоря и чужие бумаги в дисперсию не входят
    first = rows.loc[(rows["ticker"] == TK[0]) & (rows["date"].dt.year == 2017), "s2_v"].iloc[0]
    assert first == pytest.approx(float(np.var(make_resid()[(TK[0], 2017)], ddof=1)), rel=1e-12)  # 2017: только остатки 2017, будущее (в 9 раз шире) не входит


def test_t2v_window_has_no_future_anchors(live):
    root, resid = live
    rows, _ = t2v_run(ocenka, root)
    check_window(rows, resid)
    pooled = {(t, a): resid[(t, a)] for t in TK for a in YEARS}  # прямой вызов: в словаре есть якорь 2019, для года 2018 он не нужен
    from models_v2.gl3v.xgbtik.st6_pick import s2_pooled
    assert s2_pooled(pooled, TK[0], 2018) == pytest.approx(expected_s2(resid, TK[0], 2018), rel=1e-12)


WINDOW_MUT = {  # (файл, было, стало, чем ловится)
    "next_anchor_in_window": ("st6_pick.py", "for a in range(first, year + 1):", "for a in range(first, year + 2):", ValueError),  # для года 2019 ждёт якорь 2020: его нет — отказ
    "top_year_for_all": ("st6_ostatki.py", "s2_pooled(resid, t, y, FIRST) for y in years", "s2_pooled(resid, t, top, FIRST) for y in years", AssertionError),  # молча: s²_в одна на все годы
}


@pytest.mark.parametrize("name", list(WINDOW_MUT))
def test_mutant_window_with_future_anchors_is_caught(name, live, tmp_path):
    *change, caught_by = WINDOW_MUT[name]
    resid, root, moc, _ = mutant_run(tmp_path, *change)
    with pytest.raises(caught_by):
        rows, _ = t2v_run(moc, root)
        check_window(rows, resid)
    rows, _ = t2v_run(ocenka, live[0])  # живой код тот же тест проходит
    check_window(rows, live[1])
