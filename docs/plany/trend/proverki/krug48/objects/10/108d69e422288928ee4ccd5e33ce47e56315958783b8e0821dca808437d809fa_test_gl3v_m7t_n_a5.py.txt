"""Р3-M7T: N закрытого этапа по своим id (класс № 178 / 219 б) для GJR и NN; строка GJR 10-минутный — основная, дневной — сравнительная (Ж-313 А5).

Реестр подменяется синтетическим (`reestr.read`, `reestr.n_prior`); реальный реестр сверяется с `GJR3_STATS.csv` / `NN3_STATS.csv`.
Мутанты — копии модулей: счёт по префиксу `M7r3.`, счёт без обрезки по своей последней регистрации, переставленные подписи рядов, сводка на дневном ряду.
"""
from __future__ import annotations

import models_v2.s14  # noqa: F401  № 152: torch на 1 поток до любых вычислений torch (lightgbm/xgboost в том же процессе)

import pandas as pd
import pytest

import gl3v_m7t_helpers as H
from models_v2.gl3v.common import reestr
from models_v2.gl3v.m7z import gjr3_data, gjr3_run, gjrd_run, gjrd_tab, nn3_k2, nn3_report, nn3_train

PRIOR = 100


def _reg(i, h, scope="dev"):
    return {"kind": "reg", "id": i, "scope": scope, "h": str(h)}


def _rows(own_ids, foreign_before=5, foreign_after=3):
    r = [_reg(f"M7z.OLD{k}", h) for k in range(foreign_before) for h in (1, 5, 22)][:foreign_before]
    r += [_reg(i, h) for i in own_ids for h in (1, 5, 22)]
    r += [{"kind": "res", "id": own_ids[0], "scope": "dev", "h": "1"}]                          # результат — не регистрация
    r += [_reg(f"M7r3.FOREIGN{k}", 1) for k in range(foreign_after)]                          # чужая регистрация ПОСЛЕ своей
    r += [{"kind": "reg", "id": "M7r3.TEST", "scope": "test", "h": "1"}]                       # scope вне счёта
    return r


def _n_case(fn, own_ids, mp):
    rows = _rows(own_ids)
    mp.setattr(reestr, "read", lambda *a, **k: rows)
    mp.setattr(reestr, "n_prior", lambda *a, **k: PRIOR)
    assert fn() == 5 + 3 * len(own_ids) + PRIOR, "N = пары (id, h) до последней СВОЕЙ регистрации + прежние; чужие после — не в счёте"
    rows.insert(0, _reg("M7r3.FOREIGN_EARLY", 5))
    assert fn() == 6 + 3 * len(own_ids) + PRIOR, "чужая регистрация ДО своей входит в N"


GJR_IDS = sorted(i for d in gjr3_run.IDS.values() for i in d.values())
NN_IDS = sorted([i for d in nn3_train.IDS.values() for i in d.values()] + [i for d in nn3_k2.IDS.values() for i in d.values()])


def test_gjr3_n_own_by_own_ids(monkeypatch):
    _n_case(gjr3_run.n_own, GJR_IDS, monkeypatch)


def test_nn3_n_own_by_own_ids(monkeypatch):
    _n_case(nn3_report.n_own, NN_IDS, monkeypatch)


@pytest.mark.parametrize("mod,old,new,ids", [
    ("gjr3_run", "r[\"kind\"] == \"reg\" and r[\"id\"] in mine:\n            last = i", "r[\"kind\"] == \"reg\" and r[\"id\"].startswith(\"M7r3.\"):\n            last = i", GJR_IDS),
    ("gjr3_run", "for r in rows[:last + 1] if", "for r in rows if", GJR_IDS),
    ("nn3_report", "r[\"kind\"] == \"reg\" and r[\"id\"] in mine:\n            last = i", "r[\"kind\"] == \"reg\" and r[\"id\"].startswith(\"M7r3.\"):\n            last = i", NN_IDS),
    ("nn3_report", "for r in rows[:last + 1] if", "for r in rows if", NN_IDS),
])
def test_n_own_mutants_caught(monkeypatch, mod, old, new, ids):
    m = H.mutant(mod, old, new)
    with pytest.raises(AssertionError):
        _n_case(m.n_own, ids, monkeypatch)


def test_gjr3_n_own_refuses_without_own_registration(monkeypatch):
    monkeypatch.setattr(reestr, "read", lambda *a, **k: [_reg("M7r3.FOREIGN", 1)])
    with pytest.raises(SystemExit):
        gjr3_run.n_own()


def test_real_n_equals_tables():
    g = pd.read_csv(H.ROOT / "docs/otchety/gl3v/M7/GJR3_STATS.csv")
    n = pd.read_csv(H.ROOT / "docs/otchety/gl3v/M7/NN3_STATS.csv")
    assert set(g["N"]) == {gjr3_run.n_own()}, (set(g["N"]), gjr3_run.n_own())
    assert set(n["N"]) == {nn3_report.n_own()}, (set(n["N"]), nn3_report.n_own())
    assert gjr3_run.n_own() < nn3_report.n_own(), "GJR (зарегистрирован раньше) не получает регистраций NN"


# ---------- А5: 10-минутный GJR основной, дневной — сравнительный ----------
def _a5_labels(gd, tab):
    assert "основная" in gd.LABEL["gjrz"] and "10" in gd.LABEL["gjrz"]
    assert "дополнительная" in gd.LABEL["gjrd"] and "дневная" in gd.LABEL["gjrd"]
    assert tab.LABEL["main"].startswith("основная: 10-минутный") and tab.LABEL["gjrd"].startswith("дневной")


def test_a5_labels_in_code():
    _a5_labels(gjr3_data, gjrd_tab)


def test_a5_label_swap_mutant_caught():
    old = '"gjrz": "GJRZ основная (10 мин, прогноз вперёд)", "gjrd": "GJRD дневная (дополнительная)"'
    new = '"gjrz": "GJRZ дневная (дополнительная)", "gjrd": "GJRD основная (10 мин, прогноз вперёд)"'
    with pytest.raises(AssertionError):
        _a5_labels(H.mutant("gjr3_data", old, new), gjrd_tab)


def _a5_svod(data):
    assert data.CURRENT["GJR-GARCH"] == "gjrz", "строка GJR сводки — основной 10-минутный ряд"
    assert data.CURRENT["GJR-GARCH"] != "gjrd"


def test_a5_svod_uses_main_series():
    from models_v2.gl3v.svod import data
    _a5_svod(data)


def test_a5_svod_mutant_daily_as_main_caught():
    m = H.mutant("data", 'CURRENT = {"GJR-GARCH": "gjrz"', 'CURRENT = {"GJR-GARCH": "gjrd"', pkg="models_v2.gl3v.svod")
    with pytest.raises(AssertionError):
        _a5_svod(m)


def test_a5_registry_notes_and_reports():
    rows = [r for r in reestr.read() if r["kind"] == "reg"]
    daily = {r["note"] for r in rows if r["id"].startswith("M7z.GJRD.")}
    main = {r["note"] for r in rows if r["id"].startswith("M7z.GJRS.")}
    assert daily and all("не кандидат главы" in n for n in daily), daily
    assert main and not any("не кандидат главы" in n for n in main), main
    assert gjrd_run.NOTE in daily
    rep = (H.ROOT / "docs/otchety/gl3v/M7/GJR3_REPORT.md").read_text(encoding="utf-8")
    assert "GJRZ основная (10 мин, прогноз вперёд)" in rep and "GJRD дневная (дополнительная)" in rep
    assert "основная" not in "GJRD дневная (дополнительная)"
    dr = (H.ROOT / "docs/otchety/gl3v/M7/GJR_DAILY_REPORT.md").read_text(encoding="utf-8")
    assert "основная: 10-минутный GJR" in dr or "основной строки" in dr
