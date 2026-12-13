"""Отчёт Р3-GJR (`m7z/gjr3_tab.py`, `gjr3_irao.py`, `gjr3_report.py`): известные ответы на синтетике, N по своему ключу, сверка списков, подложенные ошибки.

Мутанты подменяют функцию или данные в самом тесте. Тест в сеть не ходит; боевые ряды читает только test_check_*, test_sources_*, test_freeze_*.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr, stats
from models_v2.gl3v.m7z import gjr3_data as GD
from models_v2.gl3v.m7z import gjr3_irao as IR
from models_v2.gl3v.m7z import gjr3_report as RP
from models_v2.gl3v.m7z import gjr3_run as RUN
from models_v2.gl3v.m7z import gjr3_tab as TB

TK = list(__import__("models_v2.gl3v.common.data", fromlist=["TICKERS"]).TICKERS)


def _frames(spec: dict, years=(2017, 2018, 2019, 2020, 2021), n=260):
    """spec: имя ряда -> функция (ticker, rv) -> f. Один и тот же rv у всех рядов."""
    rng = np.random.default_rng(11)
    d = pd.bdate_range(f"{years[0]}-01-02", periods=n * len(years))
    rv = {t: np.exp(rng.normal(0, 0.5, len(d))) * 1e-4 for t in TK}
    return {k: [pd.concat([pd.DataFrame({"date": d, "ticker": t, "rv": rv[t], "f": fn(t, rv[t])}) for t in TK], ignore_index=True)] for k, fn in spec.items()}


def _patch(monkeypatch, fr):
    monkeypatch.setattr(GD, "load", lambda name, scope, h: [x.copy() for x in fr[name]])


def test_decomposition_irao_part_equals_total_and_mutation_shared_parameters_is_caught(monkeypatch):
    base = {"print": lambda t, rv: rv * (50.0 if t == "IRAO" else 1.0), "noirao": lambda t, rv: rv * 1.0, "gjrz": lambda t, rv: rv * 2.0,
            "printed": lambda t, rv: rv * (50.0 if t == "IRAO" else 1.0)}
    _patch(monkeypatch, _frames(base, years=(2019,)))
    D = IR.decomposition().iloc[0]
    assert D["diff_others_part"] == pytest.approx(0.0, abs=1e-15) and D["diff_irao_part"] == pytest.approx(D["diff_total"], rel=1e-12)
    assert D["m17_print"] - D["m17_print_ex_irao16"] > 0 and D["m17_print_ex_irao16"] == pytest.approx(D["m17_noirao"], rel=1e-12)
    bad = dict(base, print=lambda t, rv: rv * (50.0 if t in ("IRAO", "SBER") else 1.0))  # «общие параметры»: у SBER тоже искажён
    _patch(monkeypatch, _frames(bad, years=(2019,)))
    assert abs(IR.decomposition().iloc[0]["diff_others_part"]) > 1e-3


def test_stats_sign_and_holm_uses_program_n_not_rows(monkeypatch):
    def noisy(s):  # f = rv·exp(ε), ε ~ N(0, s²) — у FINAL шум больше, p ≠ 0
        return lambda t, rv: rv * np.exp(np.random.default_rng(TK.index(t) + 100 * int(s * 1000)).normal(0, s, len(rv)))
    spec = {"gjrz": noisy(0.30), "gjrd": noisy(0.31), "sym": noisy(0.32), "final": noisy(0.40)}
    _patch(monkeypatch, _frames(spec))
    S = TB.stats_table(37499)
    dev = S[S["window"].str.startswith("dev")]
    assert (dev["mean_diff"] > 0).all() and (dev["t_nw"] > 0).all()  # строка лучше FINAL → положительное t
    assert (dev["p_holm_N"] >= dev["p_holm_m9"] - 1e-15).all() and (dev["p_holm_N"] > dev["p_holm_m9"]).any()
    p = dev["p1"].to_numpy()
    assert np.allclose(dev["p_holm_N"], stats.holm(p, 37499)) and np.allclose(dev["p_holm_m9"], stats.holm(p))
    swapped = {"gjrz": spec["final"], "gjrd": spec["final"], "sym": spec["final"], "final": spec["gjrz"]}  # мутант: знак контраста перевёрнут
    _patch(monkeypatch, _frames(swapped))
    assert (TB.stats_table(37499).query("window.str.startswith('dev')", engine="python")["mean_diff"] < 0).all()


def test_n_own_ignores_registrations_after_the_last_own_one(monkeypatch):
    def row(i, scope="dev", kind="reg"):
        return {"kind": kind, "id": i, "scope": scope, "h": "1"}
    own1, own2 = RUN.IDS["sym"]["dev"], RUN.IDS["k2"]["dev"]
    rows = [row(own1), row("M7r3.X"), row(own2), row("res-only", kind="res")]
    monkeypatch.setattr(reestr, "read", lambda *a, **k: list(rows))
    monkeypatch.setattr(reestr, "n_prior", lambda *a, **k: 100)
    n0 = RUN.n_own()
    assert n0 == 3 + 100
    rows += [row("LATER1"), row("M7r3.LATER2")]  # чужие (в т. ч. с префиксом M7r3.) после последней своей — N не меняется (№ 178/215, 219 б)
    assert RUN.n_own() == n0
    rows.insert(0, row("EARLIER"))
    assert RUN.n_own() == n0 + 1
    rows[:] = [row("A"), row("M7r3.X")]
    with pytest.raises(SystemExit):
        RUN.n_own()


def test_sources_table_known_cells():
    S = IR.sources_table().set_index("ticker")
    assert S.loc["IRAO", IR.SRC[0]] == "да" and S.loc["IRAO", IR.SRC[7]] == "нет" and "отсутствует" in S.loc["IRAO", IR.SRC[8]]
    assert S.loc["GAZP", IR.SRC[0]] == "нет" and S.loc["GAZP", IR.SRC[7]] == "да" and S.loc["GAZP", IR.SRC[4]] == "нет"
    assert S.loc["LSRG", IR.SRC[7]] == "нет" and S.loc["OGKB", IR.SRC[7]] == "нет" and S.loc["SBER", IR.SRC[8]] == "не названа"
    assert (S[IR.SRC[9]].str.startswith("н/д")).all()
    assert sum(S[IR.SRC[0]] == "да") == 17 and sum(S[IR.SRC[7]] == "да") == 17


def test_check_catches_edited_report_and_does_not_write(monkeypatch, capsys):
    real = RP.outputs

    def edited(T):
        o = real(T)
        o["GJR3_REPORT.md"] = o["GJR3_REPORT.md"].replace("0.", "9.", 1)  # подменённое число
        return o
    monkeypatch.setattr(RP, "outputs", edited)
    before = (RP.DOC / "GJR3_REPORT.md").read_bytes()
    assert RP.cmd_check() == 1
    assert "GJR3_REPORT.md: не совпал" in capsys.readouterr().out
    assert (RP.DOC / "GJR3_REPORT.md").read_bytes() == before


def test_freeze_covers_every_gjr3_module_and_series():
    fz = RP.frz.load(RP.FREEZE)
    assert fz is not None
    code = {k.split("/")[-1] for k in fz["code"]}
    mods = {p.name for p in RP.Path(RP.__file__).parent.glob("gjr3_*.py")}
    assert mods <= code
    assert set(fz["series"]) == set(RP.series_now())
    assert all(len(p.read_text().splitlines()) <= 200 for p in RP.Path(RP.__file__).parent.glob("gjr3_*.py"))
