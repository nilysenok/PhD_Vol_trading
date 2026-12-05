"""Окно 2019: уровни XGBoost против теста 2019 HAR-J отдельным прогоном (сводный csv), пометка в SRAVNENIE, чтение csv; мутанты `sravn_t2019`."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import test_gl3v_xgbtik_sravn_helpers as H

from models_v2.gl3v.xgbtik import sravn_core as C, sravn_data as D, sravn_md as T, sravn_t2019 as Q

SRC = Path(__file__).resolve().parents[1] / "models_v2/gl3v/xgbtik/sravn_t2019.py"
ABS = ("from . import sravn_core as C, sravn_md as T", "from models_v2.gl3v.xgbtik import sravn_core as C, sravn_md as T")
TK = H.TICKERS  # 17 бумаг
XG = {k: 0.30 + 0.01 * (k % 5) for k in range(17)}
HJ = {k: 0.32 for k in range(17)}  # XGBoost лучше там, где XG < 0.32: k % 5 in (0, 1) → k = 0,1,5,6,10,11,15,16 → 8 из 17
BETTER = sum(1 for k in range(17) if XG[k] < HJ[k])


def scen():
    res = {h: {"by_ticker": pd.DataFrame({"2019_x": [XG[k] for k in range(17)]}, index=TK), "windows": {"2019": {"m17_x": sum(XG.values()) / 17}}} for h in (1, 5, 22)}
    t19 = {h: {t: HJ[k] for k, t in enumerate(TK)} for h in (1, 5, 22)}
    return res, t19


def test_levels_known_answer():
    res, t19 = scen()
    r = Q.level_rows(res, t19)[0]
    assert r["mx"] == pytest.approx(sum(XG.values()) / 17) and r["mh"] == pytest.approx(0.32)
    assert r["better"] == BETTER == 8 and r["razn"] == pytest.approx(r["mx"] - 0.32) and r["pct"] == pytest.approx(100 * r["mx"] / 0.32)
    assert r["razn"] < 0 < r["mh"]  # XGBoost ниже по уровню: разность отрицательна, отношение < 100


def test_levels_refuse_on_mismatch():
    res, t19 = scen()
    t19[1].pop(TK[0])
    with pytest.raises(C.Refusal):
        Q.level_rows(res, t19)
    res, t19 = scen()
    res[5]["windows"]["2019"]["m17_x"] += 1e-3
    with pytest.raises(C.Refusal):
        Q.level_rows(res, t19)


def test_note_in_csv_and_md():
    res, t19 = scen()
    lv = Q.level_rows(res, t19)
    assert Q.NOTE in Q.md_section(lv, res, t19) and Q.NOTE_CSV in Q.levels_csv(lv)
    row =T.sravn_rows({1: {"windows": {w: {"n_rows": 1, "n_dates": 1, "m17_x": 1.0, "m17_h": 1.0, "razn": 0.0, "otnoshenie_pct": 100.0, "lag": 5, "dm": 0.0, "p_two": 1.0,
                                           "n_luchshe": 1, "n_tickers": 17, "p_two_proekt": 1.0} for w in C.WINDOWS}}}, {1: 1.0}, {1: "v"})
    notes = {r[2]: r[-1] for r in row}
    assert notes["2019"] == T.NOTE_2019_CSV and all(v == "" for w, v in notes.items() if w != "2019") and len(row[0]) == len(T.SRAVN_HEAD)


def _csv(tmp_path, mutate=None):
    lines = ["# статус: x", "h,бумага,QLIKE_2019_отдельный_прогон"]
    for h in (1, 5, 22):
        lines += [f"{h},{t},{HJ[k]}" for k, t in enumerate(TK)] + [f"{h},М17,0.32"]
    if mutate:
        lines = mutate(lines)
    p = tmp_path / "T.csv"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_load_t2019_reads_and_refuses(tmp_path):
    got = D.load_t2019(_csv(tmp_path))
    assert set(got) == {1, 5, 22} and all(len(v) == 17 for v in got.values()) and got[1][TK[3]] == 0.32
    for mut in (lambda ls: [x.replace(",М17,0.32", ",М17,0.33", 1) for x in ls], lambda ls: [x for x in ls if ",T05," not in x or not x.startswith("5,")]):
        with pytest.raises(C.Refusal):
            D.load_t2019(_csv(tmp_path, mut))


def test_real_file_sha_and_numbers():
    if not (D.HARJ_DIR / D.T2019_FILE).exists():
        pytest.skip("сводный csv не скачан")
    got = D.load_t2019()
    for h, v in {1: 0.300500, 5: 0.406838, 22: 0.464379}.items():
        assert abs(sum(got[h].values()) / 17 - v) < 5e-7


MUTANTS = {
    "luchshe_naoborot": [("if float(t[k]) < t19[h][k])", "if float(t[k]) > t19[h][k])")],
    "znak_raznosti": [("\"razn\": mx - mh", "\"razn\": mh - mx")],
    "otnoshenie_naoborot": [("100.0 * mx / mh", "100.0 * mh / mx")],
    "bez_proverki_bumag": [("if set(t.index) != set(t19[h]):", "if False:")],
}


def props(mod) -> dict:
    """Свойства модуля на сценарии с известным ответом; у немутированного модуля все True."""
    res, t19 = scen()
    r = mod.level_rows(res, t19)[0]
    res2, t2 = scen()
    t2[1].pop(TK[0])
    t2[1]["ZZZZ"] = 0.3  # набор бумаг HAR-J не совпал с XGBoost
    try:
        mod.level_rows(res2, t2)
        refuses = False
    except C.Refusal:
        refuses = True
    except KeyError:
        refuses = False
    return {"luchshe_naoborot": r["better"] == BETTER, "znak_raznosti": r["razn"] < 0, "otnoshenie_naoborot": r["pct"] < 100, "bez_proverki_bumag": refuses}


def test_unmutated_copy_passes(tmp_path):
    assert all(props(H.load_module(SRC, tmp_path, "t2019_ok", [ABS])).values())


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_caught(tmp_path, name):
    m = H.load_module(SRC, tmp_path, f"t2019_{name}", [ABS] + MUTANTS[name])
    assert props(m)[name] is False, f"мутант {name} не пойман"
