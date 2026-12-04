"""Лист Р: лестницы A и B и разброс зёрен на синтетике с известным ответом, без файлов на диске и без КЛ проекта.

Ряд узла — постоянное отношение прогноза к цели (F = m·rv), поэтому QLIKE узла = q(1/m), q(r) = r − ln r − 1, а М17 равен ему же (аналитически).
Мутанты — копии `razl_build.py` внутри пакета (относительные импорты работают); тест падает, если фрагмент мутации не найден.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbfix import razl_build as B, razl_core as C, razl_data as D, razl_spec as S

TICKERS = [f"T{i:02d}" for i in range(17)]
SERIES = ["PRINT", "T2FULLR2", "KVR2", "D1", "K2", "I5", "XL6"]  # узлы 0–6 (узел 7 = XL6 с КЛ1)
M_RAW = dict(zip(SERIES, [3.0, 2.5, 2.2, 2.0, 1.9, 1.8, 1.7]))  # множитель F/rv без калибровки: у каждого узла свой — М17 различны
M_KL1 = dict(zip(SERIES, [1.8, 1.7, 1.5, 1.4, 1.35, 1.3, 1.25]))  # после «калибровки» (синтетической): тоже различны, и КЛ узла-соседа даёт иное число
EPS = 0.02  # три зерна: множители m(1 − EPS), m, m(1 + EPS)


def q(m: float) -> float:
    r = 1.0 / m
    return r - math.log(r) - 1.0


def frame(m: float) -> pd.DataFrame:
    dates = pd.bdate_range("2017-01-02", "2025-12-30")[::40]
    rows = [(d, t, 1.0 + 0.1 * (i % 7), 0.0) for i, d in enumerate(dates) for t in TICKERS]
    df = pd.DataFrame(rows, columns=["date", "ticker", "rv", "f"])
    df["f"] = df["rv"] * m
    return df


def fake_frames(key: str, variant: str) -> list:
    base = {"raw": M_RAW, "kl1": M_KL1, "kl4": {**M_KL1, "T2FULLR2": 1.6}}[variant][key]
    return [frame(base * (1 + EPS * j)) for j in ((0,) if key == "PRINT" else (-1, 0, 1))]


def node_q(key: str, variant: str) -> tuple:
    """(среднее потерь зёрен, полуразмах М17 между зёрнами) — аналитически."""
    base = {"raw": M_RAW, "kl1": M_KL1}[variant][key]
    qs = [q(base * (1 + EPS * j)) for j in ((0,) if key == "PRINT" else (-1, 0, 1))]
    return sum(qs) / len(qs), (max(qs) - min(qs)) / 2 if len(qs) > 1 else float("nan")


@pytest.fixture(scope="module")
def tables():
    mp = pytest.MonkeyPatch()
    mp.setattr(D, "frames", fake_frames)
    try:
        own, per = B.load_losses(sorted(SERIES, key=list(D.SERIES).index))
        W = C.wide(own)
        Ws = C.add_columns(W, per)
        present = list(range(8))
        m17t = B.m17_table(W, own, {}, present)
        zt = B.zerna_table(Ws, {}, present)
        yield {"m17": m17t, "zerna": zt, "sprav": B.sprav_table(Ws, {}), "vklad": B.vklad_table(m17t, present, zt), "present": present}
    finally:
        mp.undo()


def expected_ladders() -> tuple:
    a = [node_q(s, "raw")[0] for s in SERIES] + [node_q("XL6", "kl1")[0]]
    b = [node_q("PRINT", "raw")[0]] + [node_q(s, "kl1")[0] for s in SERIES] + [node_q("XL6", "kl1")[0]]
    return np.diff(a), np.diff(b)


def steps(v: pd.DataFrame, lad: str, w: str = "full") -> pd.DataFrame:
    return v[v["лестница"].str.startswith(lad) & (v["окно"] == w)]


def test_ladders_a_and_b_known_answer(tables):
    ea, eb = expected_ladders()
    for w in C.WINDOW_ORDER:
        assert steps(tables["vklad"], "A", w)["вклад ΔQLIKE"].to_numpy() == pytest.approx(ea, abs=1e-12)
        assert steps(tables["vklad"], "B", w)["вклад ΔQLIKE"].to_numpy() == pytest.approx(eb, abs=1e-12)
    assert (tables["vklad"]["невязка тождества"].abs() < 1e-12).all()
    assert eb[0] != pytest.approx(ea[0], abs=1e-3) and abs(eb[1]) > 0  # лестницы различны: калибровка первой даёт иные шаги


def test_zerna_halfrange_and_one_seed_node_known_answer(tables):
    z = tables["zerna"]
    for i, s in enumerate(SERIES[:7]):
        for v, var in (("raw", "без КЛ"), ("kl1", "КЛ1")):
            r = z[(z["узел"] == i) & (z["вариант"] == var) & (z["окно"] == "full")].iloc[0]
            mean_q, hr = node_q(s, v)
            assert r["зёрен"] == (1 if i == 0 else 3)
            if i == 0:
                assert pd.isna(r["полуразмах"]) and r["М17 зерно 42"] == pytest.approx(mean_q)  # одно зерно: разброс не оценён
            else:
                assert r["полуразмах"] == pytest.approx(hr, abs=1e-12) and r["max"] - r["min"] == pytest.approx(2 * hr, abs=1e-12)


def test_sprav_one_seed_row_known_answer(tables):
    p = tables["sprav"]
    r = p[(p["окно"] == "full") & (p["строка"] == "узел 1, одно зерно 42")].iloc[0]
    assert r["М17 узла 1"] == pytest.approx(q(M_RAW["T2FULLR2"] * (1 - EPS)), abs=1e-12)  # зерно 42 — первое: множитель m(1 − EPS)
    assert r["вклад шага 0 → 1"] == pytest.approx(r["М17 узла 1"] - q(M_RAW["PRINT"]), abs=1e-12)
    three = p[(p["окно"] == "full") & p["строка"].str.contains("три зерна")].iloc[0]
    assert three["вклад шага 0 → 1"] == pytest.approx(node_q("T2FULLR2", "raw")[0] - q(M_RAW["PRINT"]), abs=1e-12) and three["вклад шага 0 → 1"] != pytest.approx(r["вклад шага 0 → 1"], abs=1e-9)


def load_mutant(tmp_path: Path, old: str, new: str):
    src = Path(B.__file__).read_text(encoding="utf-8")
    assert src.count(old) == 1, "фрагмент мутации не найден"
    p = tmp_path / "razl_build_mut2.py"
    p.write_text(src.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("models_v2.gl3v.xgbfix.razl_build_mut2", p)
    mut = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mut)
    return mut


def test_mutant_kl_of_neighbour_node_in_ladder_b_is_caught(tmp_path, tables):
    mut = load_mutant(tmp_path, 'cols_b = {i: col(S.SPEC[i]["series"], "kl1") for i in S.NODES}', 'cols_b = {i: col(S.SPEC[max(i - 1, 0)]["series"], "kl1") for i in S.NODES}')
    _, eb = expected_ladders()
    bad = mut.vklad_table(tables["m17"], tables["present"], tables["zerna"])
    got = steps(bad, "B")["вклад ΔQLIKE"].to_numpy()
    assert (bad["невязка тождества"].abs() < 1e-12).all()  # тождество цело (телескопическая сумма) — ловит только значение шага
    assert not np.allclose(got, eb, atol=1e-9) and abs(got[1]) < 1e-12  # узел 1 получил КЛ узла 0: шаг 0 → 1 обнулился
    assert S.SPEC[0]["series"] == "PRINT"


# ---- порог разброса: ручная таблица с известным ответом ----
def hand(vals: dict, hr: dict) -> tuple:
    """M17-таблица узлов 0–6 (без КЛ и КЛ1) и таблица разброса: hr[(узел, вариант)] — полуразмах; NaN — не оценён."""
    m, z = [], []
    for w in C.WINDOW_ORDER:
        for i in range(7):
            for var in ("без КЛ", "КЛ1"):
                m.append({"узел": i, "вариант": var, "окно": w, "М17 общие": vals[(i, var)], "строк общих": 10})
                z.append({"узел": i, "вариант": var, "окно": w, "полуразмах": hr.get((i, var), float("nan"))})
    return pd.DataFrame(m), pd.DataFrame(z)


RAW = [1.0, 0.875, 0.75, 0.5, 0.498, 0.375, 0.25]  # шаги A: −0,125; −0,125; −0,25; −0,002; −0,123; −0,125; затем КЛ1 узла 6: −0,0625
VALS = {**{(i, "без КЛ"): x for i, x in enumerate(RAW)}, **{(i, "КЛ1"): x - 0.0625 for i, x in enumerate(RAW)}}
HR = {(2, "без КЛ"): 0.0, (3, "без КЛ"): 0.004, (4, "без КЛ"): 0.001, (5, "без КЛ"): 0.125, (6, "без КЛ"): 0.0625, (6, "КЛ1"): 0.5}  # узлы 0, 1 — одно зерно (NaN)
EXPECT = {(0, 1): ("не оценён", None), (1, 2): ("нет", 0.0), (2, 3): ("нет", 0.004), (3, 4): ("да", 0.004), (4, 5): ("да", 0.125), (5, 6): ("нет", 0.125), (6, 7): ("да", 0.5)}


def flags(vklad_fn=None) -> dict:
    m, z = hand(VALS, HR)
    a = steps((vklad_fn or B.vklad_table)(m, list(range(8)), z), "A")
    return {(int(r["от узла"]), int(r["к узлу"])): (r["в пределах разброса зёрен"], r["порог разброса зёрен"]) for _, r in a.iterrows()}


def test_noise_threshold_is_larger_halfrange_of_two_nodes_boundary_strict_nan_not_zero():
    got = flags()
    for k, (word, thr) in EXPECT.items():
        assert got[k][0] == word, k
        assert (np.isnan(got[k][1]) if thr is None else got[k][1] == pytest.approx(thr)), k  # порог — большее из двух; ноль ≠ «не оценён»


def mutant_core(tmp_path: Path, old: str, new: str):
    src = Path(C.__file__).read_text(encoding="utf-8")
    assert src.count(old) == 1, "фрагмент мутации не найден"
    p = tmp_path / "razl_core_mut2.py"
    p.write_text(src.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("razl_core_mut2", p)
    mut = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mut)
    return mut


def test_threshold_mutants_caught(tmp_path):
    smaller = load_mutant(tmp_path, "thr = max((x for x in (a, b)", "thr = min((x for x in (a, b)")  # порог по меньшему из двух узлов
    assert flags(smaller.vklad_table)[(3, 4)][0] == "нет" != flags()[(3, 4)][0]
    non_strict = mutant_core(tmp_path, "abs(delta) < thr", "abs(delta) <= thr")  # граница включена
    assert non_strict.within_noise(0.125, 0.125) and not C.within_noise(0.125, 0.125)
    assert not C.within_noise(0.5, float("nan")) and C.within_noise(1e-9, 1.0) and not C.within_noise(-1.0, 1.0) and C.within_noise(-0.5, 1.0)  # порог не оценён — не «в пределах»; знак вклада не влияет
