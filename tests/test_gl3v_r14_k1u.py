"""R14, замечания проверки Л1 (`VERIFY_K1LINE.md`): (а) Холм m = 9 «с сигналом» (3 пары h1 + 6 пар h5, h22 без сигнала), m = 3 рядом; (б) в генераторах нет вписанных 99 / 100 / 36 / 200 / 10 000;
(в) мутант «цель 0,300 достигнута» в прозе примечания и «выше цели» → «ниже цели» ловится. Числа читаются из записанных файлов, своя реализация Холма."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.otd import r11chk
from models_v2.gl3v.t4k1u import vkl

ROOT = Path(__file__).resolve().parents[1]
K1 = ROOT / "docs/otchety/gl3v/T4/K1"
MODS = (ROOT / "models_v2/gl3v/t4k1u/vkl.py", ROOT / "models_v2/gl3v/otd/r13k1.py")


def holm(p, m=None):
    """Свой Холм: по возрастанию (m − i)·p, накопленный максимум, потолок 1."""
    p = np.asarray(p, float)
    m = len(p) if m is None else m
    o = np.argsort(p)
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(len(p))) * p[o]))
    out = np.empty(len(p))
    out[o] = adj
    return out


@pytest.fixture(scope="module")
def csv() -> pd.DataFrame:
    return pd.read_csv(K1 / "K1S_VKL_H1.csv")


@pytest.mark.parametrize("window", ["full", "2022–2025"])
def test_with_signal_main_holm_is_m9_over_three_signal_and_six_no_signal_pairs(csv, window):
    d = csv[(csv["window"] == window) & csv["variant"].isin(["с сигналом", "без сигнала"]) & csv["model"].isin(["HAR-J", "XGBoost", "LightGBM"])]
    sig, oth = d[(d["variant"] == "с сигналом") & (d["h"] == 1)], d[(d["variant"] == "без сигнала") & (d["h"] != 1)]
    assert len(sig) == 3 and len(oth) == 6
    want = holm(list(sig["p_dm"]) + list(oth["p_dm"]), 9)[:3]
    assert list(sig["p_holm_m9"]) == pytest.approx(list(want), rel=1e-8)
    assert list(sig["p_holm"]) == pytest.approx(list(holm(sig["p_dm"], 3)), rel=1e-8)             # m = 3 остался рядом
    assert (sig["m_main"] == 9).all() and (sig["m_ref"] == 3).all() and (sig["p_holm_m9"] >= sig["p_holm"]).all()


def test_known_answer_full_matches_independent_check(csv):
    d = csv[(csv["window"] == "full") & (csv["variant"] == "с сигналом") & (csv["h"] == 1)].set_index("model")
    assert [f"{d.loc[m, 'p_holm_m9']:.3g}" for m in ("HAR-J", "XGBoost", "LightGBM")] == ["0.000689", "0.107", "0.0918"]    # числа проверяющего (VERIFY_K1LINE п. 1)


def test_mutation_holm3_in_main_column_is_caught(csv):
    """Мутант: основная колонка «с сигналом» считается Холмом m = 3 (как до замечания проверки) — записанная колонка m = 9 отличается от него, а `holm9` отказывает на семействе из 3 p."""
    d = csv[(csv["window"] == "full") & (csv["variant"] == "с сигналом") & (csv["h"] == 1)]
    mut = holm(d["p_dm"], 3)
    assert not np.allclose(mut, d["p_holm_m9"]) and np.allclose(mut, d["p_holm"])
    with pytest.raises(vkl.Refusal):
        vkl.holm9(list(d["p_dm"]))


def test_no_typed_threshold_pair_count_or_permutation_numbers_in_generators():
    bad = []
    for p in MODS:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr)}   # строки документации — не вписанные числа
        for n in ast.walk(tree):
            if id(n) in docs:
                continue
            if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool) and n.value in (99, 36, 200, 201, 10000):
                bad.append(f"{p.name}:{n.lineno}: {n.value}")
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.search(r"m = 36|R = 200|R = 10 ?000|\b99 строк|< 100\b|1/201", n.value):
                bad.append(f"{p.name}:{n.lineno}: {n.value[:40]}")
    assert bad == []


def test_report_numbers_come_from_files_not_text():
    """Значения порога, числа пар и R в отчёте берутся из `t4k1u.spec`, `K1_POTOLOK.csv`, `K1S_UST.md`: файл отчёта содержит их, а генератор — нет."""
    t = (K1 / "K1S_VKL_H1.md").read_text(encoding="utf-8")
    pot = pd.read_csv(K1 / "K1_POTOLOK.csv")
    n5 = int(pot[(pot["table"] == "potolok") & (pot["h"] == 5) & (pot["window"] == "dev") & (pot["variant"] == "K1s")]["n_rows"].iloc[0])
    assert f"dev: {n5} строк слоя <" in t and vkl.layer_rows(5) == n5


@pytest.fixture(scope="module")
def report() -> str:
    return (ROOT / "docs/otchety/gl3v/OTCHET_R13.md").read_text(encoding="utf-8")


def test_honest_report_prose_passes(report):
    assert r11chk.check_line(r11chk.sections(report)) == []


@pytest.mark.parametrize("old,new", [("не достигнута (с сигналом", "достигнута (с сигналом"), ("выше цели на", "ниже цели на")])
def test_mutation_goal_reached_in_prose_of_signal_section_is_caught(report, old, new):
    lines = report.split("\n")
    i = next(n for n, ln in enumerate(lines) if ln.startswith("## (и1в) "))
    k = next(n for n in range(i, len(lines)) if not lines[n].startswith("|") and "Цель" in lines[n] and "не достигнута" in lines[n])
    assert old in lines[k]
    lines[k] = lines[k].replace(old, new, 1)
    bad = r11chk.check_line(r11chk.sections("\n".join(lines)))
    assert bad and any("примечани" in b for b in bad)
