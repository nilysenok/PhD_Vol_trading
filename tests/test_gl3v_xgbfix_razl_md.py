"""Лист Р, правки по замечаниям проверки: деревья по уникальным моделям, шаг 0 → 1 на одном зерне, разброс зёрен, пометка КЛ1, ссылки на код — из файлов разложения.

Числа сверяются независимо от генератора: М17 узлов — с записанными значениями прежней сборки (регресс «М17 не менялись»), пороги разброса — пересчёт из `RAZL_ZERNA.csv`.
"""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.xgbfix import razl_core as C, razl_doc as DOC, razl_run as RUN, tabl28_run as TR

ROOT = RUN.OUT.parents[3]
GOLD_RAW = [0.9187, 0.8094, 0.7624, 0.7492, 0.7495, 0.7450, 0.7430]  # М17 full, общие строки, без КЛ — как до правки (VERIFY_RAZL.md, разд. 1)
GOLD_KL1 = [0.7552, 0.6966, 0.6321, 0.6239, 0.6258, 0.6230, 0.6228]


def md() -> str:
    return (RUN.OUT / RUN.MD).read_text(encoding="utf-8")


def test_m17_nodes_unchanged_against_recorded_values_and_trees_unique():
    m = pd.read_csv(RUN.OUT / "RAZL_M17.csv")
    f = m[m["окно"] == "full"]
    for var, gold in (("без КЛ", GOLD_RAW), ("КЛ1", GOLD_KL1)):
        got = [round(float(f[(f["узел"] == i) & (f["вариант"] == var)]["М17 общие"].iloc[0]), 4) for i in range(7)]
        assert got == gold, var
    u = pd.read_csv(RUN.OUT / "RAZL_UZLY.csv", dtype=str).set_index("узел")
    for i in ("6", "7"):
        assert u.loc[i, "деревья"].startswith("180,1 (101–200) по 27 моделям") and "листьев 360" in u.loc[i, "деревья"]
    assert u.loc["4", "деревья"].startswith("183,6") and u.loc["5", "деревья"].startswith("182,7")  # узлы 4–5 не менялись
    t = pd.read_csv(TR.OUT / TR.CSV, dtype=str, keep_default_na=False)
    tr = t[t["параметр"] == "число деревьев (факт по якорям)"].set_index("h")["итоговая: значение"]
    assert tr["1"].startswith("120,0 (120–120) по 27 моделям") and tr["5"].startswith("180,1 (101–200) по 27 моделям") and tr["22"].startswith("51,0 (51–51) по 15 моделям")


def test_cited_lines_exist_in_code():
    for path, line, frag in DOC.KL1_CODE_LINES:
        assert frag in (ROOT / path).read_text(encoding="utf-8").splitlines()[line - 1], (path, line)
    prep = (ROOT / "moex_volatility/results/final/code/00_prepare_data.py").read_text(encoding="utf-8").splitlines()
    assert "Compute train medians" in prep[68] and "fillna(train_medians" in prep[77]  # 69–78
    wf = (ROOT / "moex_volatility/results/final/code/walk_forward_full.py").read_text(encoding="utf-8").splitlines()
    assert "def clean_features" in wf[50] and "nan_to_num(X, nan=0, posinf=0, neginf=0)" in wf[51]  # 51–52
    assert "NaN остаются NaN" in (ROOT / "docs/otchety/gl3v/T2/C1_CARD.md").read_text(encoding="utf-8").splitlines()[92]  # :93
    ch = pd.read_csv(RUN.OUT / "RAZL_UZLY.csv", dtype=str).set_index("узел").loc["1", "что меняется против предыдущего узла"]
    assert "00_prepare_data.py:69–78" in ch and "walk_forward_full.py:51–52" in ch and "C1_CARD.md:93" in ch and "источником эффекта не является" in ch


def test_one_seed_row_step_0_to_1_in_csv_and_md():
    p = pd.read_csv(RUN.OUT / "RAZL_SPRAV.csv")
    f = p[p["окно"] == "full"].set_index("строка")
    assert round(f.loc["узел 1, одно зерно 42", "вклад шага 0 → 1"], 4) == -0.1170  # проверяющий: −0,1170 против −0,1092 на трёх зёрнах
    assert round(f.loc["узел 1, три зерна (среднее потерь, как в лестнице)", "вклад шага 0 → 1"], 4) == -0.1092
    sec = md().split("## 3а.")[1].split("## 4.")[0]
    assert "узел 1, одно зерно 42" in sec and "-0,1170" in sec and "-0,1092" in sec
    v =pd.read_csv(RUN.OUT / "RAZL_VKLAD.csv")
    a = v[(v["окно"] == "full") & v["лестница"].str.startswith("A") & (v["шаг"] == 1)].iloc[0]
    assert f.loc["узел 1, три зерна (среднее потерь, как в лестнице)", "вклад шага 0 → 1"] == pytest.approx(a["вклад ΔQLIKE"], abs=1e-12)  # справка = шаг лестницы


def test_noise_flags_recomputed_from_zerna_csv_and_words_in_md():
    z = pd.read_csv(RUN.OUT / "RAZL_ZERNA.csv")
    v = pd.read_csv(RUN.OUT / "RAZL_VKLAD.csv")
    hr ={(int(r["узел"]), r["вариант"], r["окно"]): r["полуразмах"] for _, r in z.iterrows()}

    def node_hr(node: int, lad: str, last_kl1: bool, w: str) -> float:
        var = "КЛ1" if (lad == "B" or last_kl1) else "без КЛ"
        return hr.get((min(node, 6), var, w), float("nan"))

    n_yes = 0
    for _, r in v.iterrows():
        lad = r["лестница"][0]
        a = node_hr(int(r["от узла"]), lad, lad == "A" and int(r["от узла"]) == 7, r["окно"])
        b = node_hr(int(r["к узлу"]), lad, lad == "A" and int(r["к узлу"]) == 7, r["окно"])
        thr = max((x for x in (a, b) if not pd.isna(x)), default=float("nan"))
        exp = "не оценён" if pd.isna(thr) else ("да" if abs(r["вклад ΔQLIKE"]) < thr else "нет")
        assert r["в пределах разброса зёрен"] == exp and (pd.isna(thr) or r["порог разброса зёрен"] == pytest.approx(thr)), (r["лестница"], r["окно"], r["шаг"])
        n_yes += exp == "да" and r["вклад ΔQLIKE"] != 0  # ровно нулевой вклад подписан «без изменения», не «разброс»
    assert n_yes > 0 and sum(x.endswith("| в пределах разброса зёрен |") for x in md().splitlines()) == n_yes  # каждый такой шаг подписан в md, лишних подписей нет
    fa = v[(v["окно"] == "full") & v["лестница"].str.startswith("A")].set_index("шаг")["в пределах разброса зёрен"]
    assert fa[4] == "да" and fa[5] == "нет" and fa[6] == "нет"  # шаг 3 → 4 в пределах шума зёрен; 4 → 5 и 5 → 6 — нет (раздел 2а, полуразмах узлов)


def test_node0_kl1_counterfactual_mark_and_kl_order_phrase_from_csv():
    m = pd.read_csv(RUN.OUT / "RAZL_M17.csv", keep_default_na=False)
    z = m[(m["узел"] == 0) & (m["вариант"] == "КЛ1")]
    assert len(z) == 4 and (z["примечание"] == C.COUNTERFACT).all() and (m[~((m["узел"] == 0) & (m["вариант"] == "КЛ1"))]["примечание"] == "").all()
    t = md()
    assert t.count("†") >= 8 and f"† {C.COUNTERFACT}." in t
    v = pd.read_csv(RUN.OUT / "RAZL_VKLAD.csv")
    f = v[v["окно"] == "full"]
    last = f[f["лестница"].str.startswith("A") & (f["от узла"] == 6) & (f["к узлу"] == 7)]["доля полного пути, %"].iloc[0]
    first = f[f["лестница"].str.startswith("B") & (f["от узла"] == 0) & (f["к узлу"] == 0)]["доля полного пути, %"].iloc[0]
    phrase = f"Вклад калибровки зависит от порядка ({last:.1f} % пути, если она последняя; {first:.1f} %, если первая)".replace(".", ",")
    assert t.count(phrase) == 2 and "раздельного аддитивного вклада у калибровки и смены версий нет" in t  # под обеими лестницами
    assert "для каждой даты прогноза d множитель c = exp(s²/2)" in t and "при числе закрытых пар меньше 60 c = 1" in t and "пересчёт ежедневный" in t


def test_zerna_files_check_writes_nothing_and_known_node1_seed_range():
    z = pd.read_csv(RUN.OUT / "RAZL_ZERNA.csv")
    r = z[(z["узел"] == 1) & (z["вариант"] == "без КЛ") & (z["окно"] == "full")].iloc[0]
    assert [round(r[f"М17 зерно {s}"], 4) for s in (42, 43, 44)] == [0.8016, 0.8180, 0.8086]  # VERIFY_RAZL.md, разд. 2: разброс узла 1 по зёрнам
    assert pd.isna(z[(z["узел"] == 0) & (z["окно"] == "full")]["полуразмах"]).all() and (z[z["узел"] == 0]["зёрен"] == 1).all()
