"""HARJ-CENTR, К7а: круги «соседи, без выбора» (15 и 16; `ct_vybor.BEZ_VYBORA`, карточки `K15/KARTOCHKA.md` и `K16/KARTOCHKA.md`, раздел «Правило») не называют кандидатом клетку своего круга: первая строка текстов —
«Круг N — соседи, не отбор: кандидат по правилу — <клетка кругов отбора 12–14> …»; буквальный результат правила с клетками кругов 15–16 — только справочной строкой «силы не имеет». Круги отбора 12–14 выбирают по клеткам кругов ≤ N, как раньше.
Тексты на диске равны пересборке из `STUPENI.csv` без пересчёта (счёта нет). Полное равенство по п. 4 — меньшее окно (уточнение карточки круга 14). Мутанты: без списка кругов — называет клетку круга 15; без окна в ключе — берёт первую в порядке сетки;
без проверки границы — «2,00» вместо «1,99996»."""
from __future__ import annotations

import re

import pandas as pd

from models_v2.gl3v.harj_centr import ct_sosedi as N, ct_spec as S, ct_vybor as V, ct_vyhody as VY, k7_itog as IT, k7_legenda as LG, k7_period_md as PMD, k7_versii as VS
from tests.test_gl3v_harj_centr_kit import killed_assert, load_mutant

A = "K14.L6250.J5-6.W62.U125"  # кандидат по правилу (круг отбора 14)
B = "K15.L6250.J1-5-6.W62.U125"  # сосед A (круг 15): D чуть выше, доля соседей выше — буквально правило назвало бы его
C = "K14.L6250.J5-6.W62.U150"  # сосед A вне ±3 % и без планки
SCHET = {"krugi": {}, "nachalo": {"full": 330, "t2019": 207}}
FIRST = f"Круг 15 — соседи, не отбор: кандидат по правилу — {A} (круги отбора 12–14); базовая — K11.Jl15"


def mk(rows: list) -> pd.DataFrame:
    """(id, круг, ключ, D, планка, отклонения шести чисел) → таблица кругов вида STUPENI."""
    out = []
    for cid, krug, (f, lagi, w, k), d, pl, dev in rows:
        out.append({"id": cid, "krug": krug, "forma": f, "lagi": "-".join(map(str, lagi)), "okno_mes": w, "k_up": k, "D_%": d, "D_B_%": d, "planka": pl, **dict(zip(N.DEV_COLS, dev))})
    return pd.DataFrame(out)


def circles() -> pd.DataFrame:
    return mk([(A, 14, (0.625, (5, 6), 62, 1.25), 1.40, "1", [0.5, -1.4, 0.2, 0.5, -1.4, 1.40]),
               (B, 15, (0.625, (1, 5, 6), 62, 1.25), 1.45, "1", [0.7, -0.7, -0.6, 0.7, -1.4, 1.45]),
               (C, 14, (0.625, (5, 6), 62, 1.5), 5.0, "нет", [5.0, 0.0, 0.0, 0.0, 0.0, 0.0])])


def named(text: str, cid: str) -> list:
    """Строки текста, которые называют `cid` кандидатом: «Кандидат…», «N. Кандидат…» или «Кандидат … : **cid**»."""
    return [ln for ln in text.splitlines() if re.match(r"^(\d+\. )?Кандидат", ln) and cid in ln]


def check_bez_vybora() -> None:
    df = circles()
    comp = N.computed(df)
    assert V.select(df, comp)["kand"]["id"] == B  # буквальное применение правила называет B (A: доля в ±2 % — 1 из 2; B — 1 из 1)
    for name, text in (("VYBOR", VY.vybor_md(15, df, comp, 1, [])), ("REZULTAT", VY.rezultat_md(15, df, comp, SCHET))):
        assert text.splitlines()[0] == FIRST, (name, text.splitlines()[0])
        assert not named(text, B), (name, named(text, B))
        assert "силы не имеет" in text and B in text  # буквальный результат — только справочно
    assert any(ln.startswith("4. Кандидат по правилу: **" + A) for ln in VY.vybor_md(15, df, comp, 1, []).splitlines())


def test_bez_vybora_circle_does_not_name_own_cell():
    check_bez_vybora()


def test_mutant_without_circle_list_caught():
    m = load_mutant("models_v2.gl3v.harj_centr.ct_vybor", "BEZ_VYBORA = (15, 16)", "BEZ_VYBORA = ()", "bv")
    assert m.BEZ_VYBORA == () and V.BEZ_VYBORA == (15, 16)
    old, V.BEZ_VYBORA = V.BEZ_VYBORA, ()
    try:
        assert killed_assert(check_bez_vybora)
    finally:
        V.BEZ_VYBORA = old
    check_bez_vybora()


def test_selection_circles_use_all_cells_up_to_n():
    df = circles()[lambda d: d["krug"] != 15]
    comp = N.computed(df)
    assert V.for_circle(14, df, comp)["kand"]["id"] == A and V.for_circle(14, df, comp) == V.select(df, comp)
    both = circles()
    assert V.for_circle(15, both, N.computed(both))["kand"]["id"] == A and V.for_circle(16, both, N.computed(both))["kand"]["id"] == A
    assert V.BEZ_VYBORA == (15, 16) and V.OTBOR == (12, 13, 14)


def test_circles_12_to_14_keep_candidate_line_first():
    df = circles()[lambda d: d["krug"] != 15]
    text = VY.rezultat_md(14, df, N.computed(df), SCHET)
    assert text.startswith("Кандидат: " + A) and "соседи, не отбор" not in text


def tie_rows() -> pd.DataFrame:
    z = [0.0] * 6
    return mk([("K13.L6250.J2-5.W59.U150", 13, (0.625, (2, 5), 59, 1.5), 1.70, "0", z), ("K13.L6250.J2-5.W58.U150", 13, (0.625, (2, 5), 58, 1.5), 1.70, "0", z)])


def check_tie_smaller_window() -> None:
    df = tie_rows()
    sel = V.select(df, N.computed(df))
    assert sel["kand"]["okno_mes"] == 58 and [r["okno_mes"] for r in sel["group"]] == [58, 59]
    note = " ".join(LG.tie_note(sel, N.computed(df)))
    assert "выбрана K13.L6250.J2-5.W58.U150 — окно 58 мес." in note and "окно 59 мес." in note


def test_full_tie_resolved_by_smaller_window():
    check_tie_smaller_window()


def test_mutant_window_removed_from_tie_break_caught():
    m = load_mutant("models_v2.gl3v.harj_centr.ct_vybor", 'round(group[i]["D_%"], 6), N.key_of_row(group[i])[2], i)', 'round(group[i]["D_%"], 6), i)', "okno")
    df = tie_rows()
    assert m.select(df, N.computed(df))["kand"]["okno_mes"] == 59  # мутант берёт первую в порядке таблицы
    old, V.select = V.select, m.select
    try:
        assert killed_assert(check_tie_smaller_window)
    finally:
        V.select = old
    check_tie_smaller_window()


def test_d_with_enough_digits_near_band_edge():
    assert LG.fd(1.99996, 3) == "1,99996" and LG.fd(2.0, 3) == "2,000" and LG.fd(1.4282, 3) == "1,428" and LG.fd(1.4282, 2) == "1,43"
    assert LG.fd(1.4995, 2) == "1,49950" and LG.fd(0.99999, 2) == "0,99999" and LG.fd(1.0, 2) == "1,00"


def test_mutant_edge_check_caught():
    m = load_mutant("models_v2.gl3v.harj_centr.k7_legenda", "and abs(x - t) > 1e-9 for t in EDGES", "and False for t in EDGES", "edge")
    assert m.fd(1.99996, 3) == "2,000" and m.fd(1.99996, 3) != LG.fd(1.99996, 3)


def test_cell_name_legend():
    s = LG.legend("K13.L6250.J2-5-10.W58.U150")[0]
    for part in ("L6250 — степень формы 0,625", "J2-5-10 — лаги скачка", "W58 — окно оценки 58 мес.", "U150 — множитель верхней границы фильтра 1,5"):
        assert part in s
    assert LG.legend(None) == []


def test_texts_on_disk_equal_rebuild_from_stupeni_without_recount():
    for n in (12, 13, 14, 15, 16):
        d, b = S.docs(n), VY.teksty(n, S.read_cells(n))
        assert b["STUPENI.csv"] == (d / "STUPENI.csv").read_text(encoding="utf-8")
        for name in ("VYBOR.md", "REZULTAT.md"):
            assert b[name] == (d / name).read_text(encoding="utf-8"), f"K{n}/{name}: текст на диске не равен пересборке (--krug {n} --teksty)"


def test_real_circles_15_16_texts_name_rule_candidate_first():
    for n in (15, 16):
        for name in ("VYBOR.md", "REZULTAT.md"):
            text = (S.docs(n) / name).read_text(encoding="utf-8")
            assert text.splitlines()[0] == f"Круг {n} — соседи, не отбор: кандидат по правилу — K14.L6250.J5-6-8-10-12.W62.U125 (круги отбора 12–14); базовая — K11.Jl15", (n, name)
            assert not named(text, "K15.L6250.J1-5-6-8-10-12.W62.U125") and "силы не имеет" in text, (n, name)


def test_real_circle_12_and_13_wording():
    t12 = (S.docs(12) / "REZULTAT.md").read_text(encoding="utf-8").splitlines()[0]
    assert "(= базовая K11.Jl15)" in t12 and "D = 1,99996 %" in t12
    v13 = (S.docs(13) / "VYBOR.md").read_text(encoding="utf-8")
    assert "Полное равенство по п. 4" in v13 and "окно 58 мес." in v13 and "уточнением карточки круга 14" in v13
    for n in (12, 13, 14, 15, 16):
        v = (S.docs(n) / "VYBOR.md").read_text(encoding="utf-8")
        assert "D больше наименьшей менее чем на 0,10 п.п." in v and "доля посчитанных соседей, %" in v and "посчитано" in v and "меньше наименьшей меньше" not in v


# --- PERIOD_B.md и ITOG_CENTR.md: модулем, три версии рядом ---------------------------------------------------------------------------------------------------------------------------------------
VSM = "models_v2.gl3v.harj_centr.k7_versii"


def test_rule_candidate_and_second_cell():
    assert VS.rule_candidate() == "K14.L6250.J5-6-8-10-12.W62.U125" and VS.SECOND == "K15.L6250.J1-5-6-8-10-12.W62.U125"


def check_mean9_reproduces_base(m) -> None:
    """Решение владельца (блок 11): среднее девяти годовых — для базовой K14… по её рядам и её csv (`ITOG2/`), отдельно для K11.Jl15 по её рядам и csv `SRAVN_K11/`."""
    for h in (1, 5, 22):
        fr = pd.read_parquet(VS.ITOG2 / f"ryady/HARJ_{VS.NEW_BASE}_h{h}.parquet")
        assert abs(m.mean9(fr) - VS.base()["G"][h]) < 1e-9, h
        fr = pd.read_parquet(VS.ITOG2 / f"ryady/HARJ_K11.Jl15_h{h}.parquet")
        assert abs(m.mean9(fr) - VS.prev_base()["G"][h]) < 1e-9, h
        assert abs(m.mean9(fr) - float(pd.read_csv(VS.SRAVN_K11 / "PERIOD_CHISLA.csv", comment="#").query(f"h == {h} and число == 'full'")["среднее_по_годам_9"].iloc[0])) < 1e-9, h


def test_mean_of_nine_years_equals_base_csv():
    check_mean9_reproduces_base(VS)


def test_mutant_ten_years_in_mean_caught():
    m = load_mutant(VSM, "YEARS = tuple(range(2017, 2026))", "YEARS = tuple(range(2017, 2025))", "yr")
    assert killed_assert(check_mean9_reproduces_base, m)


def test_plank_by_d_boundary_included_and_deviations_signed():
    assert VS.plank_d(2.0) == 0 and VS.plank_d(2.0 + 5e-10) == 0 and VS.plank_d(2.01) is None and VS.plank_d(1.5) == 1 and VS.plank_d(1.0) == 2 and VS.plank_d(0.3) == 2
    v = {"A": {1: 0.5 * 1.01, 5: 0.74 * 0.99, 22: 0.9}, "T": {1: 0.297, 5: 0.413, 22: 0.456}}
    d = VS.deviations(v, "A")
    assert d[("F", 1)] > 0 > d[("F", 5)] and abs(d[("F", 1)]) > 0 and VS.dist(v, "A") == max(abs(x) for x in d.values())


def test_period_numbers_equal_csv():
    """Шесть чисел периода и январь–февраль второй клетки в PERIOD_B.md равны `K15/PERIOD_B.csv` (шесть знаков) и построены по строкам csv."""
    pb = pd.read_csv(S.docs(15) / "PERIOD_B.csv").set_index("h")
    vs = dict(VS.versions())
    text = (S.DOCS / "PERIOD_B.md").read_text(encoding="utf-8")
    for h in (1, 5, 22):
        assert abs(vs["2-я"]["B"][h] - pb.loc[h, "m17_2017_03022026"]) < 1e-9 and abs(vs["2-я"]["jf"][h][3] - pb.loc[h, "m17_yanvar_fevral_2026"]) < 1e-9
        assert f"{pb.loc[h, 'm17_2017_03022026']:.6f}" in text and f"{pb.loc[h, 'm17_yanvar_fevral_2026']:.6f}" in text
    assert VS.versions()[2][1]["id"] == VS.SECOND and text == PMD.period_b_md()


def test_itog_centr_has_counters_rule_and_three_versions():
    text = (S.DOCS / "ITOG_CENTR.md").read_text(encoding="utf-8")
    assert text == IT.itog_md()
    for part in ("4650", "4527", "2916", "Правило выбора", "CENTR/K12/KARTOCHKA.md", "SOSEDI_KANDIDAT2.md", "PROVERKA_K14_K15.md", "PROVERKA_K12_K13.md", "баз.", "канд.", "2-я", "в ±2 %", "в ±3 %", "потолок"):
        assert part in text, part


def test_all_changed_tables_within_60():
    files = [S.docs(n) / x for n in (12, 13, 14, 15, 16) for x in ("VYBOR.md", "REZULTAT.md")] + [S.DOCS / "PERIOD_B.md", S.DOCS / "ITOG_CENTR.md"]
    wide = [(p.name, len(ln)) for p in files for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith("|") and len(ln) > 60]
    assert not wide, wide
