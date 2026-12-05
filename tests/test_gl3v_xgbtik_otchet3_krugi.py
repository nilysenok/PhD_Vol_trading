"""xgbtik, сводка по правилу X-013: ход по кругам, строка T0 (шесть чисел и мера), усечение полного списка пар, оговорки, заголовок «Результат».

Известный ответ — независимый брутфорс `test_gl3v_xgbtik_otchet_helpers` (потеря ячейки известна заранее). Мутанты (копия пакета): лучшая пара круга берётся по всем кругам;
T0 не попадает в строку справки; усечение списка пар убрано; фраза карточки подменена. Фразы круга сверяются с настоящей карточкой ступеней.
"""
from __future__ import annotations

import csv

import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_otchet2_svodka as S2
import test_gl3v_xgbtik_otchet_helpers as O

from models_v2.gl3v.xgbtik import otchet_krugi as K, otchet_popytki as P0, otchet_run as R0, otchet_svodka as S0, otchet_svodka_md as MD

HS, Q, DA = S2.HS, S2.Q, S2.DA
SC_T0 = {1: 1.3, 5: 1.0, 22: 0.8}
TICK_SC = {"T1": S2.SC["T1"], "T3a": S2.SC["T3a"], "T3b": lambda h: 1.0}


@pytest.fixture(scope="module")
def cells(tmp_path_factory):
    root = tmp_path_factory.mktemp("cells3")
    for s, sc in TICK_SC.items():
        O.make_stage(root, s, sc=sc)
    O.make_stage(root, "T0", sc=lambda h: SC_T0[h])
    return root


def f4(x: float) -> str:
    return f"{x:.4f}".replace(".", ",")


def pcs(x: float) -> str:
    return f"{x * 100:+.2f}".replace(".", ",")


def vk(m: float, t: float) -> float:
    return max(0.0, m / t - 1.0)


def opened(tmp_path, cells, plan):
    """plan — [(ступень, круг)] в порядке открытия; возвращает (ctx, цели)."""
    ctx, T = S2.make(P0, tmp_path, cells)
    for s, k in plan:
        R0.otkryt(ctx, [s], k, DA, log=Q)
    return ctx, T


def md_of(ctx) -> str:
    assert S0.run(ctx, log=Q) == 0
    return (ctx.doc / "OTCHET_TIK.md").read_text(encoding="utf-8")


def sect(md: str, num: int) -> str:
    return md.split(f"## {num}. ")[1].split("\n## ")[0]


def scenario_rounds(P, R, S, root, cells_dir):
    """T1 — круг 1, T3a — круг 3, T3b — круг 2 (остаток записан позже, как в реальном POPYTKI.csv). Возвращает полную таблицу «ход по кругам» — строки `svodka/KRUGI.csv`
    (с блока X-019 в отчёте узкая таблица «круг | лучшая пара | B», полная — в csv; столбцы те же, что были в md); узкая таблица сверяется с csv здесь же."""
    ctx, T = S2.make(P, root, cells_dir)
    for s, k in (("T1", 1), ("T3a", 3), ("T3b", 2)):
        R.otkryt(ctx, [s], k, DA, log=Q)
    S.run(ctx, log=Q)
    sec = sect((ctx.doc / "OTCHET_TIK.md").read_text(encoding="utf-8"), 2)
    narrow = [[c.strip() for c in ln.strip("|").split("|")] for ln in sec.splitlines() if ln.startswith("| ") and not ln.startswith("| круг")]
    with open(ctx.doc / "svodka/KRUGI.csv", newline="", encoding="utf-8") as f:
        rows = [r for i, r in enumerate(csv.reader(f, delimiter=";")) if i]
    assert [[r[0], r[3], r[10]] for r in rows] == narrow  # узкая таблица отчёта = столбцы круг, лучшая пара, B полной таблицы
    return ctx, T, rows


def test_rounds_known_answer_and_order(tmp_path, cells):
    ctx, T, rows = scenario_rounds(P0, R0, S0, tmp_path, cells)
    assert [r[0] for r in rows] == ["1", "2", "3"]  # по номеру круга, не по порядку открытия
    assert [r[2] for r in rows] == ["1–3; пар: 3", "7–9; пар: 3", "4–6; пар: 3"]
    for r, stage in zip(rows, ("T1", "T3b", "T3a")):
        forms = {f: [O.m17(O.brute(TICK_SC[stage](h), f, "full" if w == "full" else "2019")) for h in HS for w in ("full", "test2019")] for f in S2.FORMS}
        mera = {f: max(max(0.0, m / T[(w, h)] - 1.0) for (h, w), m in zip([(h, w) for h in HS for w in ("full", "test2019")], v)) for f, v in forms.items()}
        st, fo = r[3].split(" · ")
        assert st == stage and abs(mera[fo] - min(mera.values())) < 0.001  # лучшая пара круга — наименьшая B (в пределах 0,1 п. п.)
        want = [f"{pcs(m / T[(w, h)] - 1.0)} %" for m, (h, w) in zip(forms[fo], [(h, w) for h in HS for w in ("full", "test2019")])]
        assert r[4:10] == want, f"круг {r[0]}: шесть отклонений"
        assert r[10] == f"{mera[fo] * 100:.2f} %".replace(".", ",")
    cum = [float(r[12].split(" %")[0].replace(",", ".")) for r in rows]
    assert cum == sorted(cum, reverse=True)  # накопленная B не растёт: круг k видит все круги ≤ k


def test_round_best_is_not_cumulative_best(tmp_path, cells):
    ctx, T, rows = scenario_rounds(P0, R0, S0, tmp_path, cells)
    own = float(rows[2][10].split(" %")[0].replace(",", "."))  # круг 3 — T3a
    cum = float(rows[2][12].split(" %")[0].replace(",", "."))
    assert own > cum + 0.1, "условие теста: лучшая пара круга хуже накопленной"
    assert rows[2][3].startswith("T3a") and not rows[2][12].endswith("(T3a · exp)")


def test_t0_row_six_numbers_and_measure(tmp_path, cells):
    ctx, T = opened(tmp_path, cells, [("T1", 1), ("T0", 2)])
    md = md_of(ctx)
    gen = {int(r["h"]): r for r in S2.table(ctx.doc / "svodka/OBSHCHAYA.csv") if r["kartina"] == "spravka_T0"}
    assert set(gen) == set(HS) and all(r["stupen"] == "T0" and r["forma"] == "exp" for r in gen.values())
    meras = []
    for h in HS:
        ff, f9, dev = (O.m17(O.brute(SC_T0[h], "exp", w)) for w in ("full", "2019", "dev"))
        r = gen[h]
        meras.append(max(vk(ff, T[("full", h)]), vk(f9, T[("test2019", h)])))
        assert (r["M17_dev"], r["M17_full"], r["M17_2019"]) == (f4(dev), f4(ff), f4(f9))
        assert (r["otkl_full_pct"], r["otkl_2019_pct"]) == (pcs(ff / T[("full", h)] - 1), pcs(f9 / T[("test2019", h)] - 1))
        assert (r["vklad_full_pct"], r["vklad_2019_pct"], r["mera_gorizonta_pct"]) == tuple(S2.pc(x) for x in (vk(ff, T[("full", h)]), vk(f9, T[("test2019", h)]), meras[-1]))
    assert all(r["B_kartiny_pct"] == S2.pc(max(meras)) for r in gen.values())
    assert "full и 2019 не открыты" not in md and f"B = {S2.pc(max(meras))} %" in sect(md, 4)
    assert "| T0, exp (общая модель по всем бумагам в базовой спецификации; справка) | h1 | " + f4(O.m17(O.brute(SC_T0[1], "exp", "full"))) in md


def test_t0_not_opened_keeps_dev_only_row(tmp_path, cells):
    ctx, _ = opened(tmp_path, cells, [("T1", 1)])  # ячейки T0 готовы, но пары T0 нет в POPYTKI.csv
    md = md_of(ctx)
    gen = {int(r["h"]): r for r in S2.table(ctx.doc / "svodka/OBSHCHAYA.csv") if r["kartina"] == "spravka_T0"}
    assert all(r["forma"] == "exp (dev; full и 2019 не открыты)" and r["M17_full"] == "" and r["M17_dev"] == f4(O.m17(O.brute(SC_T0[h], "exp", "dev"))) for h, r in gen.items())
    assert "full и 2019 не открыты — пары нет в POPYTKI.csv" in md


def scenario_cut(P, R, S, MDm, root, cells_dir):
    """Список пар в md усечён до TOP_PAIRS (здесь 2 из 6), а VSE_PARY.csv — полный."""
    MDm.TOP_PAIRS = 2
    ctx, _ = S2.make(P, root, cells_dir)
    for s, k in (("T1", 1), ("T3a", 2)):
        R.otkryt(ctx, [s], k, DA, log=Q)
    S.run(ctx, log=Q)
    sec = sect((ctx.doc / "OTCHET_TIK.md").read_text(encoding="utf-8"), 8)
    rows = [ln for ln in sec.splitlines() if ln.startswith("| ") and not ln.startswith("| ступень")]
    assert len(rows) == 2 and "Показаны первые 2 из 6 пар" in sec and "svodka/VSE_PARY.csv" in sec
    assert len(S2.table(ctx.doc / "svodka/VSE_PARY.csv")) == 6  # csv — все пары, как раньше


def test_pairs_list_is_cut_and_csv_is_full(tmp_path, cells, monkeypatch):
    monkeypatch.setattr(MD, "TOP_PAIRS", MD.TOP_PAIRS)  # вернуть значение после сценария
    scenario_cut(P0, R0, S0, MD, tmp_path, cells)


def test_mutant_pairs_not_cut_is_caught(tmp_path, cells):
    pkg = H.mutant(tmp_path / "m", "otchet_svodka_md.py", "by_b(cs, T)[:TOP_PAIRS]:", "by_b(cs, T):")
    with pytest.raises(AssertionError):
        scenario_cut(H.mod(pkg, "otchet_popytki"), H.mod(pkg, "otchet_run"), H.mod(pkg, "otchet_svodka"), H.mod(pkg, "otchet_svodka_md"), tmp_path / "mut", cells)


def test_result_and_caveats_sections(tmp_path, cells):
    ctx, _ = opened(tmp_path, cells, [("T1", 1), ("T3a", 2)])
    md = md_of(ctx)
    assert md.startswith("# Отчёт: XGBoost по каждому тикеру (правило близости X-013)")
    res = sect(md, 1)
    assert "достигнутая планка" in res and "5 % → 3 % → 2 %" in res and "лучшая по М17 dev" in res and "все шесть чисел не хуже цели" in res
    assert "- Попыток (пар «ступень, форма», впервые открытых на full): 6; повторных просмотров full (строк `PROSMOTRY.csv`, считая запись этой сводки): 6; открытий full всего: 12." in res
    cav = sect(md, 3)
    for frag in ("выбрана по числам ворот", "Версия выбрана среди 6 попыток по числам ворот; честной половины нет", "Окно full — строгое", "IRAO, 20.01.2015: данные не правятся",
                 "с 22.06.2020 включают вечернюю сессию", "внешние — по 18:50"):
        assert frag in cav, frag


def test_phrases_are_verbatim_from_the_card():
    card = K.CARD.read_text(encoding="utf-8")
    assert [(k, f) for k, fs in K.PHRASES.items() for f in fs if f not in card] == []
    assert K.phrase(99) == K.NO_PHRASE and K.phrase(5).count(";") == len(K.PHRASES[5]) - 1


def test_spans():
    assert K.spans([6, 1, 2, 3, 10, 5]) == "1–3, 5–6, 10" and K.spans([7]) == "7" and K.spans([]) == ""


def test_phrase_mutant_is_caught(tmp_path):
    pkg = H.mutant(tmp_path, "otchet_krugi.py", '"Т17о (объём)"', '"Т17о (объём и ещё что-то)"')
    card = K.CARD.read_text(encoding="utf-8")
    assert any(f not in card for fs in H.mod(pkg, "otchet_krugi").PHRASES.values() for f in fs)  # проверка на карточке такой мутант ловит


def scenario_all(P, R, S, root, cells_dir):
    ctx, T, rows = scenario_rounds(P, R, S, root, cells_dir)
    assert rows[2][3].startswith("T3a") and not rows[2][12].endswith("(T3a · exp)")
    assert rows[2][2] == "4–6; пар: 3"


@pytest.mark.parametrize("name,fname,old,new", [
    ("best_of_round_over_all_rounds", "otchet_krugi.py", "krug.get(c.key) == k]", "krug.get(c.key, 0) <= k]"),
    ("rounds_in_open_order", "otchet_krugi.py", "for k in sorted(set(krug.values())):", "for k in list(dict.fromkeys(krug.values())):"),
])
def test_mutants_are_caught(tmp_path, cells, name, fname, old, new):
    ctx0 = tmp_path / "ok"
    ctx0.mkdir()
    scenario_all(P0, R0, S0, ctx0, cells)  # на настоящем пакете сценарий проходит
    pkg = H.mutant(tmp_path / "m", fname, old, new)
    with pytest.raises(AssertionError):
        scenario_all(H.mod(pkg, "otchet_popytki"), H.mod(pkg, "otchet_run"), H.mod(pkg, "otchet_svodka"), tmp_path / "mut", cells)
