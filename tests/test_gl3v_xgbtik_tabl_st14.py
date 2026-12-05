"""tabl: описание ступеней круга 6 (T12_18gp12 · T2c30) — опора (1, ln d0, ln w0, ln m0, sn0, v0), пол, границы v0, входы деревьев (12 отобранных + w0 + m0, у якоря 2017 — 23 + 2),
таблица «сколько якорей из 9 отобран каждый признак», форма exp(ŷ + c·s²). Синтетика: набор признаков каждого (h, якорь) задан формулой, счёт в тесте — свой Counter.

Красный до правки: `tabl_baza` не знал ступеней st14 (ValueError «состав опоры … не описан»). Мутанты (копии пакета): счёт без якоря 2017; флаг отбора перевёрнут; проверка длины набора
выключена; проверка добавки w0, m0 выключена; общий набор бумаг не проверяется; опора без v0; пометка о границах v0 выпала; описание отбора выключено — все пойманы.
"""
from __future__ import annotations

from collections import Counter

import pytest
import test_gl3v_xgbtik_helpers as HH
import test_gl3v_xgbtik_tabl_helpers as H
from test_gl3v_xgbtik_tabl_helpers import world  # noqa: F401  (фикстура)

from models_v2.gl3v.xgbtik import consts, tabl_run
from models_v2.gl3v.xgbtik.consts import OWN_NAMES

STAGE, FORMA = "T12_18gp12", "T2c30"
FORMS30 = {FORMA: (0.3, "s2_tr")}
BASE = (-2.0, 0.3, 0.2, 0.1, 0.05, 0.7)
EXTRA = ["w0", "m0"]
K = 12
NAME = f"TABL_GIPERPARAMETRY_TIK__{STAGE}_{FORMA}"
SECTION = "## Какие признаки деревьев отобраны по якорям"


def sel_of(h: int, y: int) -> list:
    """Известный набор: якорь 2017 — все 23; иначе 12 подряд идущих (в порядке OWN_NAMES), начало зависит от h и года."""
    if y == consts.ANCHORS[0]:
        return list(OWN_NAMES)
    k = (consts.HORIZONS.index(h) * 7 + y - consts.ANCHORS[0]) % K
    return list(OWN_NAMES[k:k + K])


def edit_ok(m: dict) -> None:
    d = 0.01 * H.TICKERS.index(m["ticker"]) + 0.001 * (m["year"] - consts.ANCHORS[0])
    cols = sel_of(m["h"], m["year"]) + EXTRA
    m.update(var="gp", har_final=[b + d for b in BASE], floor_final=0.001, floor_tune=0.001, v0_bounds_final=[-2.0, 2.0], v0_bounds_tune=[-1.0, 1.0],
             cols=cols, n_features=len(cols))


def edit_with(fn):
    def edit(m: dict) -> None:
        edit_ok(m)
        fn(m)
    return edit


def built(w, m, tmp, edit=edit_ok, sub="c"):
    H.write_cells(tmp / sub, stage=STAGE, edit=edit)
    return H.build(w, mod=m, root=tmp / sub, stage=STAGE, forma=FORMA, forms=FORMS30)


def count_rows(md: str) -> dict:
    sec = md.split(SECTION)[1].split("\n## ")[0]
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in sec.splitlines() if ln.startswith("| `")]
    return {r[0].strip("`"): [int(x) for x in r[1:]] for r in rows}


def known_counts() -> dict:
    """{признак: [h1, h5, h22, всего]}: сколько якорей из девяти с этим признаком (на первом якоре — все)."""
    per_h = {n: [sum(n in sel_of(h, y) for y in consts.ANCHORS) for h in consts.HORIZONS] for n in OWN_NAMES}
    return {n: v + [sum(v)] for n, v in per_h.items()}


BAD = [("two_sets", lambda m: m.update(cols=list(reversed(m["cols"][:-2])) + EXTRA) if m["ticker"] == H.TICKERS[0] and m["year"] > 2017 else None, "разных наборов"),
       ("eleven", lambda m: m.update(cols=m["cols"][1:], n_features=len(m["cols"]) - 1) if m["year"] == 2020 and m["h"] == 5 else None, "по правилу"),
       ("first_anchor_not_all", lambda m: m.update(cols=m["cols"][:K] + EXTRA, n_features=K + 2) if m["year"] == 2017 else None, "по правилу"),
       ("extra_not_last", lambda m: m.update(cols=EXTRA + m["cols"][:-2]) if m["year"] == 2021 else None, "добавка деревьев"),
       ("foreign_input", lambda m: m.update(cols=["nope"] + m["cols"][1:]) if m["year"] == 2019 and m["h"] == 1 else None, "чужие или повторы"),
       ("n_features_lies", lambda m: m.update(n_features=m["n_features"] + 1) if m["year"] == 2022 else None, "n_features"),
       ("var_mismatch", lambda m: m.update(var="g"), "в мете вариант")]


def scenario(w, m, tmp):
    f = built(w, m, tmp)
    md, csv_text, koef = f[NAME + ".md"], f[NAME + ".csv"], f[f"KOEF_OPORY_TIK__{STAGE}_{FORMA}.csv"]
    assert "МНК ln RV_{t+h} на константу и ln d0 (RV дня t), ln w0" in md and "v0 (ln volume дня t − ln среднего volume дней t−21…t" in md
    assert "| h | якорь | бумаг | строк обучения (среднее) | const | ln d0 | ln w0 | ln m0 | sn0 | v0 |" in md
    assert "ограничены снизу 1-м процентилем RV обучающих строк модели" in md
    assert "v0 строк валидации и прогноза ограничен [min, max] значений v0 обучающих строк" in md
    assert "форма `T2c30`: exp(ŷ + 0.3·s²)" in md and "начальное приближение бустинга | линейная HAR своей бумаги" in md
    assert "| входы деревьев | 14: 12 собственных признаков из 23, отобранных по якорю и горизонту" in md and "у якоря 2017 — все 23 + w0 + m0 (25)" in md
    assert "Правило отбора" in md and "total_gain" in md and "моделей `T6_5a` якоря Y−1" in md and "берутся все 23" in md
    assert count_rows(md) == known_counts()
    rows = H.rows_of(f[f"OTBOR_PRIZNAKOV_TIK__{STAGE}_{FORMA}.csv"])
    assert len(rows) == 3 * 9 * len(OWN_NAMES)
    for r in rows:
        assert int(r["отобран (1 — да)"]) == int(r["признак"] in sel_of(int(r["h"]), int(r["якорь"])))
    assert {(r["h"], r["якорь"]): sum(int(x["отобран (1 — да)"]) for x in rows if (x["h"], x["якорь"]) == (r["h"], r["якорь"])) for r in rows}[("5", "2020")] == K
    assert "число входов деревьев" in csv_text and "14: 12 собственных" in csv_text
    got = {r["коэффициент"] for r in H.rows_of(koef)}
    assert got == {"const", "ln d0", "ln w0", "ln m0", "sn0", "v0", "n_train"}
    for name, edit, msg in BAD:
        try:
            built(w, m, tmp, edit_with(edit), sub=f"bad_{name}")
        except ValueError as e:
            assert msg in str(e), (name, str(e))
        else:
            raise AssertionError(f"{name}: ValueError не было")  # не pytest.fail: `killed` ловит только Exception


def test_known_answer_and_refusals(world, tmp_path):  # noqa: F811
    scenario(world, tabl_run, tmp_path)


def test_order_of_rows_is_by_total_then_by_list(world, tmp_path):  # noqa: F811
    md = built(world, tabl_run, tmp_path)[NAME + ".md"]
    got = list(count_rows(md))
    tot = {n: v[-1] for n, v in known_counts().items()}
    assert got == sorted(OWN_NAMES, key=lambda n: (-tot[n], OWN_NAMES.index(n)))
    assert Counter(got) == Counter(OWN_NAMES)  # каждый признак ровно один раз


def test_stage_without_selection_lists_names(world, tmp_path):  # noqa: F811
    stage = "T12_18gp"
    H.write_cells(tmp_path / "c", stage=stage, edit=lambda m: edit_ok(m) or m.update(cols=list(OWN_NAMES) + EXTRA, n_features=len(OWN_NAMES) + 2))
    f = H.build(world, root=tmp_path / "c", stage=stage, forma=FORMA, forms=FORMS30)
    md = f[f"TABL_GIPERPARAMETRY_TIK__{stage}_{FORMA}.md"]
    assert "25: собственные признаки бумаги (23) + w0 + m0" in md and SECTION not in md
    assert not any(n.startswith("OTBOR_PRIZNAKOV") for n in f)


def mutant_case(name):
    return {"count_without_first": ("tabl_otbor.py", "for y in anchors) for h in horizons}", "for y in anchors[1:]) for h in horizons}"),
            "flag_inverted": ("tabl_otbor.py", 'int(name in o["sel"][(h, y)])', 'int(name not in o["sel"][(h, y)])'),
            "length_unchecked": ("tabl_otbor.py", "if len(own) != want:", "if False:"),
            "extra_unchecked": ("tabl_otbor.py", "if tail != extra:", "if False:"),
            "tickers_unchecked": ("tabl_otbor.py", "if len(sets) != 1:", "if False:"),
            "first_anchor_rule": ("tabl_otbor.py", "want = len(OWN_NAMES) if y == FIRST else K_SEL", "want = K_SEL"),
            "no_v0": ("tabl_baza.py", "out = [LABEL12[x] for x in BASE14]", "out = [LABEL12[x] for x in BASE14[:-1]]"),
            "no_bounds_note": ("tabl_baza.py", 'if meta.get("v0_bounds_final") is not None:', "if False:"),
            "no_selection": ("tabl_model.py", "if tabl_otbor.applies(stage) else None", "if False else None"),
            "var_unchecked": ("tabl_baza.py", 'if meta.get("var") != ST14[stage]["var"]:', "if False:")}[name]


@pytest.mark.parametrize("name", ["count_without_first", "flag_inverted", "length_unchecked", "extra_unchecked", "tickers_unchecked", "first_anchor_rule", "no_v0",
                                  "no_bounds_note", "no_selection", "var_unchecked"])
def test_mutant_is_caught(world, tmp_path, name):  # noqa: F811
    scenario(world, tabl_run, tmp_path / "ok")
    fname, old, new = mutant_case(name)
    pkg = HH.mutant(tmp_path / "m", fname, old, new)
    assert H.killed(scenario, world, HH.mod(pkg, "tabl_run"), tmp_path / "mut")
