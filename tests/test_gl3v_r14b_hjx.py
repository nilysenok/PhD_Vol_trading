"""R14, лист Л2б (Ж-332): везде, где гибрид стоит рядом с HAR-J, показана сильнейшая (точная) версия HAR-J, простая — отдельной строкой.
Мутант «гибрид рядом с простой HAR-J без точной» ловится охраной `tab3.chk` (до записи) и связью рисунков с таблицами `fig4.tie`."""
import csv

import pytest

from models_v2.gl3v.fig4 import build as F4, spec as f4spec, tie
from models_v2.gl3v.fig4.src import cell
from models_v2.gl3v.tab3 import calc, chk, snap as S, spec, tabs, tabs_full
from models_v2.gl3v.tab3.readers import Inputs, num


@pytest.fixture(scope="module")
def inp():
    return Inputs()


@pytest.fixture(scope="module")
def res():
    return calc.all_h(S.read())


def test_t35_harj_row_is_exact_and_simple_is_separate(inp, res):
    rows = tabs.t35(inp, res)
    assert chk.beside_exact_35(rows, inp) == []
    for h in spec.HS:
        ex = inp.t2019("HAR-J", h, ("exact", "both"))
        main = next(r for r in rows if r["строка"] == "HAR-J" and r["столбец"] == f"H = {h}")
        simple = next(r for r in rows if r["строка"] == "HAR-J (простая)" and r["столбец"] == f"H = {h}")
        assert main["итоговый"] == num(ex["qlike_m17"]) == main["исправленный"]
        rec = inp.t2019("HAR-J", h, ("rec", "both"))
        assert simple["итоговый"] == num(rec["qlike_m17"])
    first = [r for r in rows if r["строка"] == "первое место"]
    assert len(first) == 3


def test_mutation_t35_hybrid_beside_simple_harj_is_caught(inp, res, monkeypatch):
    """Мутант: `t19v` отдаёт рекомендованную версию вместо точной — рядом с гибридом простая HAR-J."""
    real = tabs.t19v
    monkeypatch.setattr(tabs, "t19v", lambda i, m, h: (real(i, m, h)[1], real(i, m, h)[1]) if m == "HAR-J" else real(i, m, h))
    rows = tabs.t35(inp, res)
    bad = chk.beside_exact_35(rows, inp)
    assert any("не точная версия" in b for b in bad)  # у h1 и h5 точная и простая версии — разные ряды


def test_t38_has_exact_rows_and_mutation_is_caught(inp, res, monkeypatch):
    snap = S.read()
    rows = tabs_full.t38(inp, res, snap)
    assert chk.beside_exact_38(rows, res) == []
    ex = {(r["строка"], r["столбец"]): r["итоговый"] for r in rows}
    simple = ex[("QLIKE HAR-J", "h = 1 день")]
    exact = ex[("QLIKE HAR-J (точная)", "h = 1 день")]
    assert exact != simple and res[1]["hjx"]["meta"]["series_id"] != res[1]["meta"]["HAR-J"]["series_id"]
    # мутант: точная строка подменена простой версией
    mut = {h: dict(res[h], hjx=dict(res[h]["hjx"], row=res[h]["rows"]["HAR-J"])) for h in spec.HS}
    bad = chk.beside_exact_38(tabs_full.t38(inp, mut, snap), mut)
    assert bad and all("совпала с простой" in b for b in bad)
    assert chk.beside_exact_38([r for r in rows if "(точная)" not in r["строка"]], res)  # без строк точной — отказ


def test_written_tables_and_figures_carry_exact_harj():
    tab = spec.TAB
    r35 = {(r["строка"], r["столбец"]): r for r in csv.DictReader(open(tab / "TAB_ITOG_3.5.csv", encoding="utf-8"))}
    assert ("HAR-J (простая)", "H = 1") in r35 and r35[("HAR-J", "H = 1")]["итоговый"] == r35[("HAR-J", "H = 1")]["исправленный"]
    r38 = {(r["строка"], r["столбец"]) for r in csv.DictReader(open(tab / "TAB_ITOG_3.8.csv", encoding="utf-8"))}
    assert ("QLIKE HAR-J (точная)", "h = 22 день") in r38 and ("MAE (×10⁴) HAR-J (точная)", "h = 5 день") in r38
    assert len(list(csv.DictReader(open(tab / "TAB_ITOG_3.8_63.csv", encoding="utf-8")))) == 63  # матрица 63 значений не менялась: точная — отдельные строки
    for n in ("SLAJD_7.md", "SLAJD_25.md"):
        assert "HAR-J (точная)" in (spec.DOCS / "PRES" / n).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def fig_rows():
    return F4.rows_all()


def test_fig4_year_figures_harj_is_exact_and_mutation_is_caught(fig_rows):
    rows_by_fig, tabs_ = fig_rows
    assert tie.problems(f4spec.FIGS, rows_by_fig, tabs_) == []
    hj1 = [r for r in rows_by_fig["3.7"] if r["ряд"] == "HAR-J"]
    assert hj1 and all("точная" in r["версия"] for r in hj1)
    # мутант: у HAR-J рядом с гибридом взяты простые числа таблицы 3.2 диссертации (рекомендованная версия)
    mut = {k: [dict(r) for r in v] for k, v in rows_by_fig.items()}
    for r in mut["3.7"]:
        if r["ряд"] == "HAR-J":
            v = cell(tabs_["3.2"], str(r["x"]), "QLIKE H = 1", "итоговый")
            r["итоговая"] = v if v is not None else r["итоговая"]
    bad = tie.problems(f4spec.FIGS, mut, tabs_)
    assert any("3.2_HJX" in b for b in bad)
