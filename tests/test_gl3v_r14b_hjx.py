"""R14, лист Л2б (Ж-332), раскладка (142): везде, где гибрид стоит рядом с HAR-J, основная строка «HAR-J» — сильнейшая (точная) версия, рекомендованная (простая) — отдельной строкой «HAR-J (простая)» на h1, h5.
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


def test_t36_main_harj_is_exact_from_manifest_simple_only_h1_h5(inp, res):
    """(142): основная строка HAR-J таблицы 3.6 — точная версия манифеста (id и число из роли exact), простая — отдельной строкой только на h1, h5."""
    snap = S.read()
    rows = tabs_full.t36(inp, res, snap)
    for h in spec.HS:
        ex = S.exact(snap, "HAR-J", h)
        assert "exact" in ex["roles"] and res[h]["hjx"]["meta"]["series_id"] == ex["series_id"]
        main = [r for r in rows if r["строка"] == "HAR-J" and r["столбец"] == f"H = {h}"]
        simple = [r for r in rows if r["строка"] == spec.HJS and r["столбец"] == f"H = {h}"]
        assert len(main) == 1 and main[0]["исправленный"] == ex["m17_full_cal"]  # число точной — из манифеста
        assert len(simple) == (1 if h in (1, 5) else 0)  # на h22 точная и рекомендованная — одна версия
    assert chk.beside_exact_36(rows, res) == []
    # мутант: простая строка потеряна из 3.6
    assert any("нет отдельной строки простой" in b for b in chk.beside_exact_36([r for r in rows if r["строка"] != spec.HJS], res))


def test_t38_has_exact_rows_and_mutation_is_caught(inp, res, monkeypatch):
    snap = S.read()
    rows = tabs_full.t38(inp, res, snap)
    assert chk.beside_exact_38(rows, res) == []
    ex = {(r["строка"], r["столбец"]): r["итоговый"] for r in rows}
    exact = ex[("QLIKE HAR-J", "h = 1 день")]  # основная строка — точная
    simple = ex[(f"QLIKE {spec.HJS}", "h = 1 день")]
    assert exact != simple and res[1]["hjx"]["meta"]["series_id"] != res[1]["meta"]["HAR-J"]["series_id"]
    assert exact == res[1]["hjx"]["row"]["qlike_m17"] and simple == res[1]["rows"]["HAR-J"]["qlike_m17"]
    assert ("QLIKE " + spec.HJS, "h = 22 день") not in ex  # на h22 версия одна
    # мутант: основная строка — простая версия
    mut = {h: dict(res[h], hjx=dict(res[h]["hjx"], row=res[h]["rows"]["HAR-J"])) for h in spec.HS}
    bad = chk.beside_exact_38(tabs_full.t38(inp, mut, snap), res)  # таблица из подменённых данных против истинных
    assert bad and all("не точная версия" in b for b in bad)
    # мутант: простая строка потеряна
    assert any("нет отдельной строки простой" in b for b in chk.beside_exact_38([r for r in rows if spec.HJS not in r["строка"]], res))
    # без основных строк — отказ
    assert chk.beside_exact_38([r for r in rows if not r["строка"].endswith(" HAR-J")], res)


def test_written_tables_and_figures_carry_exact_harj():
    tab = spec.TAB
    r35 = {(r["строка"], r["столбец"]): r for r in csv.DictReader(open(tab / "TAB_ITOG_3.5.csv", encoding="utf-8"))}
    assert (spec.HJS, "H = 1") in r35 and r35[("HAR-J", "H = 1")]["итоговый"] == r35[("HAR-J", "H = 1")]["исправленный"]
    r38 = {(r["строка"], r["столбец"]) for r in csv.DictReader(open(tab / "TAB_ITOG_3.8.csv", encoding="utf-8"))}
    assert ("QLIKE HAR-J", "h = 22 день") in r38 and ("MAE (×10⁴) HAR-J", "h = 5 день") in r38  # основная строка — точная
    assert (f"QLIKE {spec.HJS}", "h = 1 день") in r38 and (f"MAE (×10⁴) {spec.HJS}", "h = 5 день") in r38
    assert (f"QLIKE {spec.HJS}", "h = 22 день") not in r38  # на h22 простой строки нет
    assert not any("(точная)" in s for s, _ in r38)  # одно имя: «HAR-J» — точная, «(простая)» — рекомендованная
    n63 = list(csv.DictReader(open(tab / "TAB_ITOG_3.8_63.csv", encoding="utf-8")))
    assert len(n63) == 63  # матрица 63 значений не менялась
    assert not any(spec.HJS in r["модель"] for r in n63)  # матрица 63 — отдельная раскладка: HAR-J в ней всегда рекомендованная версия
    assert all("рекомендованная" in r["версия"] for r in n63 if r["модель"] == "HAR-J")
    r36 = [(r["строка"], r["столбец"]) for r in csv.DictReader(open(tab / "TAB_ITOG_3.6.csv", encoding="utf-8"))]
    assert (spec.HJS, "H = 1") in r36 and (spec.HJS, "H = 5") in r36 and (spec.HJS, "H = 22") not in r36
    text7 = (spec.DOCS / "PRES" / "SLAJD_7.md").read_text(encoding="utf-8")
    assert spec.HJS in text7  # слайд 7: строка простой рядом с основной (h1, h5)
    assert "HAR-J" in (spec.DOCS / "PRES" / "SLAJD_25.md").read_text(encoding="utf-8")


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
