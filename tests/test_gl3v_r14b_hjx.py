"""R14, лист Л2б (Ж-332), раскладка (142): везде, где гибрид стоит рядом с HAR-J, основная строка «HAR-J» — сильнейшая (точная) версия, рекомендованная (простая) — отдельной строкой «HAR-J (простая)» на h1, h5.
Мутант «гибрид рядом с простой HAR-J без точной» ловится охраной `tab3.chk` (до записи) и связью рисунков с таблицами `fig4.tie`."""
import csv
import json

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


def _manifest_has_simple(h: int) -> bool:
    """Оракул раскладки, независимый от кода построения: в манифесте FIX_h<h>.json у HAR-J есть версия роли simple (h22 — нет, (144)(а))."""
    d = json.loads((spec.DOCS / "FIX" / f"FIX_h{h}.json").read_text(encoding="utf-8"))
    return any(v["model"] == "HAR-J" and v.get("role") == "simple" for v in d["versions"])


def _t35_layout_problems(rows: list, inp) -> list:
    """Таблица 3.5 по горизонтам: основная строка HAR-J — точная (T2019, exact); строка простой — на h1, h5 (число T2019, rec), на h22 её нет вовсе."""
    bad = []
    for h in spec.HS:
        col = f"H = {h}"
        ex = inp.t2019("HAR-J", h, ("exact", "both"))
        main = [r for r in rows if r["строка"] == "HAR-J" and r["столбец"] == col]
        simple = [r for r in rows if r["строка"] == spec.HJS and r["столбец"] == col]
        if len(main) != 1 or main[0]["итоговый"] != num(ex["qlike_m17"]) or main[0]["исправленный"] != main[0]["итоговый"]:
            bad.append(f"h{h}: основная строка не точная")
        if not _manifest_has_simple(h):
            bad += [f"h{h}: строка простой там, где роли simple нет"] if simple else []
        else:
            rec = inp.t2019("HAR-J", h, ("rec", "both"))
            if len(simple) != 1 or simple[0]["итоговый"] != num(rec["qlike_m17"]):
                bad.append(f"h{h}: строка простой не совпадает с рядом рекомендованной версии")
    return bad


def test_t35_harj_row_is_exact_and_simple_is_separate_on_h1_h5_only(inp, res):
    """(144)(а): на h1, h5 — точная основная строка и отдельная простая; на h22 простой версии нет (в манифесте роли simple нет) — строки простой нет, основная — точная."""
    assert [h for h in spec.HS if _manifest_has_simple(h)] == [1, 5]
    rows = tabs.t35(inp, res)
    assert chk.beside_exact_35(rows, inp) == []
    assert _t35_layout_problems(rows, inp) == []
    assert [r["столбец"] for r in rows if r["строка"] == spec.HJS] == ["H = 1", "H = 5"]
    for h in (1, 5):  # проверка различает версии: числа точной и простой разные
        assert num(inp.t2019("HAR-J", h, ("exact", "both"))["qlike_m17"]) != num(inp.t2019("HAR-J", h, ("rec", "both"))["qlike_m17"])
    first = [r for r in rows if r["строка"] == "первое место"]
    assert len(first) == 3


def test_mutation_t35_simple_row_on_h22_is_caught(inp, res, monkeypatch):
    """Мутант: на h22 рекомендованная версия помечена другим рядом — `t35` строит строку «HAR-J (простая)» с числом на h22. Ловят оракул теста и охрана `chk`."""
    real = tabs.t19v

    def fake(i, m, h):
        ex, rc = real(i, m, h)
        return (ex, dict(rc, series_id="MUT.NOT.THE.SAME")) if m == "HAR-J" and h == 22 else (ex, rc)

    monkeypatch.setattr(tabs, "t19v", fake)
    rows = tabs.t35(inp, res)
    assert any(r["строка"] == spec.HJS and r["столбец"] == "H = 22" for r in rows)  # мутант действительно строит строку
    assert any("там, где роли simple нет" in b for b in _t35_layout_problems(rows, inp))
    assert any("нет роли simple" in b for b in chk.beside_exact_35(rows, inp))


def test_mutation_t35_simple_row_lost_on_h1_is_caught(inp, res):
    rows = [r for r in tabs.t35(inp, res) if not (r["строка"] == spec.HJS and r["столбец"] == "H = 1")]
    assert any("h1: строка простой" in b for b in _t35_layout_problems(rows, inp))
    assert any("нет отдельной строки простой" in b for b in chk.beside_exact_35(rows, inp))


def test_mutation_t35_exact_number_under_simple_label_is_caught(inp, res):
    """Мутант: под подписью простой на h1 стоит число точной."""
    rows = [dict(r, **{"итоговый": next(x for x in tabs.t35(inp, res) if x["строка"] == "HAR-J" and x["столбец"] == "H = 1")["итоговый"]})
            if (r["строка"] == spec.HJS and r["столбец"] == "H = 1") else r for r in tabs.t35(inp, res)]
    assert any("h1: строка простой не совпадает" in b for b in _t35_layout_problems(rows, inp))
    assert any("число простой HAR-J не совпадает" in b for b in chk.beside_exact_35(rows, inp))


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
    assert (spec.HJS, "H = 5") in r35 and (spec.HJS, "H = 22") not in r35 and ("HAR-J", "H = 22") in r35  # (144)(а): на h22 простой строки в 3.5 нет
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


def _f4(x) -> str:
    return f"{float(x):.4f}".replace(".", ",")


def _cells(text: str, prefix: str) -> list:
    got = [ln for ln in text.splitlines() if ln.startswith(prefix)]
    assert len(got) == 1, prefix
    return [c.strip() for c in got[0].strip().strip("|").split("|")]


def _slide(n: int) -> str:
    return (spec.DOCS / "PRES" / f"SLAJD_{n}.md").read_text(encoding="utf-8")


def _problems7(text: str, snap, res, inp) -> list:
    """Основная строка HAR-J слайда 7 — точная: график (число роли exact на тесте 2019), таблица 3.6 (итог на общих ключах), статус (id и число манифеста)."""
    bad = []
    g = _cells(text, "| HAR-J (точная) |")
    for h, col in zip(spec.HS, (2, 4, 6)):
        want = _f4(inp.t2019("HAR-J", h, ("exact", "both"))["qlike_m17"])
        if g[col] != want:
            bad.append(f"график h{h}: {g[col]} ≠ {want}")
    for h in spec.HS:
        t = _cells(text, f"| HAR-J (точная) h{h} |")
        if t[3] != _f4(res[h]["hjx"]["row"]["qlike_m17"]):
            bad.append(f"таблица 3.6 h{h}: {t[3]}")
        ex = S.exact(snap, "HAR-J", h)
        s = _cells(text, f"| HAR-J h{h} |")
        lab = f"`{ex['series_id']}, {ex['kl'].replace('KL', 'КЛ')}`"
        if (s[1], s[2], s[3], s[4]) != (_f4(ex["m17_full_cal"]), lab, _f4(ex["m17_full_cal"]), lab):
            bad.append(f"статус h{h}: {s[1:5]}")
    return bad


def _problems25(text: str, res) -> list:
    """Слайд 25, QLIKE: «HAR-J (точная)» несёт итог точной версии, «(простая)» — рекомендованной (h1, h5), на h22 простой нет."""
    main, simple = _cells(text, "| QLIKE | HAR-J (точная) |"), _cells(text, "| QLIKE | HAR-J (простая) |")
    bad = [f"h{h}: {main[c]}" for h, c in zip(spec.HS, (3, 5, 7)) if main[c] != _f4(res[h]["hjx"]["row"]["qlike_m17"])]
    bad += [f"простая h{h}: {simple[c]}" for h, c in zip((1, 5), (3, 5)) if simple[c] != _f4(res[h]["rows"]["HAR-J"]["qlike_m17"])]
    return bad + ([] if simple[7] == "—" else ["простая на h22"])


def test_slides_7_and_25_main_harj_row_is_exact_and_differs_from_simple(inp, res):
    snap = S.read()
    for h in (1, 5):  # проверка различает версии: числа точной и простой разные
        assert res[h]["hjx"]["row"]["qlike_m17"] != res[h]["rows"]["HAR-J"]["qlike_m17"]
        assert S.exact(snap, "HAR-J", h)["m17_full_cal"] != inp.t2019("HAR-J", h, ("rec", "both"))["qlike_m17"]
    assert _problems7(_slide(7), snap, res, inp) == []
    assert _problems25(_slide(25), res) == []


def _swap(text: str, prefix: str, pairs: list) -> str:
    """Мутант: в строках с префиксом числа точной заменены числами простой."""
    out = []
    for ln in text.splitlines():
        if ln.startswith(prefix):
            for a, b in pairs:
                ln = ln.replace(a, b)
        out.append(ln)
    return "\n".join(out)


def test_mutation_slide7_main_row_is_simple_is_caught(inp, res):
    snap = S.read()
    text = _slide(7)
    ex = {h: S.exact(snap, "HAR-J", h) for h in spec.HS}
    rec = {h: inp.t2019("HAR-J", h, ("rec", "both")) for h in (1, 5)}
    g = [(_f4(inp.t2019("HAR-J", h, ("exact", "both"))["qlike_m17"]), _f4(rec[h]["qlike_m17"])) for h in (1, 5)]
    t = [(_f4(res[h]["hjx"]["row"]["qlike_m17"]), _f4(res[h]["rows"]["HAR-J"]["qlike_m17"])) for h in (1, 5)]
    muts = {
        "график": _swap(text, "| HAR-J (точная) |", g),
        "таблица 3.6": _swap(text, "| HAR-J (точная) h", t),
        "статус": _swap(text, "| HAR-J h", [(f"`{ex[h]['series_id']}, КЛ1`", f"`{'UPR11.HJ1.R9' if h == 1 else 'UPR11.HJ5.S1'}, КЛ0`") for h in (1, 5)]
                        + [(_f4(ex[h]["m17_full_cal"]), _f4(rec[h]["qlike_m17"])) for h in (1, 5)]),
    }
    for name, m in muts.items():
        assert m != text, name  # мутант действительно меняет текст
        assert _problems7(m, snap, res, inp), name


def test_mutation_slide25_main_row_is_simple_is_caught(res):
    text = _slide(25)
    pairs = [(_f4(res[h]["hjx"]["row"]["qlike_m17"]), _f4(res[h]["rows"]["HAR-J"]["qlike_m17"])) for h in (1, 5)]
    mut = _swap(text, "| QLIKE | HAR-J (точная) |", pairs)
    assert mut != text and _problems25(mut, res)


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
