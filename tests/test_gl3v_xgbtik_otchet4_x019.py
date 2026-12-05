"""xgbtik, начало OTCHET_TIK.md по блоку X-019: узкие таблицы (строка не шире 60 знаков), шесть чисел «цель | было | стало | откл.», общая модель, счётчик попыток и просмотров,
остановка B = 0, запас до цели. Известный ответ — числа записаны здесь руками (цели и факты X-019), отклонения посчитаны независимо; сквозная проверка — на синтетической сводке
с брутфорсом `test_gl3v_xgbtik_otchet_helpers`. Красный до правки: функций `otchet_x019` не было, в отчёте была широкая таблица и не было шести чисел «было / стало».
Мутанты (копии пакета): отклонение к цели наоборот; окна full и 2019 перепутаны; проверка ширины убрана; версия «было» подменена; остановка «B почти ноль»; запас со знаком наоборот.
"""
from __future__ import annotations

import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_otchet2_svodka as S2
import test_gl3v_xgbtik_otchet_helpers as O
from test_gl3v_xgbtik_otchet3_krugi import cells, md_of, opened, sect  # noqa: F401  (фикстура cells)

from models_v2.gl3v.xgbtik import otchet_odnost as OD, otchet_x019 as X
from models_v2.gl3v.xgbtik.otchet_vybor import Cand

HS = (1, 5, 22)
T = {("full", 1): 0.390, ("full", 5): 0.930, ("full", 22): 1.100, ("test2019", 1): 0.270, ("test2019", 5): 0.385, ("test2019", 22): 0.459}
NOW = {("full", 1): 0.3808, ("test2019", 1): 0.26984, ("full", 5): 0.7205, ("test2019", 5): 0.3741, ("full", 22): 0.9463, ("test2019", 22): 0.4555}
WAS = {("full", 1): 0.3919, ("test2019", 1): 0.2724, ("full", 5): 0.7249, ("test2019", 5): 0.3870, ("full", 22): 0.9476, ("test2019", 22): 0.4535}
DECOY = {k: v * 1.5 for k, v in WAS.items()}
ORDER = [("full", 1), ("test2019", 1), ("full", 5), ("test2019", 5), ("full", 22), ("test2019", 22)]
LABEL = {"full": "full", "test2019": "2019"}
CNT = {"popytki": 526, "prosm": 5301}


def pic(fact, stupen="T12_18gp12", forma="T2c30"):
    rows = [{"h": h, "stupen": stupen, "forma": forma, "ff": fact[("full", h)], "f9": fact[("test2019", h)]} for h in HS]
    return {"rows": rows, "B": OD.mera(OD.vklady(fact, T))}


def cand(key, fact):
    return Cand(key, 14, {h: 0.3 for h in HS}, fact)


def pcs(x, t):
    return f"{(x / t - 1) * 100:+.2f}".replace(".", ",") + " %"


def f4(x, nd=4):
    return f"{x:.{nd}f}".replace(".", ",")


def cs_of(*extra):
    return [cand(("T12_17o", "T2p"), WAS), *extra]


def table_cells(lines):
    return [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]


def six(mod, now=NOW, cs=None):
    return table_cells(mod.six_table(pic(now), cs_of(cand(("Z", "exp"), DECOY)) if cs is None else cs, T))


def want_six(now=NOW, was=WAS):
    return [[f"h{h} {LABEL[w]}", f4(T[(w, h)], 3), f4(was[(w, h)]), f4(now[(w, h)]), pcs(now[(w, h)], T[(w, h)])] for w, h in ORDER]


def test_six_numbers_known_answer_and_width():
    assert six(X) == want_six()
    lines = X.six_table(pic(NOW), cs_of(), T)
    assert lines[0] == "| число | цель | было | стало | откл. |" and max(map(len, lines)) <= 60
    assert "| h1 2019 | 0,270 | 0,2724 | 0,2698 | -0,06 % |" in lines  # слова владельца: h1 тест 2019 было 0,2724, цель 0,270


def test_was_comes_from_the_x019_pair_and_missing_pair_is_marked():
    assert [r[2] for r in six(X)] == [f4(WAS[k]) for k in ORDER]  # не из «чужой» пары DECOY
    assert [r[2] for r in six(X, cs=[cand(("Z", "exp"), DECOY)])] == [X.NO] * 6


def test_too_wide_row_is_refused():
    with pytest.raises(ValueError, match="шире 60"):
        X.table(["a", "b"], [["x" * 30, "y" * 30]])
    assert X.table(["a", "b"], [["x" * 20, "y" * 20]])[2] == "| " + "x" * 20 + " | " + "y" * 20 + " |"


def test_head_lines_tables_counts_and_stop_flag():
    g = pic({k: v * 1.05 for k, v in T.items()}, "UPR8.XG1.I120", "основное окно")
    L = X.head_lines({"A": pic(NOW), "obshchaya_osn": g}, cs_of(), T, CNT)
    text = "\n".join(L)
    assert "Правило X-019" in text and "B = 0" in text and "**Остановка по X-019: достигнута**" in text and "B = 0,00 %; было T12_17o · T2p: B = 0,89 %" in text  # 0,2724 / 0,270 − 1
    assert all(len(ln) <= 60 for ln in L if ln.startswith("|"))
    assert "| попыток / повторных просмотров full | 526 / 5301 |" in L
    assert f"| h5 2019 | 0,385 | {f4(T[('test2019', 5)] * 1.05)} | +5,00 % |" in L and "B = 5,00 %" in text  # общая модель: факт 1,05·цель
    assert sum(ln.startswith("| число |") for ln in L) == 2  # две таблицы: шесть чисел и общая модель


def test_stop_is_not_reached_while_any_number_is_worse_than_target():
    worse = {**NOW, ("test2019", 1): 0.2701}  # на 0,04 % хуже цели 0,270
    text = "\n".join(X.head_lines({"A": pic(worse)}, cs_of(), T, CNT))
    assert "**Остановка по X-019: не достигнута**" in text and "B = 0,04 %" in text
    assert "общая модель по всем бумагам: " + X.NO in text


def test_margin_line_known_answer():
    s = X.margin_line(pic(NOW), T)
    assert "Запас по h1 на 2019 до цели: +0,06 % (М17 2019 0,2698 при цели 0,2700) — мал: меньше 1,00 %" in s and "наименьший запас среди шести чисел — h1 2019: +0,06 %" in s
    big = X.margin_line(pic({k: v * 0.9 for k, v in T.items()}), T)
    assert "+10,00 %" in big and "не мал" in big
    assert "цель не достигнута" in X.margin_line(pic({**NOW, ("test2019", 1): 0.28}), T)
    assert X.NO in X.margin_line(None, T)


def scenario(mod, x_mod=None):
    """Сценарий на известных числах: шесть строк, остановка (B = 0,04 % — не достигнута), запас — те же утверждения, что выше, для любого пакета."""
    x = x_mod or mod
    assert six(x) == want_six()
    L = "\n".join(x.head_lines({"A": pic({**NOW, ("test2019", 1): 0.2701})}, cs_of(), T, CNT))
    assert "**Остановка по X-019: не достигнута**" in L
    assert "+0,06 % (М17 2019 0,2698 при цели 0,2700)" in x.margin_line(pic(NOW), T)
    try:
        x.table(["a"], [["z" * 70]])
    except ValueError:
        return
    raise AssertionError("узкая таблица не отказала на строке шире 60")  # не pytest.fail: `killed` ловит только Exception


CASES = [("deviation_upside_down", "pct(otkl(fact, T[(w, h)]))", "pct(otkl(T[(w, h)], fact))"),
         ("windows_swapped", 'by_h[h]["ff" if w == "full" else "f9"]', 'by_h[h]["f9" if w == "full" else "ff"]'),
         ("width_unchecked", "    if wide:", "    if False:"),
         ("was_pair_replaced", 'BYLO = ("T12_17o", "T2p")', 'BYLO = ("T12_17o", "T2a")'),
         ("stop_almost_zero", 'stop = O.r12(a["B"]) == 0', 'stop = O.r12(a["B"]) < 0.001'),
         ("room_sign_flipped", "room = {k: -otkl(v, T[k])", "room = {k: otkl(v, T[k])")]


def test_scenario_passes_on_real_package():
    scenario(X)


@pytest.mark.parametrize("name,old,new", CASES, ids=[c[0] for c in CASES])
def test_mutant_is_caught(tmp_path, name, old, new):
    pkg = H.mutant(tmp_path, "otchet_x019.py", old, new)
    with pytest.raises(AssertionError):
        scenario(None, H.mod(pkg, "otchet_x019"))


def narrow_lines(md: str, number: int) -> list:
    return [ln for ln in sect(md, number).splitlines() if ln.startswith("|")]


def test_report_end_to_end_narrow_and_known_numbers(tmp_path, cells, monkeypatch):  # noqa: F811
    """Сводка на синтетике: разделы 1 и 2 — только узкие таблицы; шесть чисел картины А — брутфорс; «было» — пара из `BYLO`."""
    monkeypatch.setattr(X, "BYLO", ("T1", "exp"))
    ctx, Tg = opened(tmp_path, cells, [("T1", 1), ("T3a", 2)])
    md = md_of(ctx)
    assert all(len(ln) <= X.WIDTH for number in (1, 2) for ln in narrow_lines(md, number))
    a = S2.expected_picks(Tg)[0]
    sec1 = sect(md, 1).splitlines()
    i = sec1.index("| число | цель | было | стало | откл. |")
    tbl = [ln for ln in sec1[i + 2:i + 8]]  # шесть строк сразу под заголовком
    assert all(ln.startswith("| h") for ln in tbl) and not sec1[i + 8].startswith("| h")
    got = {r[0]: r for r in table_cells(["", ""] + tbl)}
    for h in HS:
        for w in ("full", "test2019"):
            r = got[f"h{h} {LABEL[w]}"]
            was, now = S2.measured(Tg, "T1", "exp", h, w), S2.measured(Tg, *a, h, w)
            assert r[1:] == [f4(Tg[(w, h)], 3), f4(was), f4(now), pcs(now, Tg[(w, h)])], (h, w)
    assert md.index("| число | цель | было | стало | откл. |") < md.index("## 2. Ход по кругам")
    assert "попыток / повторных просмотров full | 6 / 6 |" in md and f"версия {a[0]} · {a[1]}" in md
    assert "Запас по h1 на 2019 до цели:" in sect(md, 3)
    assert len((ctx.doc / "svodka/KRUGI.csv").read_text(encoding="utf-8").splitlines()) == 3  # заголовок и два круга
