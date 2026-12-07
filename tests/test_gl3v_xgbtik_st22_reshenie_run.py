"""xgbtik st22_otchet с файлом решения владельца (круг 7, лист Л13, блок X-025) на синтетических ячейках: VYBOR.csv и OTCHET_KRUG_7.md, отказы до записи, `--check`, мутанты.
Мир — фикстура `world` теста st22_otchet (ступени T1, T3a; формы exp, T2a). Ряд HAR-J — ряд T1·exp ×1,2 (М17 известен: ratio/1,2). Боевые файлы не читаются."""
from __future__ import annotations

import math

import pytest
import test_gl3v_xgbtik_otchet_helpers as O
from test_gl3v_xgbtik_otchet2_svodka import DA, cells as svodka_cells  # noqa: F401
from test_gl3v_xgbtik_st22_otchet import expected_choice, go, mm, otkryt, table, world  # noqa: F401
from test_gl3v_xgbtik_st9_forms import eight  # noqa: F401

from models_v2.gl3v.xgbtik import sravn_data as D, st22_report as RP, st22_reshenie as Z
from models_v2.gl3v.xgbtik.st22_stages import register_all, restored

FILES = ("STUPENI.csv", "VYBOR.csv", "OTCHET_KRUG_7.md")


def decide(ctx, body):
    (ctx.krug_dir(7) / Z.FILE).write_text("h;stupen;forma;blok\n" + body, encoding="utf-8")


def snapshot(ctx):
    pro = ctx.prosmotry.read_bytes() if ctx.prosmotry.exists() else b""
    return {n: (ctx.krug_dir(7) / n).read_bytes() for n in FILES}, ctx.popytki.read_bytes(), pro


def other_pair():
    """Допущенная пара h22, которую правило не выбрало (та же ступень, другая форма)."""
    _, st, f = expected_choice(22, ("T1", "T3a"))
    return st, next(x for x in ("exp", "T2a") if x != f)


@pytest.fixture
def opened(world, monkeypatch):
    """Круг открыт без файла решения; ряд HAR-J — ряд T1·exp ×1,2 по h5 и h22 (h1 в мире не открыт)."""
    ctx = world
    assert otkryt() == 0
    hj = {}
    with restored():
        register_all()
        for h in (5, 22):
            x = RP.series_x("T1", "exp", h, ctx.cells)
            d = x[["ticker", "date", "tp", "rv"]].copy()
            d["f"], d["step"], d["repl"] = x["f"] * 1.2, 0, False
            d["loss"] = D._loss(d["rv"], d["f"])
            hj[h] = d
    monkeypatch.setattr(RP, "load_harj", lambda h: hj.get(h))
    return ctx


def bez(sc, form):
    """М17 окна «без 2022» независимо от кода: потери строк full (цель ≤ 2025), строки с годом ДАТЫ 2022 отброшены."""
    out = []
    for k in range(len(O.TICKERS)):
        v = [O.ql(O.ratio(k, y, j, sc) * math.exp(-O.SHIFT[form])) for y in O.YEARS if y != 2022 for j in range(3) if (y + 1 if j == 2 else y) <= 2025]
        out.append(sum(v) / len(v))
    return sum(out) / len(out)


def num(s):
    return float(s.replace(",", "."))


def check_decision(ctx, pair):
    """h22 vybrana — пара решения, po_pravilu — пара правила (вторая строка), h5 прежняя; в отчёте строка «по правилу», фраза об основании."""
    _, rs, rf = expected_choice(22, ("T1", "T3a"))
    v = table(ctx.krug_dir(7) / "VYBOR.csv")
    assert [(r["h"], r["status"]) for r in v] == [("5", "vybrana"), ("22", "vybrana"), ("22", "po_pravilu")]
    assert (v[1]["stupen"], v[1]["forma"]) == pair and (v[2]["stupen"], v[2]["forma"]) == (rs, rf)
    assert v[1]["osnovanie"] == "решение владельца X-025, 06.12.2026" and v[2]["osnovanie"] == "правило X-021"
    assert num(v[1]["M17_full"]) == pytest.approx(mm(*pair, 22, "full"), abs=6e-5)
    md = (ctx.krug_dir(7) / "OTCHET_KRUG_7.md").read_text(encoding="utf-8")
    assert any(ln.startswith("| 22 по правилу | ") and "0,01234" in ln and len(ln) <= 60 for ln in md.splitlines())
    assert f"решением владельца X-025, 06.12.2026 после просмотра full, по правилу X-021 была бы `{rs} · {rf}`" in md
    return md


def check_bez(md, pair):
    """Таблица «без 2022 года»: строки h1 (пары нет), h5 и h22 — full и без 2022; числа окна — независимый расчёт."""
    lines = md.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("| h | окно"))
    assert max(len(x) for x in lines[i:i + 7]) <= 60 and lines[i + 7] == ""
    rows = [[c.strip() for c in x.strip("|").split("|")] for x in lines[i + 2:i + 7]]
    assert [r[:2] for r in rows] == [["1", "нет в POPYTKI.csv"], ["5", "full"], ["5", "без 2022"], ["22", "full"], ["22", "без 2022"]]
    assert num(rows[4][2]) == pytest.approx(bez(1.0, pair[1]), abs=6e-5) and num(rows[4][3]) == pytest.approx(bez(1.0 / 1.2, "exp"), abs=6e-5)
    assert num(rows[3][2]) == pytest.approx(mm(*pair, 22, "full"), abs=6e-5) and rows[4][2] != rows[3][2]
    _, s5, f5 = expected_choice(5, ("T1", "T3a"))  # h5 — пара правила
    assert num(rows[1][2]) == pytest.approx(mm(s5, f5, 5, "full"), abs=6e-5) and num(rows[2][2]) == pytest.approx(bez({"T1": 1.0, "T3a": 0.9}[s5], f5), abs=6e-5)


def test_decision_changes_vybrana_keeps_rule_row_and_adds_bez2022(opened):
    ctx = opened
    base = table(ctx.krug_dir(7) / "VYBOR.csv")
    pair = other_pair()
    decide(ctx, f"22;{pair[0]};{pair[1]};X-025, 06.12.2026\n")
    assert go("--check", "--krug", "7") == 1  # файл решения меняет VYBOR.csv и отчёт
    assert go("--peresobrat", "--krug", "7") == 0 and go("--check", "--krug", "7") == 0
    md = check_decision(ctx, pair)
    check_bez(md, pair)
    assert {k: table(ctx.krug_dir(7) / "VYBOR.csv")[0][k] for k in base[0]} == base[0]  # h5 без изменений


def test_mutants_decision_ignored_rule_lost_and_full_window_are_caught(opened, monkeypatch):
    ctx = opened
    pair = other_pair()
    decide(ctx, f"22;{pair[0]};{pair[1]};X-025, 06.12.2026\n")
    assert go("--peresobrat", "--krug", "7") == 0
    check_bez(check_decision(ctx, pair), pair)  # настоящий код проходит
    real = Z.apply
    mutants = (("read", lambda p: None),  # решение молча игнорируется
               ("apply", lambda d, r, c, p: (real(d, r, c, p)[0], {})),  # строка правила теряется
               ("WIN", "full"))  # окно full вместо full_bez2022
    for name, mut in mutants:
        with monkeypatch.context() as m:
            m.setattr(Z, name, mut)
            assert go("--peresobrat", "--krug", "7") == 0
            with pytest.raises(AssertionError):
                check_bez(check_decision(ctx, pair), pair)


def test_refusals_leave_files_and_registers_untouched(opened):
    ctx = opened
    before = snapshot(ctx)
    for body, word in (("22;T3a;T2a;X-025\n", "не допущена"), ("22;ZZ;exp;X-025\n", "не открыта"), ("22;T1;exp;a\n22;T1;T2a;b\n", "повторён"),
                       ("1;T1;exp;a\n", "не из"), ("5;T1;exp;a\n22;T1;T2a;b\n5;T1;T2a;c\n", "повторён")):
        decide(ctx, body)
        assert go("--peresobrat", "--krug", "7") == 2, word
        assert go("--check", "--krug", "7") == 2, word
        assert snapshot(ctx) == before, word  # файлы круга и реестры (POPYTKI.csv, PROSMOTRY.csv) прежние


def test_without_file_output_is_byte_identical_and_has_no_new_parts(opened):
    ctx = opened
    assert not (ctx.krug_dir(7) / Z.FILE).exists() and go("--check", "--krug", "7") == 0
    vy, md = (ctx.krug_dir(7) / "VYBOR.csv").read_text(encoding="utf-8"), (ctx.krug_dir(7) / "OTCHET_KRUG_7.md").read_text(encoding="utf-8")
    assert "osnovanie" not in vy and "po_pravilu" not in vy and "Без 2022" not in md and " по правилу |" not in md
