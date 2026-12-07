"""xgbtik st22_reshenie (круг 7, лист Л13, блок X-025): файл решения владельца, выбор пары решением и строка правила, таблица «без 2022 года». Чистые функции на синтетике, без файлов боевых данных.
Известный ответ — вручную подсчитанные числа; мутанты: «окно full вместо full_bez2022», «строка правила теряется», «открытость пары не проверяется», «решение молча игнорируется»."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import otchet_run, sravn_core as C, st22_report as RP, st22_reshenie as Z

HEAD = "h;stupen;forma;blok\n"
OPEN = '"full 2017-2025; 2019"'


def row(h, st, f, dev, full=0.7, t19=0.4, dopusk=True, spravka=False, why=""):
    return {"h": h, "stupen": st, "forma": f, "dev": dev, "full": full, "t19": t19, "otn": 100.0 * full / 0.8848, "planka": "4 %", "dopusk": dopusk, "why": why, "spravka": spravka}


def pop_of(*pairs):
    return [{"stupen": s, "forma": f, "okna_otkryty": "full 2017-2025; 2019"} for s, f in pairs]


def write(tmp_path, body):
    p = tmp_path / Z.FILE
    p.write_text(body, encoding="utf-8")
    return p


def test_read_known_answer_and_absent_file(tmp_path):
    assert Z.read(tmp_path / Z.FILE) is None
    p = write(tmp_path, HEAD + "22;T12_20v100;T2a;X-025, 06.12.2026\n")
    assert Z.read(p) == {22: {"stupen": "T12_20v100", "forma": "T2a", "blok": "X-025, 06.12.2026"}}


@pytest.mark.parametrize("body", [
    HEAD,  # нет строк
    HEAD + "1;A;T2a;x\n",  # h1 вне (5, 22)
    HEAD + "7;A;T2a;x\n",
    HEAD + "22;A;T2a;x\n22;B;T2a;x\n",  # горизонт повторён
    HEAD + "22;A;;x\n",  # пустое поле
    "h;stupen;forma\n22;A;T2a\n",  # не тот заголовок
    HEAD + "h22;A;T2a;x\n",
])
def test_read_refuses_bad_files(tmp_path, body):
    with pytest.raises(otchet_run.Refusal):
        Z.read(write(tmp_path, body))


def world_rows():
    return [row(22, "T19u25", "T2a", 0.5109), row(22, "T12_20v100", "T2a", 0.5174), row(22, "T12_20v100", "exp", 0.6),
            row(22, "T18gp_0", "T2a", 0.45, spravka=True), row(22, "T3a", "T2a", 0.4, dopusk=False, why="2019 0,5000 > 0,4555"), row(5, "T12_20v100", "T2c30", 0.38)]


POP = pop_of(("T19u25", "T2a"), ("T12_20v100", "T2a"), ("T12_20v100", "exp"), ("T18gp_0", "T2a"), ("T3a", "T2a"), ("T12_20v100", "T2c30"))
DEC = {22: {"stupen": "T12_20v100", "forma": "T2a", "blok": "X-025, 06.12.2026"}}


def rule_choice(rows):
    from models_v2.gl3v.xgbtik import st22_pravilo as R
    return R.choose(rows)


def test_apply_known_answer_decision_replaces_chosen_and_rule_stays():
    rows = world_rows()
    chosen = rule_choice(rows)
    assert (chosen[22]["stupen"], chosen[22]["forma"]) == ("T19u25", "T2a")  # справочная T18gp_0 (dev ниже) и не допущенная T3a в выбор не входят
    out, rule = Z.apply(DEC, rows, chosen, POP)
    assert (out[22]["stupen"], out[22]["forma"]) == ("T12_20v100", "T2a") and (rule[22]["stupen"], rule[22]["forma"]) == ("T19u25", "T2a")
    assert out[5] is chosen[5] and 5 not in rule  # горизонт без решения не тронут


def test_apply_same_pair_as_rule_gives_no_second_row():
    rows = world_rows()
    out, rule = Z.apply({22: {"stupen": "T19u25", "forma": "T2a", "blok": "b"}}, rows, rule_choice(rows), POP)
    assert (out[22]["stupen"], rule[22]) == ("T19u25", None)


@pytest.mark.parametrize("pair,pop,word", [
    (("T12_20v100", "T2a"), pop_of(("T19u25", "T2a")), "не открыта"),  # пары нет в POPYTKI
    (("T12_20v100", "T2a"), [{"stupen": "T12_20v100", "forma": "T2a", "okna_otkryty": "full 2017-2025"}], "не открыта"),  # 2019 не открыт
    (("T9", "T2a"), POP + pop_of(("T9", "T2a")), "не посчитана"),  # открыта, но в круге нет ячеек горизонта
    (("T18gp_0", "T2a"), POP, "справочная"),
    (("T3a", "T2a"), POP, "не допущена"),
])
def test_apply_refusals(pair, pop, word):
    rows = world_rows()
    with pytest.raises(otchet_run.Refusal, match=word):
        Z.apply({22: {"stupen": pair[0], "forma": pair[1], "blok": "b"}}, rows, rule_choice(rows), pop)


def test_precheck_refuses_unopened_pair_and_passes_without_file(tmp_path):
    Z.precheck(tmp_path / Z.FILE, [])  # файла нет — проверять нечего
    p = write(tmp_path, HEAD + "22;T12_20v100;T2a;X-025\n")
    with pytest.raises(otchet_run.Refusal, match="не открыта"):
        Z.precheck(p, pop_of(("T19u25", "T2a")))
    Z.precheck(p, POP)


def vybor_lines(decision, chosen, rule, rows):
    return RP.vybor_csv(rows, chosen, decision, rule).splitlines()


def test_vybor_csv_known_answer_decision_row_then_rule_row():
    rows = world_rows()
    chosen = rule_choice(rows)
    base = RP.vybor_csv(rows, chosen).splitlines()
    out, rule = Z.apply(DEC, rows, chosen, POP)
    got = vybor_lines(DEC, out, rule, rows)
    assert got[0] == base[0] + ";osnovanie" and len(got) == len(base) + 1
    f = [ln.split(";") for ln in got[1:]]
    assert [(r[0], r[3], r[4], r[5]) for r in f] == [("5", "vybrana", "T12_20v100", "T2c30"), ("22", "vybrana", "T12_20v100", "T2a"), ("22", "po_pravilu", "T19u25", "T2a")]
    assert f[1][6:9] == ["0,5174", "0,7000", "0,4000"] and f[1][-1] == "решение владельца X-025, 06.12.2026" and f[2][-1] == "правило X-021" and f[0][-1] == "правило X-021"
    assert f[1][:3] == f[2][:3]  # счётчики горизонта те же


def test_vybor_csv_without_decision_is_unchanged():
    rows = world_rows()
    chosen = rule_choice(rows)
    a = RP.vybor_csv(rows, chosen)
    assert a == RP.vybor_csv(rows, chosen, None, None) and "osnovanie" not in a and "po_pravilu" not in a and len(a.splitlines()) == 3


def statuses(rows):
    chosen = rule_choice(rows)
    out, rule = Z.apply(DEC, rows, chosen, POP)
    return [(ln.split(";")[0], ln.split(";")[3], ln.split(";")[4]) for ln in RP.vybor_csv(rows, out, DEC, rule).splitlines()[1:]]


EXPECT = [("5", "vybrana", "T12_20v100"), ("22", "vybrana", "T12_20v100"), ("22", "po_pravilu", "T19u25")]


def test_mutants_rule_row_lost_and_decision_ignored_are_caught(monkeypatch):
    rows = world_rows()
    assert statuses(rows) == EXPECT
    real = Z.apply
    monkeypatch.setattr(Z, "apply", lambda d, r, c, p: (real(d, r, c, p)[0], {}))  # мутант: строка правила теряется
    with pytest.raises(AssertionError):
        assert statuses(rows) == EXPECT
    monkeypatch.setattr(Z, "apply", lambda d, r, c, p: (c, {}))  # мутант: решение молча игнорируется
    with pytest.raises(AssertionError):
        assert statuses(rows) == EXPECT


def test_mutant_opened_not_checked_is_caught(monkeypatch):
    rows = world_rows()
    pop = pop_of(("T19u25", "T2a"))
    with pytest.raises(otchet_run.Refusal):
        Z.apply(DEC, rows, rule_choice(rows), pop)
    monkeypatch.setattr(Z, "opened", lambda *a: True)
    Z.apply(DEC, rows, rule_choice(rows), pop)  # мутант пропускает неоткрытую пару — тест выше (test_apply_refusals) на такой код упал бы


def test_phrase_names_both_pairs_and_keeps_case():
    rows = world_rows()
    out, rule = Z.apply(DEC, rows, rule_choice(rows), POP)
    s = Z.phrase(DEC, rule)
    assert s == "Версия h22 взята решением владельца X-025, 06.12.2026 после просмотра full, по правилу X-021 была бы `T19u25 · T2a`."


YL = {2019: 0.4, 2021: 0.5, 2022: 3.5, 2023: 0.7}  # потеря XGBoost по годам; 2022 — выброс


def frames(years_loss: dict, lag_h=1.0):
    """17 бумаг, по 30 дат в каждом году years_loss (окна dev, 2019, full заполнены): потеря XGBoost по годам — years_loss; потеря HAR-J — константа 1,0 + малый шум по датам (чтобы DM был определён)."""
    rng = np.random.default_rng(3)
    recs_x, recs_h = [], []
    for y, lx in years_loss.items():
        d = pd.Timestamp(f"{y}-06-01")
        for k in range(17):
            for i in range(30):
                dd, noise = d + pd.Timedelta(days=i), float(rng.normal(0, 0.01))
                recs_x.append({"ticker": f"T{k}", "date": dd, "rv": 1.0, "loss": lx + noise, "tp": dd + pd.Timedelta(days=7)})
                recs_h.append({"ticker": f"T{k}", "date": dd, "tp": dd + pd.Timedelta(days=7), "rv": 1.0, "loss": lag_h + noise / 2, "repl": False})
    return pd.DataFrame(recs_x), pd.DataFrame(recs_h)


def test_bez2022_known_answer_year_2022_is_out_and_mutant_caught(monkeypatch):
    x, hj = frames(YL)
    w = C.compare(x, hj, 5)["windows"]
    assert w["full"]["m17_x"] == pytest.approx(np.mean([0.4, 0.5, 3.5, 0.7]), abs=0.02) and w["full_bez2022"]["m17_x"] == pytest.approx(np.mean([0.4, 0.5, 0.7]), abs=0.02)
    assert w["full"]["n_rows"] - w["full_bez2022"]["n_rows"] == 17 * 30  # строки года 2022 не входят
    wins = {5: w}
    md = Z.bez2022_md(wins, {5: ("T12_20v100", "T2c30")})
    lines = [ln for ln in md.splitlines() if ln.startswith("|")]
    assert max(len(ln) for ln in lines) <= 60 and lines[0] == "| h | окно | XGBoost | HAR-J | разница, % | p |" and len(lines) == 4
    cells = lambda ln: [c.strip() for c in ln.strip("|").split("|")]  # noqa: E731
    assert cells(lines[3])[:2] == ["5", "без 2022"] and float(cells(lines[3])[2].replace(",", ".")) == pytest.approx(0.5333, abs=0.02)
    assert cells(lines[2])[:2] == ["5", "full"] and float(cells(lines[2])[2].replace(",", ".")) == pytest.approx(1.275, abs=0.02)
    monkeypatch.setattr(Z, "WIN", "full")  # мутант: окно full вместо full_bez2022 — строка «без 2022» повторяет full
    bad = [ln for ln in Z.bez2022_md(wins, {5: ("a", "b")}).splitlines() if ln.startswith("|")]
    assert cells(bad[3])[2:] == cells(bad[2])[2:] and cells(lines[3])[2:] != cells(lines[2])[2:]


def test_bez2022_row_without_pair_says_so():
    md = Z.bez2022_md({1: None}, {1: None})
    assert "| 1 | нет в POPYTKI.csv |" in md and "- h1: нет" in md


def test_compare_final_calls_same_compare_per_horizon():
    x, hj = frames(YL)
    got = Z.compare_final({5: ("S", "f"), 1: None}, lambda s, f, h: x, lambda h: hj)
    assert got[1] is None and got[5]["full_bez2022"]["m17_x"] == pytest.approx(0.5333, abs=0.02)
