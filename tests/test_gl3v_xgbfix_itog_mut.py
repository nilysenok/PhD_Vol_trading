"""Итоговый отчёт XGBoost, подложенные ошибки (№ 125): перевёрнутые «лучше / хуже» и знак, «достигнута» при факте выше цели, подменённое число в md,
pending засчитан закрытым, число вписано в генератор. Мутант — копия модулей во временном каталоге; нет фрагмента мутации — тест падает."""
from __future__ import annotations

import csv
import hashlib
import importlib
import itertools
import re
import shutil
import sys
from pathlib import Path

import pytest

from models_v2.gl3v.xgbfix import itog_base as B, itog_build, itog_cmds, itog_gates as G, itog_run, itog_scan, itog_text as T

SRC = Path(itog_base_file := B.__file__).resolve().parent
COUNTER = itertools.count()
ROOT = B.ROOT


def make_mutant(tmp: Path, edits: list[tuple[str, str, str]]):
    """Копия itog_*.py с правками (файл, фрагмент, замена); фрагмента нет — AssertionError."""
    name = f"itogmut{next(COUNTER)}"
    d = tmp / name
    d.mkdir()
    for p in SRC.glob("itog_*.py"):
        shutil.copy(p, d / p.name)
    (d / "__init__.py").write_text("", encoding="utf-8")
    for fn, old, new in edits:
        text = (d / fn).read_text(encoding="utf-8")
        assert old in text, f"фрагмент мутации не найден в {fn}: {old!r}"
        (d / fn).write_text(text.replace(old, new), encoding="utf-8")
    sys.path.insert(0, str(tmp))
    importlib.invalidate_caches()
    try:
        return {m: importlib.import_module(f"{name}.{m}") for m in ("itog_base", "itog_build", "itog_text", "itog_gates", "itog_scan")}, d
    finally:
        sys.path.remove(str(tmp))


@pytest.fixture(autouse=True)
def clean_modules():
    before = set(sys.modules)
    yield
    for m in set(sys.modules) - before:
        if m.startswith("itogmut"):
            del sys.modules[m]


def honest_text() -> str:
    return itog_build.build(B.Data(ROOT))


def build_mutant(mods) -> str:
    return mods["itog_build"].build(mods["itog_base"].Data(ROOT))


def detected(tmp: Path, text: str) -> list[str]:
    """Честный `--check` видит расхождение подложенного текста с пересборкой."""
    p = tmp / "OTCHET_XGB.md"
    p.write_text(text, encoding="utf-8")
    return [x for x in itog_run.check({p: honest_text()}) if "расходится" in x]


def text_known(Tm) -> None:
    assert Tm.reach(1.0, 1.1) == "достигнута" and Tm.reach(1.2, 1.1) == "не достигнута"
    assert Tm.vs_word(-0.1) == "лучше" and Tm.vs_word(0.1) == "хуже"
    assert abs(Tm.dev_pct(0.45, 0.5) + 10.0) < 1e-12 and Tm.flag_word(True) == "выполнено"
    # D1 выше цели → «по годам не достигнута» при достигнутой цели по бумагам; D1 ниже цели → «достигнута»
    assert Tm.reach_both(0.4, 0.6, 0.5).endswith("по годам (D1) не достигнута") and Tm.reach_both(0.6, 0.4, 0.5).endswith("по годам (D1) достигнута")
    # «различие не подтверждено» при p ≥ 0,05 (граница включена), «подтверждено» при p < 0,05
    assert Tm.diff_word(0.05) == "не подтверждено" and Tm.diff_word(0.0950) == "не подтверждено" and Tm.diff_word(0.049) == "подтверждено"
    # знак и доля «остаётся X % разницы»
    assert Tm.remain_phrase(-10.0, -20.0) == "остаётся 50,0 % разницы без калибровки" and Tm.remain_phrase(2.0, -5.0) == "знак разницы меняется"


def gates_known(Gm) -> None:
    g = Gm.parse_gates("## G1 x\nEVIDENCE: pending\n## G2 y\nEVIDENCE: вывод\n")
    assert [x.closed for x in g] == [False, True]
    assert Gm.summarize(g)["closed"] == 1


def test_known_answers_pass_on_honest_modules():
    text_known(T)
    gates_known(G)


TEXT_MUTANTS = [
    ("reach_ge", "itog_text.py", "fact <= goal", "fact >= goal"),
    ("vs_word_flipped", "itog_text.py", "if delta_pct < 0:", "if delta_pct > 0:"),
    ("dev_pct_base_flipped", "itog_text.py", "fact / goal - 1.0", "goal / fact - 1.0"),
    ("flag_word_flipped", "itog_text.py", 'return "выполнено" if ok else "не выполнено"', 'return "не выполнено" if ok else "выполнено"'),
    ("d1_reached_by_tickers", "itog_text.py", "по годам (D1) {reach(by_years, goal)}", "по годам (D1) {reach(by_tickers, goal)}"),
    ("diff_confirmed_up_to_half", "itog_text.py", 'if p < ALPHA else "не подтверждено"', 'if p < 0.5 else "не подтверждено"'),
    ("remain_share_inverted", "itog_text.py", "100.0 * rel / raw", "100.0 * raw / rel"),
    ("remain_sign_change_ignored", "itog_text.py", "if sign_of(rel) != sign_of(raw) or raw == 0:", "if raw == 0:"),
]
KNOWN_ONLY = [("diff_confirmed_at_boundary", "itog_text.py", 'if p < ALPHA else "не подтверждено"', 'if p <= ALPHA else "не подтверждено"')]


@pytest.mark.parametrize("name,fn,old,new", TEXT_MUTANTS, ids=[m[0] for m in TEXT_MUTANTS])
def test_text_mutants_caught_by_known_answers_and_by_check(tmp_path, name, fn, old, new):
    mods, _ = make_mutant(tmp_path, [(fn, old, new)])
    with pytest.raises(AssertionError):
        text_known(mods["itog_text"])
    assert detected(tmp_path, build_mutant(mods))


@pytest.mark.parametrize("name,fn,old,new", KNOWN_ONLY, ids=[m[0] for m in KNOWN_ONLY])
def test_boundary_mutant_caught_by_known_answer(tmp_path, name, fn, old, new):
    mods, _ = make_mutant(tmp_path, [(fn, old, new)])
    with pytest.raises(AssertionError):
        text_known(mods["itog_text"])


def test_pending_counted_as_closed_mutant_caught(tmp_path):
    mods, _ = make_mutant(tmp_path, [("itog_gates.py", 'return not content or content.lower().startswith("pending")', "return not content")])
    with pytest.raises(AssertionError):
        gates_known(mods["itog_gates"])


def test_abandon_ignored_mutant_caught(tmp_path):
    mods, _ = make_mutant(tmp_path, [("itog_gates.py", "return bool(self.evidence) and self.pending == 0 and not self.abandon_open", "return bool(self.evidence) and self.pending == 0")])
    g = mods["itog_gates"].parse_gates("## G1 x\nABANDON: G1 причина\nEVIDENCE: вывод\n")[0]
    assert g.closed and not G.parse_gates("## G1 x\nABANDON: G1 причина\nEVIDENCE: вывод\n")[0].closed


def test_sign_of_delta_mutant_caught_by_check(tmp_path):
    mods, _ = make_mutant(tmp_path, [("itog_base.py", 'return (("+" + s) if sign and x > 0', 'return (("+" + s) if sign and x < 0')])
    assert detected(tmp_path, build_mutant(mods))


def test_verdict_flag_mutant_caught_by_check(tmp_path):
    mods, _ = make_mutant(tmp_path, [("itog_s0.py", "parts.append(f\"{r['id']} {T.flag_word(T.truthy(r['ok']))}", "parts.append(f\"{r['id']} {T.flag_word(not T.truthy(r['ok']))}")])
    assert detected(tmp_path, build_mutant(mods))


def test_honest_text_equals_file_and_check_is_clean():
    assert honest_text() == itog_build.REPORT.read_text(encoding="utf-8")
    assert itog_run.check() == []


def test_substituted_number_in_md_caught(tmp_path):
    text = honest_text()
    assert "М17 full 0,6228" in text
    assert detected(tmp_path, text.replace("М17 full 0,6228", "М17 full 0,6229", 1))


def test_flipped_word_in_md_caught(tmp_path):
    text = honest_text()
    assert "цель по бумагам (М17) достигнута, по годам (D1) не достигнута." in text
    assert detected(tmp_path, text.replace("по годам (D1) не достигнута.", "по годам (D1) достигнута.", 1))
    assert detected(tmp_path, text.replace("цель по бумагам (М17) достигнута", "цель по бумагам (М17) не достигнута", 1))


def test_flipped_better_worse_in_md_caught(tmp_path):
    text = honest_text()
    assert "| лучше |" in text
    assert detected(tmp_path, text.replace("| лучше |", "| хуже |", 1))


def test_flipped_sign_in_md_caught(tmp_path):
    text = honest_text()
    assert "−5,49 %" in text
    assert detected(tmp_path, text.replace("−5,49 %", "+5,49 %", 1))


def test_closed_gates_count_substituted_in_md_caught(tmp_path):
    text = honest_text()
    m = re.search(r"\*\*Гейтов закрыто (\d+) из (\d+)\.\*\*", text)
    assert m and m.group(1) == m.group(2) and int(m.group(1)) == sum(len(G.parse_gates((ROOT / f"docs/plany/xgb/{s}/GATES.md").read_text(encoding="utf-8")))
                                                                      for s in ("h5", "h22", "spec", "razl"))
    assert detected(tmp_path, text.replace(m.group(0), f"**Гейтов закрыто {int(m.group(1)) - 1} из {m.group(2)}.**", 1))


def test_sentence_of_h22_holds_and_equal_calibration_lines_in_result(tmp_path):
    text = honest_text().splitlines()[:9]
    assert text[4].startswith("- h22, на чём держится: доля бутстрап-выборок") and "дата прогноза с наибольшим вкладом" in text[4]
    assert text[5].startswith("- исходная против текущей при одинаковой калибровке") and all(f"h{h} " in text[5] for h in (1, 5, 22))
    assert detected(tmp_path, honest_text().replace("(KL1 у обеих; остаётся", "(KL1 у обеих; знак разницы меняется; остаётся", 1))


def test_number_typed_into_generator_caught_by_scanner(tmp_path):
    mods, d = make_mutant(tmp_path, [("itog_s0.py", "М17 full {dec(fact)},", "М17 full 0,6228,")])
    bad = mods["itog_scan"].scan_all(d)
    assert any("itog_s0.py" in x and "0,6228" in x for x in bad)
    assert itog_scan.scan_all() == []


def test_number_typed_in_percent_and_integer_caught_by_scanner():
    assert itog_scan.scan_source('x = "отклонение −5,49 %"') and itog_scan.scan_source('x = f"строк 39488"')
    assert not itog_scan.scan_source('x = "h22/P1_TOCHKA.csv"') and not itog_scan.scan_source('x = "окно 2017–2025, п. 3.1"')
    assert not itog_scan.scan_source('"""Документ 0,6228."""\nx = 1')


def test_fragment_missing_fails_loudly(tmp_path):
    with pytest.raises(AssertionError, match="не найден"):
        make_mutant(tmp_path, [("itog_text.py", "такого фрагмента нет", "x")])


def sha(paths) -> list[str]:
    return [hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет" for p in paths]


def test_check_and_unknown_flag_write_nothing():
    outs = list(itog_run.outputs())
    before = sha(outs)
    assert itog_run.main(["--check"]) == 0
    for bad in (["--help"], ["--chek"], ["--write", "--check"], [], ["--check", "x"]):
        assert itog_run.main(bad) == 2
    assert sha(outs) == before


def test_check_on_missing_file_reports_and_does_not_create(tmp_path):
    p = tmp_path / "OTCHET_XGB.md"
    bad = itog_run.check({p: honest_text()})
    assert any("файла нет" in x for x in bad) and not p.exists()


def test_generated_commands_match_files_and_list_every_test_file():
    for p, text in itog_cmds.targets().items():
        assert p.read_text(encoding="utf-8") == text
    listed = itog_cmds.pytest_command().split()
    for f in sorted(ROOT.glob("tests/test_gl3v_xgbfix_*.py")) + sorted(ROOT.glob("tests/test_gl3v_lest_xg5_*.py")):
        assert f.relative_to(ROOT).as_posix() in listed
    assert sum(w.startswith("tests/test_gl3v_lest_xg5_") for w in listed) == 5
    assert "tests/test_gl3v_xgbfix_itog_mut.py" in listed and "tests/test_gl3v_xgbfix_itog_known.py" in listed
    sh = (ROOT / "docs/plany/xgb/itog/proverka.sh").read_text(encoding="utf-8")
    assert "XGB ПРОВЕРКА: ЗЕЛЁНАЯ" in sh and "XGB ПРОВЕРКА: КРАСНАЯ" in sh and "exit 1" in sh
    for _, cmd in itog_cmds.commands():
        assert cmd in sh


def test_report_starts_with_nine_result_lines_and_has_all_sections():
    lines = honest_text().splitlines()
    assert len(lines) > 100 and all(x.startswith("- ") for x in lines[:9]) and lines[9] == "" and any("первые 9 строк файла" in x for x in lines[10:20])
    assert [x[:5] for x in lines[:3]] == ["- h1:", "- h5:", "- h22"] and all("D1 того же ряда" in x for x in lines[:3])
    for n in range(1, 11):
        assert any(x.startswith(f"## {n}. ") for x in lines), n


# ---- правки по итоговой оценке 04.12: семейство p Холма, исходный ряд, раздел 9, цитата проверяющего h22, потолок I5 ----------------------------------------------------------------
def csv_rows(rel: str) -> list[dict]:
    with (ROOT / "docs/plany/xgb" / rel).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def ru(x: float, nd: int = 2, sign: bool = False) -> str:
    """Число с запятой и минусом U+2212 — независимая от генератора запись."""
    s = f"{abs(x):.{nd}f}".replace(".", ",")
    return ("−" if x < 0 else "+" if sign else "") + s


FAM = {"cur_vs_orig_kl1": "текущая против исходной + КЛ1", "cur_vs_orig_rule": "текущая против исходной + КЛ по правилу (24)"}


def equal_ok(line: str) -> bool:
    """Строка «при одинаковой калибровке»: у каждого горизонта p Холма взят из строки той же КЛ у обеих и подписан семейством, из которого взят (независимое чтение `S6_KAL_PARA.csv`)."""
    rows = csv_rows("spec/S6_KAL_PARA.csv")
    for h in ("1", "5", "22"):
        own = [r for r in rows if r["h"] == h and r["window"] == "full" and r["cmp_id"] in FAM and r["same_kl"] == "да"]
        assert len(own) == 1, h
        if f"p Холма (m = 3) {ru(float(own[0]['p_holm']), 4)} — семейство «{FAM[own[0]['cmp_id']]}»" not in line:
            return False
    return "Семейство, из которого взято p Холма, у горизонтов разное" in line


def test_equal_calibration_line_names_family_of_holm_p_and_foreign_family_mutants_caught(tmp_path):
    assert equal_ok(honest_text().splitlines()[5])
    for old, new in (('r[0].get("same_kl") == "да"', "True"), ('D.num(r, "p_holm")', 'D.num(r, "p_two")'),
                     ('return dict(CMPS)[r["cmp_id"]]', 'return dict(CMPS)["cur_vs_orig_kl1"]')):  # строка из чужого семейства; p из другого столбца; подпись чужого семейства
        mods, _ = make_mutant(tmp_path, [("itog_s2b.py", old, new)])
        assert not equal_ok(build_mutant(mods).splitlines()[5]), old


def lookahead_ok(line: str) -> bool:
    z = {r["факт"]: r["значение"] for r in csv_rows("razl/RAZL_ZAGLYAD.csv")}
    a, b = z["внешних признаков с заглядыванием вперёд"], z["внешних признаков в исходной матрице"]
    u6 = next(r for r in csv_rows("spec/S_UTECHKI.csv") if r["id"] == "U6")["fact"]
    nums = u6.split("): ", 1)[1].split(" %", 1)[0]  # три числа по h1 / h5 / h22 из текста строки U6
    x1a = next(r for r in csv_rows("razl/RAZL_SHAG1.csv") if r["ступень"] == "X1a")
    h5 = ru(float(x1a["изменение к базе, % (отрицательное — потеря снижается)"]), 1, True)  # h5 по точному числу листа razl, округление до одного знака
    return (line.startswith("- исходный ряд:") and f"{a} из {b} признаков" in line and f"{nums} % по h1 / h5 / h22" in line and h5 in nums.split(" / ")[1:2]
            and "на full не измерялось" in line)


def test_orig_series_lookahead_line_in_result_from_csv_and_mutants_caught(tmp_path):
    assert lookahead_ok(honest_text().splitlines()[6])
    for old, new in (('id="U6"', 'id="U1"'), ("{D.i(a, 'значение')} из {D.i(b, 'значение')} признаков", "{D.i(b, 'значение')} из {D.i(a, 'значение')} признаков")):
        mods, _ = make_mutant(tmp_path, [("itog_s4b.py", old, new)])
        assert not lookahead_ok(build_mutant(mods).splitlines()[6]), old
    D = B.Data(ROOT)  # «на full не измерялось» — только если так сказано в csv: убрали фразу из строки U6 → строка этого не утверждает
    for r in D.table("spec/S_UTECHKI.csv"):
        if r["id"] == "U6":
            r["fact"] = r["fact"].replace("на full не измерялось", "")
    from models_v2.gl3v.xgbfix import itog_s4b  # noqa: PLC0415
    line = itog_s4b.orig_lookahead_line(D)
    assert "на full не измерялось" not in line and "для full в csv отметки нет" in line


def test_section9_item2_numbers_and_item4_h1_from_csv_and_mutants_caught(tmp_path):
    def ok(text: str) -> bool:
        sec = text.split("## 9. Требует решения владельца")[1].split("## 10.")[0]
        i2 = next(x for x in sec.splitlines() if x.startswith("2. "))
        i4 = next(x for x in sec.splitlines() if x.startswith("4. "))
        p1 = next(r for r in csv_rows("h22/P9_TOCHKA.csv") if r["spec"] == "UPR8.XG22.L6" and r["window"] == "osn")
        p4 = next(r for r in csv_rows("h22/VERDIKT.csv") if r["window"] == "osn" and r["id"] == "П4")
        top = {r["item"]: r["value"] for r in csv_rows("h22/P8_SVODKA.csv")}
        dm, sv = csv_rows("h22/P10_DM.csv")[0], {r["item"]: r["value"] for r in csv_rows("h22/P10_SVODKA.csv")}
        boot = {r["stat"]: r["share_not_better"] for r in csv_rows("h22/P10_BUTSTRAP.csv")}
        h1 = next(r for r in csv_rows("spec/S_CELI.csv") if r["spec"] == "cur" and r["h"] == "1")
        pc = lambda x: ru(100 * float(x), 2) + " %"  # noqa: E731
        need2 = [f"М17 {ru(float(p1['m17']), 4)} и D1 {ru(float(p1['d1']), 4)} при цели {ru(float(p1['goal']), 3)}", f"{pc(p4['value'])} при пороге {pc(p4['threshold'])}",
                 f"{top['top_date']} — {pc(top['top_share'])} М17", f"Δ М17 {ru(float(dm['delta_pct']), 2, True)} %, Δ D1 {ru(float(sv['delta_d1_pct']), 2, True)} %"] + [f"{k} {pc(v)}" for k, v in boot.items()]
        need4 = [f"h1: документ {ru(float(h1['target_pct']), 1, True)} %, расчёт текущей против точной HAR-J {ru(float(h1['full_rel_pct']), 2, True)} % (p двуст. {ru(float(h1['full_p_two']), 4)})"]
        return all(x in i2 for x in need2) and all(x in i4 for x in need4) and i4.index("h1:") < i4.index("h5:") < i4.index("h22:")
    assert ok(honest_text())
    for fn, old, new in (("itog_s9.py", "for h in HS:\n        r = D.one(S2B.CELI", "for h in (5, 22):\n        r = D.one(S2B.CELI"),
                         ("itog_s9.py", "{D.fr(top.get('top_share'), 'value')}", "{D.fr(top.get('top_contrib'), 'value')}"),
                         ("itog_s9.py", "Δ М17 {D.pc(dm, 'delta_pct', 2, True)}, Δ D1 {pct(D.num(sv.get('delta_d1_pct'), 'value'), 2, True)}", "Δ D1 {D.pc(dm, 'delta_pct', 2, True)}, Δ М17 {pct(D.num(sv.get('delta_d1_pct'), 'value'), 2, True)}")):
        mods, _ = make_mutant(tmp_path, [(fn, old, new)])
        assert not ok(build_mutant(mods)), old


def test_h22_verifier_bootstrap_quote_is_verbatim_with_path_line_and_mutants_caught(tmp_path):
    """Строка таблицы и пояснение проверяющего — дословно и с номером строки файла `VERIFY_H22.md` (разбор md); числа проверяющего в генератор не вписаны (сканер)."""
    path = ROOT / "docs/plany/xgb/proverki/VERIFY_H22.md"
    src = path.read_text(encoding="utf-8").splitlines()
    row = next(i for i, x in enumerate(src) if x.startswith("| мой собственный бутстрап, блок 44: доля"))
    note = next(i for i, x in enumerate(src) if x.startswith("Мой бутстрап на B"))

    head = max(i for i in range(row) if src[i].startswith("| величина"))

    def ok(text: str) -> bool:
        return all(f"> `docs/plany/xgb/proverki/VERIFY_H22.md:{i + 1}`: {src[i]}" in text for i in (head, row, note))
    text = honest_text()
    assert ok(text) and "37,32 %" in src[row] and "37,32 %" in text
    for old, new in (('f"> `{rel}:{idx + 1}`: {lines[idx]}"', 'f"> `{rel}:{idx}`: {lines[idx]}"'),  # номер строки на единицу меньше
                     ("блок \\S+: доля", "блок 22: доля")):  # другая строка таблицы / строка не найдена
        mods, _ = make_mutant(tmp_path, [("itog_s7b.py", old, new)])
        assert not ok(build_mutant(mods))
    from models_v2.gl3v.xgbfix import itog_s7b  # noqa: PLC0415
    D = B.Data(tmp_path)  # файла проверки нет — пропуск записан, цитата не придумана
    out = itog_s7b.h22_boot_block(D)
    assert len(out) == 1 and out[0].startswith("нет в csv листа") and D.gaps


def test_i5_ceiling_cell_and_gap_closed_in_report():
    text = honest_text()
    pot = [r for r in csv_rows("tabl28/TABL_2_8_POTOLOK.csv") if r["итоговая версия"] == "UPR8.XG5.I5"]
    assert len(pot) == 1
    k, n = pot[0]["моделей с числом деревьев = потолку"], pot[0]["моделей (якорь × зерно)"]
    assert f"| UPR8.XG5.I5 | 5 | 182,7 (90–200) | 365 | 27 | 3 | каждый год | KL1 | {k} из {n}; режим: ранняя остановка, потолок |" in text
    assert "нет в csv листа tabl28" not in text and f"h5 (UPR8.XG5.I5) — {k} из {n}" in text
