"""RG, T3, `drg_doc.py` (STAT_PLAN разд. 5, 10): отчёт только из таблиц, запреты, фраза о просмотре, раскрытие просмотра Ж-304 и 2022–2026, числа, вписанные в генератор. Мутанты — копии в scratchpad.
Классы: № 151, 158 (формулировки против статистики), 182 б (согласованная подмена), 125. Результат `res` — подставные ряды RG на временном корне (`s18_drg_eval_helpers.master_res`)."""
import copy
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_drg_eval_helpers import ROOT, SEED, master_res, mutant  # noqa: E402
from models_v2.s18 import drg_doc as DOC  # noqa: E402
from models_v2.s18 import drg_eval as EV  # noqa: E402
from models_v2.s18 import drg_eval_t as T  # noqa: E402

BAD_TEXTS = ["гипотеза подтверждена", "ПОДТВЕРЖДЕНО", "Подтверждение", "замена DRe", "замену W9-U1n", "это замена S-RCK", "новый рекорд", "новый метод", "кандидат на выпуск", "на новых данных", "победитель по p",
             "сумма Δ строк", "разность Δ строк"]


@pytest.fixture(scope="module")
def doc():
    res = master_res()
    tx = EV.texts(res)
    return res, tx[EV.REPORT], EV.head(EV.REPORT, DOC.V, res)


def _assert_disclosure(text):
    for frag in ("## Раскрытие просмотра", "восьми признаков", "Ж-304", "2022–2026", "чистой подвыборки нет", "выбрано после просмотра", "N программы (1098)", "S.RG.registered"):
        assert frag in text, frag


# ---------- сканер запретов ----------

@pytest.mark.parametrize("txt", BAD_TEXTS)
def test_scan_words_flags_each_banned_phrase_case_insensitive(txt):
    assert DOC.scan_words("до. " + txt + ". после"), txt


def test_scan_words_allows_mandatory_phrase_and_clean_text_but_not_other_confirm():
    assert DOC.scan_words("значимо; " + T.PHRASE) == [] and DOC.scan_words("Δ = −1,257 %, p DM = 0,0005, численно лучше постоянной DRe") == []
    assert DOC.scan_words(T.PHRASE + " и ещё подтверждено") != []


@pytest.mark.parametrize("old,new,probe", [("re.search(pat, s, re.I)", "re.search(pat, s)", "ПОДТВЕРЖДЕНО"), ("s = text.replace(T.PHRASE, \"\")", "s = text", "значимо; " + T.PHRASE),
                                           ("r\"рекорд\", ", "", "новый рекорд"), ("r\"(сумм|разност)\\w*\\s+Δ\"", "r\"(сумм)\\w*\\s+Δ\"", "разность Δ строк")])
def test_scan_mutants_are_caught(old, new, probe):
    mt = mutant("drg_doc", old, new)
    honest_ok = bool(DOC.scan_words(probe)) == (probe != "значимо; " + T.PHRASE)
    assert honest_ok and bool(mt.scan_words(probe)) != bool(DOC.scan_words(probe))


# ---------- отчёт из таблиц ----------

def test_report_is_pure_function_of_tables_first_line_is_r1_and_clean(doc):
    res, text, head = doc
    assert text == DOC.report(res, head) and text.split("\n")[0].startswith("**Результат R1 (H-RG:DRe, RG-e против постоянной W15-DRe)")
    assert T.PHRASE in text.split("\n")[0]
    assert DOC.scan_words(text) == [] and DOC.check(text, res) == []
    for h in ("Абсолютная QLIKE всех рядов", "Строки R1–R8", "Добавка к преимуществу W9 над K2 и K3", "Годы, 24.02.2022, без лучших дней", "Таблица «режим RV дня выпуска × знак поправки»", "Контроли RG-r и RG-s",
              "Синтетический допуск", "Раскрытие просмотра", "Независимая проверка", "Сверки до записи"):
        assert "## " + h in text, h
    assert "−1,257" in text


def test_report_changes_when_table_number_changes_no_hardcoded_numbers(doc):
    res, text, head = doc
    r2 = copy.copy(res)
    r2["main"] = res["main"].copy()
    r2["main"].loc[0, "delta_pct"] = res["main"].loc[0, "delta_pct"] + 0.5
    assert DOC.report(r2, head) != text
    assert DOC.report(r2, head).split("\n")[0] != text.split("\n")[0]


def test_disclosure_of_zh304_eight_features_and_2022_2026_present(doc):
    _assert_disclosure(doc[1])


@pytest.mark.parametrize("old,new,label", [("\"## Раскрытие просмотра\"", "\"## Прочее\"", "раздел переименован (удалён)"),
                                           ("Период 2022–2026 уже использован при сравнении признаков и остаётся частью разведочного анализа; чистой подвыборки нет. ", "", "2022–2026 убрано"),
                                           ("До правила просмотрены вклады групп восьми признаков (a–h), известных в момент выпуска (Ж-304, `DX_T4.csv`); ", "", "восемь признаков убраны")])
def test_disclosure_mutants_are_caught(doc, old, new, label):
    res, text, head = doc
    mt = mutant("drg_doc", old, new, tag=label)
    with pytest.raises(AssertionError):
        _assert_disclosure(mt.report(res, head))


# ---------- check: запреты, фраза, подмена числа ----------

def test_check_flags_banned_word_substituted_number_and_missing_phrase(doc):
    res, text, head = doc
    assert any("запрещено" in b for b in DOC.check(text + "\nподтверждено\n", res))
    bad_num = text.replace("−1,257", "−1,258", 1)
    assert bad_num != text and any("пересборке" in b for b in DOC.check(bad_num, res))
    r2 = copy.copy(res)
    r2["main"] = res["main"].copy()
    r2["main"].loc[0, "verdict_rg"] = r2["main"].loc[0, "verdict_rg"].replace(T.PHRASE, "")
    assert any("без фразы" in b for b in DOC.check(text, r2))


def test_check_numerically_better_than_w9_guard_works_both_ways(doc):
    res, text, head = doc
    txt = text + "\nчисленно лучше W9-U1n\n"
    assert not any("при Q ≥ Q_W9" in b for b in DOC.check(txt, res))                              # Q_RG-e < Q_W9 — фраза допустима
    r2 = copy.copy(res)
    r2["ties"] = res["ties"].copy()
    r2["ties"].loc[(r2["ties"]["item"] == "qlike") & (r2["ties"]["series"] == T.RGE), "value"] = res["ties"].loc[(res["ties"]["item"] == "qlike") & (res["ties"]["series"] == T.W9), "value"].iloc[0] + 1e-3
    assert any("при Q ≥ Q_W9" in b for b in DOC.check(txt, r2))                                   # Q_RG-e ≥ Q_W9 — фраза запрещена


def test_check_guard_mutant_disabled_is_caught(doc):
    res, text, head = doc
    mt = mutant("drg_doc", "and not q[T.RGE] < q[T.W9]:", "and False:")
    txt = text + "\nчисленно лучше W9-U1n\n"
    r2 = copy.copy(res)
    r2["ties"] = res["ties"].copy()
    r2["ties"].loc[(r2["ties"]["item"] == "qlike") & (r2["ties"]["series"] == T.RGE), "value"] = res["ties"].loc[(res["ties"]["item"] == "qlike") & (res["ties"]["series"] == T.W9), "value"].iloc[0] + 1e-3
    assert any("при Q ≥ Q_W9" in b for b in DOC.check(txt, r2))
    assert not any("при Q ≥ Q_W9" in b for b in mt.check(txt, r2))


@pytest.mark.parametrize("old,new", [("if text != report(res, _head_of(text)):", "if False:"), ("if not r1.endswith(T.PHRASE) or text.count(T.PHRASE) < 1:", "if False:"),
                                     ("bad = [\"запрещено в отчёте: %s\" % w for w in scan_words(text)]", "bad = []")])
def test_check_mutants_are_caught(doc, old, new):
    res, text, head = doc
    mt = mutant("drg_doc", old, new)
    r2, r3 = copy.copy(res), copy.copy(res)
    r2["main"], r3["main"] = res["main"].copy(), res["main"].copy()
    r2["main"].loc[0, "verdict_rg"] = r2["main"].loc[0, "verdict_rg"].replace(T.PHRASE, "")                # вердикт без фразы; текст согласован с таблицей (чтобы сработал только этот слой)
    r3["main"].loc[0, "verdict_rg"] = "подтверждено; " + T.PHRASE                                         # запрещённое слово вне фразы; текст согласован
    probes = {"if text != report(res, _head_of(text)):": (text.replace("−1,257", "−1,258", 1), res),
              "if not r1.endswith(T.PHRASE) or text.count(T.PHRASE) < 1:": (DOC.report(r2, head), r2),
              "bad = [\"запрещено в отчёте: %s\" % w for w in scan_words(text)]": (DOC.report(r3, head), r3)}
    t, r = probes[old]
    assert DOC.check(t, r) and not mt.check(t, r)


# ---------- числа, вписанные в генератор ----------

def test_typed_numbers_none_in_real_generator_and_found_in_synthetic_files(tmp_path):
    assert DOC.typed_numbers() == []
    f = tmp_path / "gen.py"
    f.write_text("x = 1\ny = 5\nz = 0.208741\nw = 1098\nu = 0.5\nv = 12\n", encoding="utf-8")
    got = {v for _, v in DOC.typed_numbers(str(f))}
    assert got == {0.208741, 1098, 12} and 0.5 not in got


def test_typed_numbers_catches_hand_typed_n_in_report_generator(doc):
    res, text, head = doc
    mt = mutant("drg_doc", "% res[\"N\"], \"\", \"## Независимая проверка\"", "% 1098, \"\", \"## Независимая проверка\"")
    assert mt.report(res, head) == text and DOC.check(mt.report(res, head), res) == []              # число то же — пересборка и запреты слепы
    assert 1098 in [v for _, v in DOC.typed_numbers(mt._copy)]                                       # а сканер вписанных чисел ловит


def test_selfcheck_cli_rc0():
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.drg_doc"], cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0 and "typed_numbers: нет" in r.stdout, r.stdout + r.stderr
    assert SEED == 42200
