"""S-AC-DOC, проверки `ac_doc_chk` (гейт D.G1; AC-M19, AC-M30, № 182 б), тестировщик: честный отчёт веток 0п / 0д проходит; подмена, «да» не при AC-DEC-1, «параметры восстановлены» / «эквивалентно», слово «лучше» в отчёте об исходе, фраза без пилота,
текст AC-DEC без шага, подмена числа абзаца ограничений и согласованная подмена таблицы решения (sha в ключе и строка отчёта сведены) — ловятся; `check` только читает; `check_phrase` (A.G4) чист. Всё в tmp; отчёт, CHECKPOINT и S_AC_* боевые не трогаются."""
from pathlib import Path

import pandas as pd
import pytest

import s18_ac_eval_helpers as H
from models_v2.s18 import ac_doc as DOC
from models_v2.s18 import ac_doc_chk as K
from models_v2.s18 import ac_doc_sec as SEC
from models_v2.s18 import ac_eval as E
from models_v2.s18 import ac_eval_cfg as C


def build(tp, branch, lo_mem=0.3):
    c, rep = H.checkpoint(tp, branch, lo_mem)
    E.write(rep, c)
    trials = Path(tp) / "ALL_TRIALS.csv"
    (rep / DOC.REPORT).write_text(DOC.current(rep, c, trials=trials), encoding="utf-8")
    return c, rep, trials


def problems(c, rep, trials, txt=None):
    d = DOC.load(rep, c, trials=trials)
    return K.problems(txt if txt is not None else (rep / DOC.REPORT).read_text(encoding="utf-8"), d)


@pytest.mark.parametrize("branch", ["0p", "0d"])
def test_honest_report_passes_and_check_reads_only(tmp_path, branch):
    c, rep, trials = build(tmp_path, branch)
    before = {p: H.sha(p) for p in (c, *rep.glob("*"))}
    assert problems(c, rep, trials) == [] and K.check(rep, c, trials=trials) == []
    assert {p: H.sha(p) for p in (c, *rep.glob("*"))} == before


def test_honest_0d_a_variant_also_passes(tmp_path):
    c, rep, trials = build(tmp_path, "0d", lo_mem=0.2)                                      # AC-DEC-0д-0: другой код — тот же контракт
    assert problems(c, rep, trials) == [] and "AC-DEC-0д-0" in (rep / DOC.REPORT).read_text(encoding="utf-8").split("\n")[1]


def _txt(rep):
    return (rep / DOC.REPORT).read_text(encoding="utf-8")


@pytest.mark.parametrize("name,fn,part", [
    ("параметры восстановлены", lambda t: t + "\nпараметры восстановлены", "запрещённая"),
    ("эквивалентно", lambda t: t + "\nрезультат эквивалентно базе", "запрещённая"),
    ("независимое подтверждение", lambda t: t + "\nэто независимое подтверждение", "запрещённая"),
    ("слово лучше в отчёте об исходе", lambda t: t + "\nмодель лучше", "без сравнения"),
    ("фраза Ж-272 без пилота", lambda t: t.replace("\n\n", "\nРазложение (Ж-272): улучшение обучения и польза часов — разные выводы.\n\n", 1), "фраза Ж-272"),
    ("AC-DEC без шага", lambda t: t.replace("Следующий шаг", "Дальше", 1), "≠"),
    ("код в строке 2 подменён", lambda t: t.replace("AC-DEC-0д-А", "AC-DEC-0д-0", 1).replace("AC-DEC-0п", "AC-DEC-0д-0", 1), "вторая строка"),
    ("ответ «да» не при AC-DEC-1", lambda t: t.replace(": не проверено — ", ": да — ", 1), "вторая строка"),
    ("пометка 8.3 снята", lambda t: t.replace(E.MARK, "результат", 1), "пометка"),
    ("порядок разделов нарушен", lambda t: t.replace("## 1. ", "## 9. ", 1), "разделы"),
])
@pytest.mark.parametrize("branch", ["0p", "0d"])
def test_checker_catches_report_tampering(tmp_path, branch, name, fn, part):                # AC-M19
    c, rep, trials = build(tmp_path, branch)
    bad = problems(c, rep, trials, fn(_txt(rep)))
    assert any(part in b for b in bad), (name, bad)


def test_words_scanner_flags_replacement_of_srck(tmp_path):
    c, rep, trials = build(tmp_path, "0d")
    d = DOC.load(rep, c, trials=trials)
    assert any("запрещённая" in b for b in K.p_words(_txt(rep) + "\nпредлагается замена S-RCK", d))


def test_limits_number_substituted_or_typed_is_caught(tmp_path):                            # AC-M30: подмена числа абзаца
    c, rep, trials = build(tmp_path, "0d")
    t = _txt(rep)
    v = SEC.fmt(float(DOC._kv(DOC.HS / "S_AL_SYN.csv")["Y.weak.new.share_e.mean"]))
    assert v in t
    bad = problems(c, rep, trials, t.replace(v, SEC.fmt(float(v.replace(",", ".").replace("−", "-")) * 1.1), 1))
    assert any("абзац ограничений" in b or "не в тексте" in b for b in bad)


def test_consistent_substitution_of_decision_table_and_key_is_caught(tmp_path):             # № 182 б: sha в ключе и строка отчёта сведены с подменённой таблицей
    c, rep, trials = build(tmp_path, "0d")
    p = rep / E.DEC
    t = p.read_text(encoding="utf-8")
    new = t.replace("AC-DEC-0д-А", "AC-DEC-0д-0")
    assert new != t
    p.write_text(new, encoding="utf-8")
    k = H.json.loads(Path(c).read_text(encoding="utf-8"))
    k[C.KEY]["outputs"] = {E.DEC: E._sha_text(new)}
    k[C.KEY]["decision"] = "AC-DEC-0д-0"
    H.dump(c, k)
    r = (rep / DOC.REPORT)
    r.write_text(DOC.current(rep, c, trials=trials), encoding="utf-8")                      # отчёт пересобран из подменённой таблицы — «согласованная» подмена
    bad = problems(c, rep, trials)
    assert any("таблицы DEC ≠ выводу" in b for b in bad)                                    # независимый вывод по ключам S.AC.SYN даёт код 0д-А


def test_answer_yes_in_key_and_table_not_at_dec1_is_caught(tmp_path):
    c, rep, trials = build(tmp_path, "0d")
    p = rep / E.DEC
    t = p.read_text(encoding="utf-8")
    new = t.replace("не проверено", "да")
    p.write_text(new, encoding="utf-8")
    k = H.json.loads(Path(c).read_text(encoding="utf-8"))
    k[C.KEY]["outputs"] = {E.DEC: E._sha_text(new)}
    k[C.KEY]["answer"] = "да"
    H.dump(c, k)
    (rep / DOC.REPORT).write_text(DOC.current(rep, c, trials=trials), encoding="utf-8")
    bad = problems(c, rep, trials)
    assert any("«да» не при AC-DEC-1" in b or "≠ выводу" in b for b in bad)


def test_registry_status_and_sha_of_csv_are_checked(tmp_path):
    c, rep, trials = build(tmp_path, "0d")
    trials.write_text(trials.read_text(encoding="utf-8").replace("не запускалось: допуск не пройден (Ж-271)", "кандидат на проверку"), encoding="utf-8")
    assert any("реестр" in b for b in problems(c, rep, trials))
    c2, rep2, trials2 = build(tmp_path / "b", "0d")
    p = rep2 / "S_AC_OR.csv"
    p.write_text(p.read_text(encoding="utf-8") + "z,2\n", encoding="utf-8")
    assert any("S_AC_OR.csv" in b for b in problems(c2, rep2, trials2))


def test_mutation_check_that_writes_is_caught(tmp_path):                                    # AC-M12: проверка переписывает отчёт — sha до и после различны
    c, rep, trials = build(tmp_path / "w", "0d")
    m = H.mutant(K, tmp_path / "m", ('    bad = problems(txt, d)\n    bad += [] if bad', '    p.write_text(txt + " ", encoding="utf-8")\n    bad = problems(txt, d)\n    bad += [] if bad'))
    assert K.check(rep, c, trials=trials) == []
    assert any("изменил" in b for b in m.check(rep, c, trials=trials))


@pytest.mark.parametrize("edit,part", [(lambda s: s["a"].update(passed=True), "(а) ≠ правилу"), (lambda s: s["a1"].update(passed=True), "(а′) ≠ правилу"), (lambda s: s["v"].update(passed=True), "(в) ≠ правилу")])
def test_syn_parts_and_admitted_must_follow_rules_and_outcome(tmp_path, edit, part):       # допуск не пройден: «пройдена» по части или admitted = True вопреки числам и исходу ловится
    c, rep, trials = build(tmp_path, "0d")
    k = H.json.loads(Path(c).read_text(encoding="utf-8"))
    edit(k[C.SYN])
    H.dump(c, k)
    assert any(part in b for b in problems(c, rep, trials)), part


def test_check_phrase_known_cases_clean_and_7_of_128():
    assert K.check_phrase() == []


def test_check_limits_logic_with_current_pin_clean_and_substitution_caught(tmp_path, monkeypatch):
    pins = {n: K._sha(DOC.HS / n)[:16] for n in K.PINNED}
    monkeypatch.setattr(K, "PINNED", pins)
    c, rep, trials = build(tmp_path, "0d")
    assert K.check_limits(rep, c) == []
    t = _txt(rep)
    v = SEC.fmt(float(DOC._kv(DOC.HS / "S_AL_SYN.csv")["Y.weak.new.share_e.mean"]))
    (rep / DOC.REPORT).write_text(t.replace(v, SEC.fmt(0.5), 1), encoding="utf-8")
    assert any("не в тексте" in b or "шаблону" in b for b in K.check_limits(rep, c))


def test_pinned_input_hashes_new_contract_dx_differs_in_exactly_two_lines():
    """Контракт: S_AL_SYN.csv = пин; AC_DX.csv = пин либо отличается от коммита 98ddd38e ровно в двух строках (input_sha256…CHECKPOINT…, note.changed_in_numbers)."""
    import difflib
    import subprocess
    assert K._sha(DOC.HS / "S_AL_SYN.csv")[:16] == K.PINNED["S_AL_SYN.csv"] and K.dx_sha_problems() == []
    if K._sha(DOC.HS / "AC_DX.csv")[:16] == K.PINNED["AC_DX.csv"]:
        return
    ref = subprocess.run(["git", "show", "%s:%s" % (K.SPEC_COMMIT, K.DX_REL)], cwd=C.ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    new = (DOC.HS / "AC_DX.csv").read_text(encoding="utf-8").splitlines()
    added = [x for x in difflib.unified_diff(ref, new, lineterm="", n=0) if x.startswith("+") and not x.startswith("+++")]
    assert len(added) == 2, added                                                       # ровно две строки отличия


def test_dx_sha_check_rejects_third_changed_line(tmp_path, monkeypatch):
    p = tmp_path / "AC_DX.csv"
    p.write_text((DOC.HS / "AC_DX.csv").read_text(encoding="utf-8") + "extra.line,1,x\n", encoding="utf-8")
    monkeypatch.setattr(K.DOC, "HS", tmp_path)
    assert any("не только допустимыми" in b for b in K.dx_sha_problems())
