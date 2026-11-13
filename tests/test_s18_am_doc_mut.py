"""S-AM-DOC, тестировщик: мутации (только копии в tmp_path). Каждая должна давать непустой `am_doc.check`."""
import re
import shutil

import pytest

from models_v2.s18 import am_doc as D
from tests import s18_am_doc_helpers as H


@pytest.fixture
def cp(tmp_path):
    return H.clone(tmp_path)


def flags(rep, ck) -> list:
    try:
        return D.check(rep, ck)
    except (SystemExit, AssertionError, ValueError, KeyError) as e:
        return ["отказ: %r" % (e,)]


def rebuild(rep, ck) -> None:
    try:
        (rep / H.REPORT).write_text(D.current(rep, ck), encoding="utf-8")
    except (SystemExit, AssertionError, ValueError, KeyError):
        pass                                                      # генератор сам отказался — мутант пойман


def isolate(monkeypatch, rep, f) -> None:
    """Отчёт мутирован, пересборка «возвращает» тот же текст: ловить обязаны правила отчёта, не сравнение с пересборкой."""
    H.edit(rep / H.REPORT, f)
    txt = (rep / H.REPORT).read_text(encoding="utf-8")
    monkeypatch.setattr(D, "current", lambda *a, **k: txt)


def bump_share(s: str) -> str:
    share = round(H.load(H.CKPT)["S.AM.SYN"]["a_vals"]["share"], 4)
    for m in H.NUM.finditer(s):
        if abs(float(m.group().replace(",", ".")) - share) < 1e-9:
            new = "%.4f" % (share + 0.0001)
            return s[:m.start()] + (new.replace(".", ",") if "," in m.group() else new) + s[m.end():]
    raise AssertionError("share_s не найден в тексте")


def test_mut_number_in_report_caught(cp):
    rep, ck = cp
    H.edit(rep / H.REPORT, bump_share)
    assert flags(rep, ck)


def test_mut_number_in_csv_not_resynced_caught(cp):
    rep, ck = cp
    H.edit(rep / "S_AM_SYN.csv", lambda s: s.replace("S.mem.AM.share_s,0.137061131983525", "S.mem.AM.share_s,0.157061131983525"))
    assert flags(rep, ck)


def test_mut_number_in_csv_resynced_caught(cp):
    rep, ck = cp
    H.edit(rep / "S_AM_SYN.csv", lambda s: s.replace("S.mem.AM.share_s,0.137061131983525", "S.mem.AM.share_s,0.157061131983525"))
    H.resync(rep, ck)
    assert flags(rep, ck)                                         # отчёт ≠ пересборке из изменённой таблицы (№ 125, 151)


def test_mut_number_in_ckpt_value_caught(cp):
    rep, ck = cp
    j = H.load(ck)
    j["S.AM.SYN"]["a_vals"]["share"] += 0.02
    H.dump(ck, j)
    assert flags(rep, ck)


def test_mut_dec_csv_changed_at_consistent_sha_caught(cp):
    rep, ck = cp
    H.edit(rep / "S_AM_DEC.csv", lambda s: s.replace("AM-DEC-0", "AM-DEC-1"))
    H.resync(rep, ck)
    rebuild(rep, ck)
    assert flags(rep, ck)                                         # код решения сверяется с AM-DEC (№ 182 б)


def test_mut_answer_yes_in_line2_with_dec0_caught(cp, monkeypatch):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: s.replace("калибровка: нет — AM-DEC-0", "калибровка: да — AM-DEC-0", 1))
    assert flags(rep, ck)


def test_mut_yes_with_dec1_label_caught(cp, monkeypatch):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: s.replace("калибровка: нет — AM-DEC-0", "калибровка: да — AM-DEC-1", 1))
    assert flags(rep, ck)


def test_mut_admitted_true_in_key_with_dec0_report_caught(cp):
    rep, ck = cp
    j = H.load(ck)
    j["S.AM.SYN"]["admitted"] = True
    H.dump(ck, j)
    assert flags(rep, ck)


def test_mut_eval_key_decision_or_answer_changed_caught(cp):
    rep, ck = cp
    j = H.load(ck)
    j["S.AM.eval"]["answer"] = "да"
    H.dump(ck, j)
    assert flags(rep, ck)


def test_mut_passed_wording_for_a_caught(cp, monkeypatch):
    rep, ck = cp
    n = len(re.findall("не пройден", (rep / H.REPORT).read_text(encoding="utf-8")))
    assert n >= 1
    isolate(monkeypatch, rep, lambda s: s.replace("(а) не пройден", "(а) пройден").replace("не пройден", "пройден"))
    assert flags(rep, ck)                                         # «пройден» при (а) не пройден (AM-M13)


def test_mut_first_line_missing_or_changed_caught(cp, monkeypatch):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: s.split("\n", 1)[1])
    assert flags(rep, ck)
    monkeypatch.undo()
    shutil.copy(H.REP / H.REPORT, rep / H.REPORT)
    isolate(monkeypatch, rep, lambda s: s.replace("не независимое подтверждение", "независимое подтверждение", 1))
    assert flags(rep, ck)


def test_mut_second_line_changed_caught(cp, monkeypatch):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: s.replace("а не дополнительная калибровка", "и дополнительная калибровка", 1))
    assert flags(rep, ck)


@pytest.mark.parametrize("bad", ["Параметры восстановлены.", "Параметры θ* успешно восстановлены по среднему γ."])
def test_mut_word_restored_without_negation_caught(cp, monkeypatch, bad):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: s + "\n" + bad + "\n")
    assert flags(rep, ck)


@pytest.mark.parametrize("bad", ["Получено независимое подтверждение.", "Скорость памяти помогла и подтверждена.", "Результаты эквивалентны при p = 0,3."])
def test_mut_forbidden_claims_caught(cp, monkeypatch, bad):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: s + "\n" + bad + "\n")
    assert flags(rep, ck)


def test_mut_not_done_section_removed_caught(cp, monkeypatch):
    rep, ck = cp

    def cut(s):
        return "".join(p for p in re.split(r"(?m)^(?=#{2,3} )", s) if "не делалось" not in p.split("\n", 1)[0].lower())
    isolate(monkeypatch, rep, cut)
    assert flags(rep, ck)


def test_mut_not_done_section_claims_real_qlike_computed_caught(cp, monkeypatch):
    rep, ck = cp

    def claim(s):
        parts = re.split(r"(?m)^(?=#{2,3} )", s)
        for i, p in enumerate(parts):
            if "не делалось" in p.split("\n", 1)[0].lower():
                parts[i] = p.replace("не считались", "считались").replace("не считалась", "считалась") + "\nРеальная QLIKE на 2198 датах посчитана.\n"
        return "".join(parts)
    isolate(monkeypatch, rep, claim)
    assert flags(rep, ck)


def test_mut_check_that_writes_is_caught_by_the_read_only_spy(cp, monkeypatch):
    from pathlib import Path
    rep, ck = cp
    orig = D.check

    def writing_check(r, c):
        (r / H.REPORT).write_text("x", encoding="utf-8")
        return orig(r, c)

    def no_write(*a, **k):
        raise AssertionError("запись в режиме --check")
    monkeypatch.setattr(Path, "write_text", no_write)
    with pytest.raises(AssertionError):
        writing_check(rep, ck)
