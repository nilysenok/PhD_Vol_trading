"""S-AL-DOC, тестировщик: AL-M15 (№ 182 б) и AL-M9 — вердикт отчёта сверяется с Δ, p и КОДОМ решения даже при согласованно подменённом sha (`K.resync`).
Подмены: число в отчёте; число в таблице допуска (ключ и sha согласованы); код DEC в таблице и ключе (0н вместо 0д); ответ «да» не при AL-DEC-1; «лучше», «полезен», «эквивалентно», «подтверждено» в тексте;
статус части допуска; меньше трёх раздельных выводов Ж-270. Мутанты — копии `al_doc.py` (`H.mutant`): правило снято → детектор на мутанте молчит там, где честный код кричит. `--check` пишет (AL-M9)."""
import json

import pytest

import test_s18_al_doc_h as K
import test_s18_al_reg_h as H
from models_v2.s18 import al_doc as D
from test_s18_al_doc_h import untouched  # noqa: F401


@pytest.fixture
def w(tmp_path):
    w = K.world(tmp_path / "w")
    w["txt"] = K.write_report(w)
    return w


def has(bad, s) -> bool:
    return any(s in b for b in bad)


def tamper_csv(w, key, delta=0.01):
    p = w["rep"] / "S_AL_SYN.csv"
    lines = p.read_text(encoding="utf-8").split("\n")
    i = next(i for i, x in enumerate(lines) if x.startswith(key + ","))
    lines[i] = "%s,%r" % (key, float(lines[i].split(",")[1]) + delta)
    p.write_text("\n".join(lines), encoding="utf-8")


def set_dec(w, repl, key_over):
    for old, new in repl:
        K.edit(w["rep"] / "S_AL_DEC.csv", old, new)
    j = json.loads(w["ck"].read_text(encoding="utf-8"))
    j["S.AL.eval"].update(key_over)
    H.dump(w["ck"], j)
    K.resync(w)


def dec0_substituted(w):                    # код 0н вместо 0д в таблице и ключе, sha согласованы: ловит только сверка с `al_eval.dec0` по ключам
    set_dec(w, [("AL-DEC-0д", "AL-DEC-0н")], dict(decision="AL-DEC-0н"))


def answer_yes_synced(w):                   # «да» в таблице и ключе, sha согласованы
    set_dec(w, [("не проверено,", "да,")], dict(answer="да"))


def test_number_substituted_in_report_is_caught(w):
    K.edit(w["rep"] / K.TXT, K.num_tokens(w["txt"].split("## 1.")[1])[3], "9,999")
    bad = K.check(w)
    assert has(bad, "пересборке")


def test_number_substituted_in_table_with_synced_sha_is_caught(w):
    tamper_csv(w, "Y.mem.new.share_e.mean")
    K.resync(w)
    assert has(K.check(w), "пересборке")                                           # отчёт старый ≠ пересборка из изменённой таблицы
    assert has(K.probs(w), "ключ S.AL.SYN ≠ таблице допуска")                      # ключ и таблица разошлись даже при согласованном sha


def test_dec_code_substituted_with_synced_sha_is_caught_n182b(w):
    dec0_substituted(w)
    assert has(K.probs(w), "≠ коду dec0 по ключам")


def test_answer_yes_not_at_dec1_is_caught(w):
    answer_yes_synced(w)
    assert has(K.probs(w), "ответ «да» не при AL-DEC-1")


@pytest.mark.parametrize("word", ["лучше S-ALP", "полезен", "эквивалентно календарной", "подтверждено", "улучшил"])
def test_banned_words_in_body_are_caught(w, word):
    txt = w["txt"].replace("## 5. ", "Память по активности %s.\n## 5. " % word, 1)
    assert has(K.probs(w, txt=txt), "запрещённое слово")


def test_part_status_flipped_in_row_is_caught(w):
    txt = w["txt"]
    row = [x for x in txt.split("\n") if x.startswith("| (а) S-mem |")][0]
    assert has(K.probs(w, txt=txt.replace(row, row.replace("| пройдена |", "| не пройдена |"))), "статус части (а) S-mem")


def test_fewer_than_three_separate_conclusions_is_caught(w):
    j = json.loads(w["ck"].read_text(encoding="utf-8"))
    j["S.status"]["conclusions_separate"] = j["S.status"]["conclusions_separate"][:2]
    H.dump(w["ck"], j)
    assert has(K.probs(w), "раздельных выводов")


def test_first_lines_are_checked(w):
    assert has(K.probs(w, txt=w["txt"].replace(D.E.MARK, "исследование", 1)), "первая строка")
    assert has(K.probs(w, txt=w["txt"].replace("не проверено — AL-DEC-0", "да — AL-DEC-1", 1)), "вторая строка")


# ---- мутанты исходника ----
def mut(tp, *pairs):
    return H.mutant(D, tp / "m", *pairs)


def test_mutation_dec_code_not_compared_is_caught(w, tmp_path):
    m = mut(tmp_path, ('* (tuple(dec.loc[i, ["value", "text"]]) != tuple(ref.loc[i, ["value", "text"]]))', "* False"))
    dec0_substituted(w)
    assert has(K.probs(w), "≠ коду dec0") and not has(K.probs(w, m), "≠ коду dec0")


def test_mutation_answer_yes_not_checked_is_caught(w, tmp_path):
    m = mut(tmp_path, ('(dec.loc["ответ Ж-270", "value"] == "да" or ev["answer"] == "да")', "False"), ('* (tuple(dec.loc[i, ["value", "text"]]) != tuple(ref.loc[i, ["value", "text"]]))', "* False"))
    answer_yes_synced(w)
    assert has(K.probs(w), "ответ «да»") and not has(K.probs(w, m), "ответ «да»")


def test_mutation_banned_words_emptied_is_caught(w, tmp_path):
    m = mut(tmp_path, ('BANNED = ("лучше", "подтвержд", "улучшил", "эквивалент", "полезен")', "BANNED = ()"))
    txt = w["txt"].replace("## 5. ", "полезен и лучше.\n## 5. ", 1)
    assert has(K.probs(w, txt=txt), "запрещённое слово") and not has(K.probs(w, m, txt=txt), "запрещённое слово")


def test_mutation_conclusions_truncated_is_caught(w, tmp_path):
    m = mut(tmp_path, ('*("- " + x for x in st), ""]', '*("- " + x for x in st[:2]), ""]'))
    assert K.probs(w) == [] and has(K.probs(w, m, txt=m.current(w["rep"], w["ck"], **K.kw(w))), "раздельных выводов")


def test_mutation_wrong_first_line_is_caught(w, tmp_path):
    m = mut(tmp_path, ("    L = [E.MARK, ", '    L = ["исследование", '))
    assert has(K.probs(w, m, txt=m.current(w["rep"], w["ck"], **K.kw(w))), "первая строка")


def test_mutation_check_writes_is_caught_al_m9(w, tmp_path):
    m = mut(tmp_path, ("    d = load(rep, ckpt, **kw)\n", '    d = load(rep, ckpt, **kw)\n    p.write_text(p.read_text(encoding="utf-8") + "\\n", encoding="utf-8")\n'))
    assert not has(K.check(w), "--check изменил") and has(K.check(w, m), "--check изменил")
