"""S-AL-DOC (S_AL_SPEC разд. 6.5, 8; гейты O.G1–O.G2), тестировщик: отчёт исхода AL-DEC-0д — известные ответы.
Первая строка — пометка разд. 6.5; вторая — «не проверено — AL-DEC-0д» (никогда «да» вне AL-DEC-1); третий блок — три раздельных вывода Ж-270 дословно из `S.status.conclusions_separate`; шесть разделов по порядку;
числа таблиц допуска и настройки — из CSV (независимый разбор); запрещённых слов нет; отчёт = пересборке; `--check` читает, не пишет; отказ для допущенного исхода."""
import json
import subprocess
import sys

import pandas as pd
import pytest

import test_s18_al_doc_h as K
from models_v2.s18 import al_doc as D
from models_v2.s18 import al_eval as E
from test_s18_al_doc_h import untouched  # noqa: F401


@pytest.fixture(scope="module")
def tw(tmp_path_factory):
    w = K.world(tmp_path_factory.mktemp("al_doc"))
    w["txt"] = K.write_report(w)
    return w


def f(x, fm="%.3f"):
    return (fm % x).replace(".", ",").replace("-", "−")


def test_world_precondition_and_honest_check_ok(tw):
    assert E.check(tw["rep"], tw["ck"]) == [] and json.loads(tw["ck"].read_text(encoding="utf-8"))["S.AL.SYN"]["admitted"] is False
    assert K.check(tw) == [] and K.probs(tw, txt=tw["txt"]) == []


def test_three_first_lines_and_separate_conclusions_from_key(tw):
    L = tw["txt"].split("\n")
    assert L[0] == E.MARK and L[0].startswith("исследовательский результат на изученной истории, не независимое подтверждение; эксперимент предложен после диагностики AMD (Ж-269), Ж-270")
    assert L[1].startswith("даёт ли память по активности пользу сверх календарной при одинаковом способе обучения") and ": не проверено — AL-DEC-0д: " in L[1]
    st = json.loads(tw["ck"].read_text(encoding="utf-8"))["S.status"]["conclusions_separate"]
    assert len(st) == 3 and L[2] == "" and L[3].startswith("Раздельные выводы") and L[4:7] == ["- " + x for x in st]          # три пункта дословно, без слияния
    assert "проверена на реальных данных" in st[0] and "улучшения нет" in st[0] and "не проверялась" in st[1] and "подавл" in st[2]
    assert all("- " + x in tw["txt"] for x in st) and tw["txt"].count("Раздельные выводы") == 1


def test_six_sections_in_order_and_audit_reference(tw):
    pos = [tw["txt"].find("## %d. %s" % (i + 1, h)) for i, h in enumerate(D.HEADS)]
    assert min(pos) >= 0 and pos == sorted(pos) and "AL_AUDIT.md" in tw["txt"]


def test_table_numbers_equal_csv_independent_parse(tw):                              # числа таблицы допуска — из CSV, разобраны здесь независимо
    s = pd.read_csv(tw["rep"] / "S_AL_SYN.csv")
    y = dict(zip(s["key"], s["value"].astype(float)))
    for sc in ("mem", "int", "weak"):
        for p in ("old", "new"):
            for m in ("share_e", "share_efr", "share_q", "share_qfr"):
                k = "Y.%s.%s.%s.mean" % (sc, p, m)
                assert k in y and f(y[k]) in tw["txt"], k
    row = [x for x in tw["txt"].split("\n") if x.startswith("| (а) S-mem |")][0]
    assert f(y["Y.mem.new.share_e.mean"], "%.4f") in row and f(y["Y.mem.new.d_AM_AMP_e.hi"], "%.5f") in row and row.endswith("| пройдена |")
    row1 = [x for x in tw["txt"].split("\n") if x.startswith("| (а′) S-int |")][0]
    assert f(y["Y.int.new.share_e.mean"], "%.4f") in row1 and row1.endswith("| не пройдена |")      # S-int < порога 0,1 → допуск не пройден
    t = pd.read_csv(tw["rep"] / "S_AL_TUNE.csv")
    ty = dict(zip(t["key"], t["value"].astype(float)))
    for k in [k for k in ty if k.startswith("N4.") and k.count(".") == 3][:6]:
        assert f(ty[k]) in tw["txt"], k


def test_no_banned_words_and_no_answer_yes(tw):
    low = tw["txt"].split("\n", 1)[1].lower()
    for w in ("лучше", "подтвержд", "улучшил", "эквивалент", "полезен", "превзо"):
        assert not K.re.search(r"(?<![а-яё])%s" % w, low), w                          # «улучшения нет» (вывод Ж-270) — не «лучше»
    assert D.E.QUESTION.startswith("даёт ли") and ": да" not in tw["txt"].split("\n")[1]


def test_registry_section_n_not_grown_and_five_rows(tw):
    k = json.loads(tw["ck"].read_text(encoding="utf-8"))["S.AL.registered"]
    assert k["n"] == k["n_base"] and k["n_wide"] == k["n_wide_base"] and k["rows"] == 5
    sec = tw["txt"].split("## 6. ")[1]
    assert sec.count("не запускалось: допуск AL-SYN не пройден (Ж-270)") == 5 and "N = %d (до регистрации %d)" % (k["n"], k["n_base"]) in sec


def test_repro_and_check_reads_only(tw):                                              # O.G2
    before = {p.name: K.sha(p) for p in (*tw["rep"].glob("*"), tw["ck"], tw["t"])}
    assert D.current(tw["rep"], tw["ck"], **K.kw(tw)) == tw["txt"] and K.check(tw) == []
    assert {p.name: K.sha(p) for p in (*tw["rep"].glob("*"), tw["ck"], tw["t"])} == before
    env = dict(K.os.environ, AL_REP=str(tw["rep"]), AL_CKPT=str(tw["ck"]), AL_TRIALS=str(tw["t"]), PYTHONPATH=str(D.R.ROOT)) if hasattr(K, "os") else None
    if env:
        p = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.al_doc", "--check"], cwd=str(D.R.ROOT), env=env, capture_output=True, text=True)
        assert p.returncode == 0 and "S-AL doc --check: ok" in p.stdout
        assert {p.name: K.sha(p) for p in (*tw["rep"].glob("*"), tw["ck"], tw["t"])} == before


def test_build_refused_for_admitted_or_other_outcome(tw, tmp_path):
    w = K.world(tmp_path)
    K.edit(w["rep"] / "S_AL_DEC.csv", "AL-DEC-0д", "AL-DEC-1")
    d = D.load(w["rep"], w["ck"], **K.kw(w))
    with pytest.raises(SystemExit, match="только для AL-DEC-0д"):
        D.build(d)


def test_check_fails_without_report(tmp_path):
    w = K.world(tmp_path)
    try:
        got = K.check(w)
    except Exception as e:                                                            # ДЕФЕКТ автора: `check` без отчёта падает IndexError вместо списка замечаний (в отчёт тестировщика)
        got = [repr(e)]
    assert got != []                                                                  # отчёта нет — не «ok»
