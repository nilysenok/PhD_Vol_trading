"""S-AC-DOC, ветка пилота на синтетических рядах (гейты D.G1, A.G4; AC-M19, AC-M28, № 182 б), тестировщик: отчёт собирается из таблиц и ключей, проверка пилота чиста на честном отчёте; подмена вердикта в таблице STATS при согласованном sha в ключе
(пересобранный отчёт «сходится», но вердикт ≠ правилу по Δ и p), «да» не при AC-DEC-1, «подтверждено» вместо «не подтверждено», подмена кода AC-DEC — ловятся; порядок разделов пилота; фраза Ж-272 в тексте ⇔ `phrase_ref` по таблице STATS.
Вход пилота — синтетика (`test_s18_ac_eval_pilot.fake_inputs`), всё в tmp; боевые отчёт, CHECKPOINT, S_AC_* и ряды не трогаются."""
import csv
import io
import json
from pathlib import Path

import pytest

import s18_ac_eval_helpers as H
from models_v2.s18 import ac_doc as DOC
from models_v2.s18 import ac_doc_chk as K
from models_v2.s18 import ac_eval as E
from models_v2.s18 import ac_eval_cfg as C
from models_v2.s18 import ac_eval_gd as GD
from test_s18_ac_eval_pilot import fake_inputs


@pytest.fixture()
def pilot(tmp_path):
    c, rep = H.checkpoint(tmp_path, "ok")
    inp = fake_inputs(c)
    orig, E.load_inputs = E.load_inputs, (lambda *a, **k: inp)
    try:
        E.write(rep, c)
        trials = tmp_path / "ALL_TRIALS.csv"
        (rep / DOC.REPORT).write_text(DOC.current(rep, c, trials=trials), encoding="utf-8")
        yield dict(c=c, rep=rep, trials=trials, inp=inp)
    finally:
        E.load_inputs = orig


def probs(p, txt=None):
    d = DOC.load(p["rep"], p["c"], trials=p["trials"])
    return K.problems(txt if txt is not None else (p["rep"] / DOC.REPORT).read_text(encoding="utf-8"), d)


def retable(p, name, fn):
    """Подменить текст таблицы и согласовать sha в ключе, затем пересобрать отчёт (все «внутренние» сверки сходятся)."""
    f = p["rep"] / name
    new = fn(f.read_text(encoding="utf-8"))
    assert new != f.read_text(encoding="utf-8")
    f.write_text(new, encoding="utf-8")
    k = json.loads(Path(p["c"]).read_text(encoding="utf-8"))
    k[C.KEY]["outputs"][name] = E._sha_text(new)
    return k


def test_honest_pilot_report_clean_structure_and_phrase_iff_rule(pilot):
    txt = (pilot["rep"] / DOC.REPORT).read_text(encoding="utf-8")
    d = DOC.load(pilot["rep"], pilot["c"], trials=pilot["trials"])
    assert probs(pilot) == [] and K.check(pilot["rep"], pilot["c"], trials=pilot["trials"]) == []
    L = txt.split("\n")
    assert L[0] == E.MARK and L[1].startswith("сохраняется ли польза памяти по активности после рабочих слоёв: ") and [x for x in L if x.startswith("## ")] == ["## %d. %s" % (i + 1, h) for i, h in enumerate(DOC.HEADS["ok"])]
    assert (GD.PHRASE in txt) == GD.phrase(d["st"]) and ("Разложение (Ж-272)" in L[2]) == GD.phrase(d["st"])
    for lab in ("(i):", "(ii):", "(iii-о):", "(iii-н):", "I (H-AC3)"):
        assert lab in txt


def test_pilot_second_line_matches_dec_table_and_answer_rule(pilot):
    d = DOC.load(pilot["rep"], pilot["c"], trials=pilot["trials"])
    code, ans = str(d["dec"].loc["AC-DEC", "value"]), str(d["dec"].loc["ответ Ж-271", "value"])
    assert (ans == "да") == (code == "AC-DEC-1") and (pilot["rep"] / DOC.REPORT).read_text(encoding="utf-8").split("\n")[1].startswith("сохраняется ли польза памяти по активности после рабочих слоёв: %s — %s: " % (ans, code))
    assert (pilot["rep"] / DOC.REPORT).read_text(encoding="utf-8").count("Следующий шаг: ") >= 1


def test_substituted_verdict_in_stats_with_consistent_sha_is_caught(pilot):                 # № 182 б / AC-M19: «подтверждено» против Δ и p
    def fn(t):
        i = t.index("численно лучше", 0) if "численно лучше" in t else t.index("численно не лучше")
        j = t.index("численно не лучше") if "численно не лучше" in t else i
        a = min(x for x in (i, j))
        return t[:a] + "лучше S-RCK; подтверждено (p Холма N < 0,05)" + t[a + len("численно лучше") if t.startswith("численно лучше", a) else a + len("численно не лучше"):]
    k = retable(pilot, "S_AC_STATS.csv", fn)
    H.dump(pilot["c"], k)
    bad = probs(pilot, DOC.current(pilot["rep"], pilot["c"], trials=pilot["trials"]))
    assert any("вердикт" in b for b in bad) or any("независим" in b or "≠" in b for b in bad)


def test_answer_yes_not_at_dec1_is_caught_even_when_table_key_and_report_agree(pilot):      # AC-M19
    d = DOC.load(pilot["rep"], pilot["c"], trials=pilot["trials"])
    code = str(d["dec"].loc["AC-DEC", "value"])
    if code == "AC-DEC-1":
        pytest.skip("на синтетике код 1 — ветка «да» допустима")
    def yes(t):
        out = []
        for ln in t.split("\n"):
            if ln.startswith("ответ Ж-271,"):
                f = next(csv.reader([ln]))
                f[2] = "да"
                buf = io.StringIO()
                csv.writer(buf, lineterminator="").writerow(f)
                ln = buf.getvalue()
            out.append(ln)
        return "\n".join(out)
    k = retable(pilot, "S_AC_DEC.csv", yes)
    k[C.KEY]["answer"] = "да"
    H.dump(pilot["c"], k)
    bad = probs(pilot, DOC.current(pilot["rep"], pilot["c"], trials=pilot["trials"]))
    assert any("«да» не при AC-DEC-1" in b or "≠ выводу" in b for b in bad)


def test_confirmed_instead_of_not_confirmed_in_report_is_caught(pilot):
    txt = (pilot["rep"] / DOC.REPORT).read_text(encoding="utf-8")
    assert "не подтверждено" in txt
    assert probs(pilot, txt.replace("не подтверждено", "подтверждено", 1)) != []


def test_check_pilot_changes_no_input_or_report(pilot):
    ins = [pilot["c"], pilot["rep"] / DOC.REPORT] + [pilot["rep"] / n for n in E.OUTS]
    before = [H.sha(p) for p in ins]
    assert K.check(pilot["rep"], pilot["c"], trials=pilot["trials"]) == [] and [H.sha(p) for p in ins] == before
