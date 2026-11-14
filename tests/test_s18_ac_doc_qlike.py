"""S-AC-DOC, новый контракт (возврат 14.11 22:22), тестировщик: раздел 4 «QLIKE на 2198 общих датах» (ровно 11 строк `SHOWN`, подписи K1–K3, числа = `S_AC_TABLE.csv` / `S_AC_STATS.csv`, подмена числа ловится проверкой),
строка I (база «Q(S-ACT) (база процентов)», формулировка по знаку I на известном ответе обоих знаков, без «лучше I»), строка «Вывод по знакам и подтверждениям» согласована со знаками (i)–(iii-н) (перевёрнутое «в пользу / не в пользу» ловится).
Синтетический пилот в tmp (`test_s18_ac_doc_pilot.pilot`); боевое не трогается."""
import numpy as np
import pandas as pd
import pytest

import s18_ac_eval_helpers as H
from models_v2.s18 import ac_doc as DOC
from models_v2.s18 import ac_doc_chk as K
from models_v2.s18 import ac_doc_sec as SEC
from models_v2.s18 import ac_eval_cfg as C
from models_v2.s18 import ac_eval_gd as GD
from models_v2.s18 import ac_eval_tab as T
from test_s18_ac_doc_pilot import pilot  # noqa: F401


def section4(txt):
    a = txt.index("## 4. QLIKE на 2198 общих датах")
    b = txt.index("\n## 5. ", a)
    return txt[a:b]


def rows4(txt):
    return [[c.strip() for c in ln.split("|")[1:-1]] for ln in section4(txt).split("\n") if ln.startswith("| ") and "---" not in ln and not ln.startswith("| ряд")]


def read(rep, name):
    return pd.read_csv(rep / name, comment="#")


def test_section4_eleven_rows_labels_and_numbers_equal_tables(pilot):
    txt = (pilot["rep"] / DOC.REPORT).read_text(encoding="utf-8")
    R = rows4(txt)
    assert [r[0] for r in R] == [SEC.LBL.get(k, k) for k in C.SHOWN] and len(R) == 11
    assert [r[0] for r in R if "(K" in r[0]] == ["HAR-J (K1)", "XGBoost (K2)", "LightGBM (K3)"]
    tb, st = read(pilot["rep"], "S_AC_TABLE.csv").set_index("series"), read(pilot["rep"], "S_AC_STATS.csv")
    for k, r in zip(C.SHOWN, R):
        assert r[1] == C.num(tb.at[k, "qlike"], "%.6f")
        if k == T.AC:
            assert r[2:] == ["—"] * 3 + ["—"] or r[2] == "—"
            continue
        s = st[(st["kind"] == "main") & (st["hypothesis"] == "%s|%s" % (T.AC, k))].iloc[0]
        assert r[2] == C.num(s["delta_pct"], "%+.4f") and r[3] == "[%s; %s]" % (C.num(s["lo90"], "%+.4f"), C.num(s["hi90"], "%+.4f")) and r[4] == C.num(s["p_holm_N"], "%.4g")
    assert "2198" in section4(txt).split("\n")[1] and "N = 881" in section4(txt) and "m = 13" in section4(txt)


def test_substituted_number_in_section4_is_caught_by_checker(pilot):
    rep = pilot["rep"]
    txt = (rep / DOC.REPORT).read_text(encoding="utf-8")
    cell = rows4(txt)[1][1]
    assert cell in txt
    d = DOC.load(rep, pilot["c"], trials=pilot["trials"])
    assert K.problems(txt, d) == [] and K.problems(txt.replace(cell, cell[:-1] + ("1" if cell[-1] != "1" else "2"), 1), d) != []
    (rep / DOC.REPORT).write_text(txt.replace(cell, cell[:-1] + ("1" if cell[-1] != "1" else "2"), 1), encoding="utf-8")
    try:
        assert K.check(rep, pilot["c"], trials=pilot["trials"]) != []
    finally:
        (rep / DOC.REPORT).write_text(txt, encoding="utf-8")


def _r(delta, p=0.01):
    return pd.Series(dict(delta_pct=delta, p_holm_N=p))


def test_i_wording_follows_sign_known_answers():
    assert SEC._iverdict(_r(0.5)).startswith("I ≥ 0: взаимодействие не в пользу новой процедуры с часами; не подтверждено")
    assert SEC._iverdict(_r(0.0)).startswith("I ≥ 0")
    assert SEC._iverdict(_r(-0.5, 0.01)) == "I < 0: взаимодействие в пользу новой процедуры с часами; подтверждено (p Холма N < 0,05)"
    assert SEC._iverdict(_r(-0.5, 0.2)) == "I < 0: взаимодействие в пользу новой процедуры с часами; не подтверждено (p Холма N ≥ 0,05)"
    for dlt in (-1, 1):
        assert "лучше I" not in SEC._iverdict(_r(dlt)) and "лучше I" not in SEC._row(pd.Series(dict(series=T.AC, base=T.I, delta_pct=dlt, lo90=0, hi90=0, p_dm=0.1, p_holm_N=0.1, p_spa_c=np.nan)))[7]


def _st(i, ii, io, iii):
    spec = (("S-ACT", "S-RCK", i), (T.AC, "S-ACO", ii), ("S-ACO", "S-RCK", io), (T.AC, "S-ACT", iii))
    return pd.DataFrame([dict(kind="main", hypothesis="%s|%s" % (h, b), delta_pct=v[0], p_holm_N=v[1], p_spa_c=0.01) for h, b, v in spec])


@pytest.mark.parametrize("signs", [(-1, -1, -1, -1), (-1, -1, 1, 1), (1, 1, 1, 1), (1, -1, -1, 1)])
def test_conclusion_matches_signs_and_confirmation(signs):
    st = _st(*[(s * 1e-3, 0.01) for s in signs])
    parts = SEC.conclusion(st)[len("Вывод по знакам и подтверждениям: "):-1].split("; ")
    assert len(parts) == 4
    for (lab, h, b, what), p, s in zip(GD.TWO, parts, signs):
        who = "нового обучения" if lab in ("(i)", "(ii)") else "часов"
        assert ("%s%s" % ("" if s < 0 else "не ", "в пользу " + who)) in p and (", подтверждено" in p) == (s < 0) and what in p and lab in p
        assert (", не в пользу" in p) == (s > 0)
    st2 = _st(*[(-1e-3, 0.2)] * 4)
    assert SEC.conclusion(st2).count("не подтверждено") == 4


def test_mutation_conclusion_words_flipped_is_caught_by_known_answer_and_checker(tmp_path, pilot):
    m = H.mutant(SEC, tmp_path, ('if r["delta_pct"] < 0 else ("не в пользу "', 'if r["delta_pct"] >= 0 else ("не в пользу "'))
    st = _st(*[(-1e-3, 0.01)] * 4)
    assert m.conclusion(st) != SEC.conclusion(st)
    txt = (pilot["rep"] / DOC.REPORT).read_text(encoding="utf-8")
    line = next(x for x in txt.split("\n") if x.startswith("Вывод по знакам и подтверждениям"))
    flipped = line.replace("не в пользу", "@@").replace("в пользу", "не в пользу").replace("@@", "в пользу")
    assert flipped != line
    d = DOC.load(pilot["rep"], pilot["c"], trials=pilot["trials"])
    assert K.problems(txt, d) == [] and K.problems(txt.replace(line, flipped), d) != []
