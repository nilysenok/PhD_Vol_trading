"""AC-DX-T (Ж-271 п. 1, контракт кодера): боевые функции `models_v2.s18.ac_dx_tab` (`series`, `st`, `answer`, `expl`, `rows`) на известном ответе (2 сценария × 4 повтора, `s18_ac_dx_helpers.SYN`)
и подложенные ошибки: копия исходника в tmp с точечной заменой (число вхождений проверяется), модуль не попадает в `sys.modules` (№ 43/52/110/185).
Мутанты обязаны ронять `check_module`: знак a, F ↔ F_fr, отношение средних вместо поповторной разности, ddof = 0, правило ответа без условия на a(new) − a(old),
пропуск повтора, нестрогие/строгие неравенства п. 5. Ничего не пишется."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

import s18_ac_dx_helpers as H

SRC = H.ROOT / "models_v2/s18/ac_dx_tab.py"
GS = {"A": 2.0, "B": 4.0}
T = 2.3533634348018264


def real():
    from models_v2.s18 import ac_dx_tab
    return ac_dx_tab


def mutant(tmp_path, old, new, cnt=1):
    s = SRC.read_text(encoding="utf-8")
    assert s.count(old) == cnt, (old, s.count(old))
    p = Path(tmp_path) / "ac_dx_tab_mut.py"
    p.write_text(s.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("ac_dx_tab_mut", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def arrays(scen_map):
    """A[(сценарий-в-модуле, метрика, ряд, proc)] из SYN: scen_map = {имя в модуле: A|B}; AMP := AM; q, qfr := e, efr."""
    A = {}
    for ms, src in scen_map.items():
        for lv, m in (("F", "e"), ("F_fr", "efr")):
            for k in ("AM", "AMT"):
                for p in ("old", "new"):
                    x = np.array([H.SYN[(src, r)]["%s.%s.%s" % (H.LEVELS[lv], k, p)] for r in range(4)], float)
                    for mm in (m, {"e": "q", "efr": "qfr"}[m]):
                        A[(ms, mm, k, p)] = x
                        if k == "AM":
                            A[(ms, mm, "AMP", p)] = x
    return A


def check_module(M):
    A = arrays({"A": "A", "B": "B"})
    sA, sB = M.series(A, "A", "e", GS), M.series(A, "B", "e", GS)
    assert sA["d_AM"].tolist() == [1, 2, 1, 2] and sA["d_AMT"].tolist() == [1, 1, 1, 1]
    assert sA["a_old"].tolist() == [-2] * 4 and sA["a_new"].tolist() == [-2, -3, -2, -3] and sA["inter"].tolist() == [0, -1, 0, -1]
    assert sA["sh_new"].tolist() == [-1.0, -1.5, -1.0, -1.5] and sB["a_old"].tolist() == [2.0] * 4
    c = M.ci(sA["d_AM"])
    assert c[0] == 1.5 and c[1] == pytest.approx(math.sqrt(1 / 3)) and c[4] == pytest.approx(1.5 + T * math.sqrt(1 / 3) / 2)
    f = dict(M.st("k", sA["d_AM"]))
    assert f["k.median"] == 1.5 and f["k.frac_lt0"] == 0.0 and f["k.frac_gt0"] == 1.0 and f["k.min"] == 1 and f["k.max"] == 2 and f["k.q25"] == 1.0
    ans = lambda sr: M.answer(*[M.ci(sr[n])[4] for n in ("d_AM", "d_AMT", "inter")])
    sAfr = M.series(A, "A", "efr", GS)
    assert (ans(sA), ans(sB), ans(sAfr)) == ("ухудшает", "улучшает оба, уменьшая преимущество", "не различимо")
    # п. 5 на границе равенства: F_fr: a_new = (−1,5; −1,9; −1,6; −2,0) против −2 (повтор 3 — равенство, не «>»); F: a_new ≤ a_old (повторы 0 и 2 — равенство)
    fl = M.expl({"F_fr": sAfr, "F": sA})
    assert fl["up"].tolist() == [True, True, True, False] and fl["down"].tolist() == [True] * 4 and fl["both"].tolist() == [True, True, True, False]
    assert fl["abs"].tolist() == [False] * 4 and fl["all"].tolist() == [False] * 4
    # правило п. 6 по каждой границе отдельно: «ухудшает» от любого ряда; «улучшает» требует обе границы d и границу взаимодействия
    assert M.answer(1.0, -1.0, -1.0) == "ухудшает" and M.answer(-1.0, 1.0, -1.0) == "ухудшает" and M.answer(-1.0, -1.0, 0.0) == "не различимо"
    assert M.answer(-1.0, -1.0, -1.0) == "улучшает оба, уменьшая преимущество" and M.answer(0.0, -1.0, -1.0) == "не различимо"
    # п. 5: «абсолютно лучше для обоих рядов» — оба d < 0 (один — нет)
    z = np.zeros(2)
    one = {"a_new": z, "a_old": z, "d_AM": np.array([-1.0, -1.0]), "d_AMT": np.array([1.0, -1.0])}
    assert M.expl({"F_fr": one, "F": one})["abs"].tolist() == [False, True]
    return A


def check_rows(M):
    A = arrays({"mem": "A", "int": "B", "null": "A", "weak": "B"})
    d = dict(M.rows(A, {"g_s": {"mem": 2.0, "int": 4.0, "weak": 4.0}})[0])
    assert (d["AC.mem.F.answer"], d["AC.mem.F_fr.answer"], d["AC.int.F.answer"]) == ("ухудшает", "не различимо", "улучшает оба, уменьшая преимущество")
    assert d["AC.mem.F_fr.abs.AMT.new.mean"] == pytest.approx(7.5) and d["AC.mem.F.abs.AMT.new.mean"] == 9.0     # F = после слоёв = колонка e


def test_honest_known_answer():
    check_module(real())


def test_rows_end_to_end_known_answer():
    M = real()
    A = arrays({"mem": "A", "int": "B", "null": "A", "weak": "B"})
    out, reps = M.rows(A, {"g_s": {"mem": 2.0, "int": 4.0, "weak": 4.0}})
    d = dict(out)
    assert (d["AC.mem.F.answer"], d["AC.mem.F_fr.answer"], d["AC.int.F.answer"]) == ("ухудшает", "не различимо", "улучшает оба, уменьшая преимущество")
    sA, sAfr = H.series(H.SYN, "A", "F"), H.series(H.SYN, "A", "F_fr")
    o = H.stats_of(sA["d.AM"])
    assert d["AC.mem.F.d_AM.mean"] == o["mean"] and d["AC.mem.F.d_AM.sd"] == pytest.approx(o["sd"]) and d["AC.mem.F.d_AM.ci90_hi"] == pytest.approx(o["hi90"])
    assert d["AC.mem.F.d_AM.frac_lt0"] == o["frac_neg"] and d["AC.mem.F.d_AM.q95"] == pytest.approx(o["q95"])
    assert d["AC.mem.layer.d_AM.mean"] == pytest.approx(float((sA["d.AM"] - sAfr["d.AM"]).mean()))
    assert d["AC.mem.layer.corr_a_new"] == pytest.approx(float(np.corrcoef(sAfr["a.new"], sA["a.new"])[0, 1]))
    assert d["AC.mem.expl.n_up"] == 3 and d["AC.mem.expl.n_down"] == 4 and d["AC.mem.expl.n_both"] == 3 and d["AC.mem.expl.n_abs"] == 0
    assert d["AC.mem.F.abs.AM.old.mean"] == 10.0 and d["AC.mem.F_fr.abs.AMT.new.mean"] == pytest.approx(7.5)


MUT = {
    "sign_a": ('q.update({"a_" + p: e("AMT", p) - e("AM", p) for p in PROCS})', 'q.update({"a_" + p: e("AM", p) - e("AMT", p) for p in PROCS})'),
    "swap_levels": ('LV = (("F_fr", "efr"), ("F", "e"))', 'LV = (("F_fr", "e"), ("F", "efr"))'),
    "ratio_of_means": ('q = {"d_" + k: e(k, "new") - e(k, "old") for k in ("AM", "AMT")}', 'q = {"d_" + k: np.full(len(e(k, "new")), e(k, "new").mean() / e(k, "old").mean() - 1.0) for k in ("AM", "AMT")}'),
    "ddof0": ("mean, sd = float(x.mean()), float(x.std(ddof=1))", "mean, sd = float(x.mean()), float(x.std(ddof=0))"),
    "answer_no_condition": ("hi_d_am < 0 and hi_d_amt < 0 and hi_inter < 0", "hi_d_am < 0 and hi_d_amt < 0"),
    "answer_only_amt": ("if hi_d_amt > 0 or hi_d_am > 0:", "if hi_d_amt > 0:"),
    "drop_last_repeat": ("e = lambda k, p: A[(s, m, k, p)]\n", "e = lambda k, p: A[(s, m, k, p)][:-1]\n"),
    "up_non_strict": ('up, down = fr["a_new"] > fr["a_old"]', 'up, down = fr["a_new"] >= fr["a_old"]'),
    "down_strict": ('f["a_new"] <= f["a_old"]', 'f["a_new"] < f["a_old"]'),
    "abs_one_row": ('ab = (f["d_AM"] < 0) & (f["d_AMT"] < 0)', 'ab = (f["d_AM"] < 0) | (f["d_AMT"] < 0)'),
}


@pytest.mark.parametrize("name", sorted(MUT))
def test_mutation_caught(tmp_path, name):
    M = mutant(tmp_path, *MUT[name])
    with pytest.raises(AssertionError):
        check_module(M)
        check_rows(M)


def test_honest_rows():
    check_rows(real())


def test_expl_n_all_key_unique():
    A = arrays({"mem": "A", "int": "B", "null": "A", "weak": "B"})
    keys = [k for k, _ in real().rows(A, {"g_s": {"mem": 2.0, "int": 4.0, "weak": 4.0}})[0]]
    assert len(keys) == len(set(keys))


def test_mutants_do_not_leak_into_process_state(tmp_path):
    import sys
    mutant(tmp_path, *MUT["sign_a"])
    assert "ac_dx_tab_mut" not in sys.modules
    check_module(real())
