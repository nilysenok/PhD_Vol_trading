"""S-AC-DOC (S_AC_SPEC разд. 8.3–8.4; ADD разд. 3–4; гейты D.G1, A.G4, A.G5), тестировщик: первая строка — пометка 8.3, вторая — «сохраняется ли польза …: <ответ> — <код и результат>», фраза Ж-272 третьей строкой ровно при better(i) ∧ better(ii) ∧ ¬better(iii-н)
(мутанты AC-M28), абзац ограничений: 8 чисел из ключей `S_AL_SYN.csv` и `AC_DX.csv` (AC-M30; числа не вписаны, № 151), таблица (i)–(iii-н) — знак и база известным ответом (AC-M31), запреты 8.3 сканером, отчёт ветки 0п / 0д без реальных рядов собирается из ключей.
Только чтение входов (S_AL_SYN.csv, AC_DX.csv читаются; боевые CHECKPOINT, реестр, S_AC_*, AC/ не трогаются); мутанты — копии `ac_doc_sec.py` / `ac_doc.py`."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import s18_ac_eval_helpers as H
from models_v2.s18 import ac_doc as DOC
from models_v2.s18 import ac_doc_sec as SEC
from models_v2.s18 import ac_eval as E
from models_v2.s18 import ac_eval_cfg as C
from models_v2.s18 import ac_eval_dec0 as D0
from models_v2.s18 import ac_eval_gd as GD
from models_v2.s18 import ac_eval_tab as T
from models_v2.s18 import ac_spec_chk as SPEC

HS = Path(DOC.HS)
ADD_NUMBERS = (-0.0210570, -0.127704, 0.0855898, 0.000153863, 0.000141654, -0.00000510666, -0.0000309703, 0.0000207569)                          # ADD разд. 3 (значения ключей)


def limit_numbers(t):
    tail = t[t.index("share_e,new на F"):t.index("Результат AL сохранён")]
    return [float(x.replace(",", ".").replace("−", "-")) for x in re.findall(r"−?\d+,\d+", tail)]


FORBIDDEN = ("эквивалентно", "параметры восстановлены", "независимое подтверждение", "подтверждает на независимых")


def kv(name):
    t = pd.read_csv(HS / name)
    return dict(zip(t["key"], t["value"]))


def real():
    return kv("S_AL_SYN.csv"), kv("AC_DX.csv")


def test_limits_paragraph_has_eight_numbers_equal_to_keys_known_answer():
    al, dx = real()
    t = SEC.limits_text(al, dx)
    got = limit_numbers(t)
    assert len(got) == 8 and got == pytest.approx(list(ADD_NUMBERS), rel=1e-5)                 # 8 чисел абзаца ADD разд. 3 в порядке таблицы
    assert "θ* = (0,3; 0,3; 0; 0; 0; 0)" in t and "AL-DEC-0д" in t and "в допуск не входит" in t and "d(AM)" in t and "a(new)" in t
    for (_, k), x in zip(SEC.LIMIT_KEYS, got):                                                # каждое число равно своему ключу до отображаемой точности (6 знаков)
        assert x == pytest.approx(float((al if k.startswith("Y.") else dx)[k]), rel=1e-4)
    assert [k for _, k in SEC.LIMIT_KEYS] == ["Y.weak.new.share_e.mean", "Y.weak.new.share_e.lo", "Y.weak.new.share_e.hi", "AC.weak.F.d_AM.mean", "AC.weak.F.d_AMT.mean", "AC.weak.F.a_new.mean", "AC.weak.F.a_new.ci90_lo", "AC.weak.F.a_new.ci90_hi"]


def test_limits_numbers_come_from_keys_not_from_generator():                                # № 151 / AC-M30: подмена ключей меняет текст
    al, dx = real()
    al2, dx2 = dict(al), dict(dx)
    al2["Y.weak.new.share_e.mean"], dx2["AC.weak.F.a_new.ci90_hi"] = 0.1234567, 0.7654321
    t = SEC.limits_text(al2, dx2)
    got = limit_numbers(t)
    assert got[0] == pytest.approx(0.1234567, rel=1e-5) and got[7] == pytest.approx(0.7654321, rel=1e-5) and got[1:7] == pytest.approx(list(ADD_NUMBERS[1:7]), rel=1e-5)


def test_mutation_number_typed_into_generator_is_caught(tmp_path):                         # AC-M30: число вписано в генератор — подмена ключа его не меняет
    al, dx = real()
    m = H.mutant(SEC, tmp_path, ("    f = lambda t, k: fmt(t[k])  # noqa: E731\n", '    f = lambda t, k: "−0,021057" if k == "Y.weak.new.share_e.mean" else fmt(t[k])  # noqa: E731\n'))
    al2 = dict(al, **{"Y.weak.new.share_e.mean": 0.5})
    assert limit_numbers(SEC.limits_text(al2, dx))[0] == pytest.approx(0.5) and limit_numbers(m.limits_text(al2, dx))[0] == pytest.approx(-0.021057)


def test_mutation_keys_swapped_is_caught(tmp_path):
    m = H.mutant(SEC, tmp_path, ('("S_AL_SYN.csv", "Y.weak.new.share_e.mean"), ("S_AL_SYN.csv", "Y.weak.new.share_e.lo"),', '("S_AL_SYN.csv", "Y.weak.new.share_e.lo"), ("S_AL_SYN.csv", "Y.weak.new.share_e.mean"),'))
    al, dx = real()
    assert limit_numbers(m.limits_text(al, dx)) != pytest.approx(list(ADD_NUMBERS), rel=1e-5) and limit_numbers(SEC.limits_text(al, dx)) == pytest.approx(list(ADD_NUMBERS), rel=1e-5)


# ---- строки отчёта ----
def _d(st=None, ans="да", code="AC-DEC-1", pilot=True, text="результат. Следующий шаг: шаг"):
    dec = pd.DataFrame([dict(id="AC-DEC", value=code, text=text), dict(id="ответ Ж-271", value=ans, text="")]).set_index("id")
    return dict(dec=dec, pilot=pilot, st=st)


def _st(i, ii, iii):
    rows = [dict(kind="main", hypothesis="S-ACT|S-RCK", delta_pct=i[0], p_holm_N=i[1], p_spa_c=np.nan), dict(kind="main", hypothesis="%s|S-ACO" % T.AC, delta_pct=ii[0], p_holm_N=ii[1], p_spa_c=np.nan),
            dict(kind="main", hypothesis="%s|S-ACT" % T.AC, delta_pct=iii[0], p_holm_N=iii[1], p_spa_c=iii[2])]
    return pd.DataFrame(rows)


GRID = [((si * 1e-3, pi), (sii * 1e-3, pii), (siii * 1e-3, *piii)) for si in (-1, 1) for pi in (0.01, 0.2) for sii in (-1, 1) for pii in (0.01, 0.2) for siii in (-1, 1) for piii in ((0.01, 0.01), (0.01, 0.2), (0.2, 0.01))]


def test_first_two_lines_and_phrase_after_second_iff_phrase_ref():                           # A.G4: на всех 192 сочетаниях текст содержит фразу ⇔ phrase_ref
    yes = 0
    for i, ii, iii in GRID:
        L = DOC.lines2(_d(_st(i, ii, iii)))
        want = SPEC.phrase_ref(i, ii, iii)
        assert L[0] == E.MARK and L[1] == "%s: да — AC-DEC-1: результат. Следующий шаг: шаг" % D0.QUESTION
        assert (GD.PHRASE in "\n".join(L)) == want and (L[2] == "Разложение (Ж-272): %s." % GD.PHRASE) == want and L[-1] == ""
        yes += want
    assert 0 < yes < len(GRID)


def test_no_phrase_without_pilot():
    L = DOC.lines2(_d(pilot=False, ans="не проверено", code="AC-DEC-0п"))
    assert GD.PHRASE not in "\n".join(L) and L[1].startswith(D0.QUESTION + ": не проверено — AC-DEC-0п: ")


@pytest.mark.parametrize("pair", [('    return ["Разложение (Ж-272): %s." % GD.PHRASE] if GD.phrase(st) else []', '    return ["Разложение (Ж-272): %s." % GD.PHRASE] if not GD.phrase(st) else []'),
                                  ('    return ["Разложение (Ж-272): %s." % GD.PHRASE] if GD.phrase(st) else []', '    return ["Разложение (Ж-272): %s." % GD.PHRASE]'),
                                  ('    return ["Разложение (Ж-272): %s." % GD.PHRASE] if GD.phrase(st) else []', "    return []")])
def test_mutation_phrase_block_is_caught(tmp_path, pair):                                   # AC-M28
    m = H.mutant(SEC, tmp_path, pair)
    assert any((GD.PHRASE in "".join(m.phrase_block(_st(*c)))) != SPEC.phrase_ref(*c) for c in GRID)


def test_mutation_phrase_not_third_line_is_caught(tmp_path):
    m = H.mutant(DOC, tmp_path, ('    return L + (S.phrase_block(d["st"]) if d["pilot"] else []) + [""]', '    return (S.phrase_block(d["st"]) if d["pilot"] else []) + L + [""]'))
    c = next(c for c in GRID if SPEC.phrase_ref(*c))
    assert m.lines2(_d(_st(*c)))[2] != DOC.lines2(_d(_st(*c)))[2] and DOC.lines2(_d(_st(*c)))[2].startswith("Разложение")


# ---- таблица (i)–(iii-н): знак и база известным ответом ----
@pytest.fixture(scope="module")
def stats_world():
    tp, ls = H.dates(), H.synth_losses()
    act = np.asarray(tp >= pd.Timestamp(C.ACTIVE_FROM))
    return T.stats(None, tp, ls, T.spa_blocks(ls), 881, 3467, act)


def test_sec_2x2_rows_signs_bases_and_wording(stats_world):
    d = dict(st=stats_world, cp={"S.AC.eval": dict(n_holm=881)})
    L = SEC.sec_2x2(d)
    rows = [[c.strip() for c in ln.split("|")[1:-1]] for ln in L if (ln.startswith("| (") or ln.startswith("| I (H-AC3")) and "---" not in ln]
    by = {r[0].split(":")[0]: r for r in rows}
    assert set(by) == {"(i)", "(ii)", "(iii-о)", "(iii-н)", "I (H-AC3)"}
    for lab, base, delta in (("(i)", "S-RCK", -2.0), ("(ii)", "S-ACO", 100 * (0.95 / 1.01 - 1)), ("(iii-о)", "S-RCK", 1.0), ("(iii-н)", "S-ACT", 100 * (0.95 / 0.98 - 1))):
        r = by[lab]
        assert r[1] == base and r[2] == C.num(delta, "%+.4f") and (not r[7].startswith("численно не лучше")) == (delta < 0) and (r[6] == "—") == (lab != "(iii-н)")
    assert "N = 881" in L[0] and by["I (H-AC3)"][1] == "Q(S-ACT) (база процентов)" and by["I (H-AC3)"][7].startswith("I < 0: взаимодействие в пользу новой процедуры с часами") and by["I (H-AC3)"][2] == C.num(100 * (0.95 - 0.98 - 0.01) / 0.98, "%+.4f")


def test_mutation_sign_in_row_is_caught(stats_world, tmp_path):
    m = H.mutant(SEC, tmp_path, ('num(r["delta_pct"], "%+.4f"), "[%s; %s]" % (num(r["lo90"], "%+.4f"), num(r["hi90"], "%+.4f")), num(r["p_dm"], "%.4g")', 'num(-r["delta_pct"], "%+.4f"), "[%s; %s]" % (num(r["lo90"], "%+.4f"), num(r["hi90"], "%+.4f")), num(r["p_dm"], "%.4g")'))
    d = dict(st=stats_world, cp={"S.AC.eval": dict(n_holm=881)})
    assert m.sec_2x2(d) != SEC.sec_2x2(d)


def test_mutation_verdict_not_from_delta_is_caught(stats_world, tmp_path):                  # AC-M19: формулировка не сверена с Δ
    m = H.mutant(SEC, tmp_path, ('else T.verdict(r["delta_pct"], r["p_holm_N"], None if not T.need_spa(r["series"], r["base"]) else r["p_spa_c"], r["base"])]', 'else "лучше " + r["base"] + "; подтверждено"]'))
    d = dict(st=stats_world, cp={"S.AC.eval": dict(n_holm=881)})
    assert m.sec_2x2(d) != SEC.sec_2x2(d)


def test_row_wording_follows_p_holm_and_spa(stats_world):
    r = GD._r(stats_world, T.AC, "S-ACT")
    row = SEC._row(r)
    assert row[7] == T.verdict(r["delta_pct"], r["p_holm_N"], r["p_spa_c"], "S-ACT") and row[6] == C.num(r["p_spa_c"], "%.4g")
    r2 = r.copy()
    r2["p_holm_N"] = 0.2
    assert SEC._row(r2)[7].startswith("численно лучше S-ACT; не подтверждено")


# ---- отчёт веток без реальных рядов: из ключей; запреты 8.3 ----
@pytest.mark.parametrize("branch", ["0p", "0d"])
def test_report_for_failed_admission_built_from_keys_and_forbidden_phrases_absent(tmp_path, branch):
    c, rep = H.checkpoint(tmp_path, branch)
    E.write(rep, c)
    d = DOC.load(rep, c, trials=tmp_path / "ALL_TRIALS.csv")
    txt = DOC.build(d)
    L = txt.split("\n")
    assert L[0] == E.MARK and L[1].startswith(D0.QUESTION + ": не проверено — AC-DEC-0") and GD.PHRASE not in txt
    heads = [ln for ln in L if ln.startswith("## ")]
    assert [h.split(". ", 1)[1] for h in heads] == list(DOC.HEADS[branch]) and "Пилот не запускался" in txt and "N не вырос" in txt and "N = 877 (до регистрации 877)" in txt
    assert limit_numbers(txt) == pytest.approx(list(ADD_NUMBERS), rel=1e-5) and "S-RCK не заменяется без решения владельца" in txt
    low = txt.replace("не независимое подтверждение", "")
    assert not any(f in low for f in FORBIDDEN) and "подтверждено" not in low.replace("не подтверждено", "").replace("подтверждено» только", "")
    assert ("0,00012" in txt) == (branch == "0p")                                              # число g_full из ключа S.AC.OR (ветка 0п)


def test_report_0d_numbers_follow_keys(tmp_path):
    c, rep = H.checkpoint(tmp_path, "0d")
    E.write(rep, c)
    t1 = DOC.current(rep, c, trials=tmp_path / "ALL_TRIALS.csv")
    k = H.json.loads(Path(c).read_text(encoding="utf-8"))
    k[C.SYN]["R"] = 77
    H.dump(c, k)
    t2 = DOC.current(rep, c, trials=tmp_path / "ALL_TRIALS.csv")
    assert "R = 64" in t1 and "R = 77" in t2 and t1 != t2


def test_mutation_report_hardcoded_limits_is_caught(tmp_path):
    m = H.mutant(SEC, tmp_path, ('    L = [limits_text(d["al"], d["dx"]), ""]', '    L = [limits_text(d["al"], d["dx"]).replace(fmt(d["al"]["Y.weak.new.share_e.mean"]), "−0,0210570"), ""]'))
    al, dx = real()
    al2 = dict(al, **{"Y.weak.new.share_e.mean": 0.5})
    d = dict(al=al2, dx=dx, cp={})
    assert limit_numbers(SEC.sec_limits(d)[0])[0] == pytest.approx(0.5) and limit_numbers(m.sec_limits(d)[0])[0] == pytest.approx(-0.0210570, rel=1e-4)
