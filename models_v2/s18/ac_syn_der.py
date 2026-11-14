"""S-AC, лист AC-SYN (`S_AC_SPEC.md` разд. 5.8; `S_AC_SPEC_ADD.md` разд. 2): производные строки допуска и диагностик из плоских чисел повторов. Чистые функции, без чтения данных.
admitted = (а) ∧ (а′) ∧ (в): `al_syn.verdict` получает ТОЛЬКО числа уровня Б S-mem′, S-int′, S-null′; S-weak′, S-rob′ и уровень А — «диагностика» (AC-M4, AC-M26).
Знаменатель share — `gd` из `S.AC.OR` (ḡ_full — Б, ḡ_A — А), не по повтору (AC-M24)."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import al_syn as AS

SCENS, PROCS = ("mem", "int", "null", "rob", "weak"), AS.PROCS
SHARE_MIN, NULL_MIN = AS.SHARE_MIN, AS.NULL_MIN
LV = {"mem": {"B": ("AM", "AMT", "AMP"), "A": ("AM", "AMT")}, "int": {"B": ("AM", "AMT", "AMP"), "A": ("AM", "AMT")}, "null": {"B": ("AM", "AMT", "AMP")},
      "rob": {"B": ("AM", "AMT")}, "weak": {"B": ("AM", "AMT"), "A": ("AM", "AMT")}}
DIAG, WEAK, ADM = "диагностика", "диагностика (Ж-272)", "допуск"


def _share(F: dict, gd: dict, s: str, lv: str, p: str, m: str, R: int) -> list:
    return [(F[(s, r)]["%s.%s.AMT.%s" % (m, lv, p)] - F[(s, r)]["%s.%s.AM.%s" % (m, lv, p)]) / gd[(s, lv)] for r in range(R)]


def _shares(F: dict, gd: dict, s: str, lv: str, R: int, st0: str) -> list:
    """share (е, efr) по процедурам, доли знаков и квантили (д)."""
    rows = []
    for p in PROCS:
        for m in ("e", "efr"):
            rows += AS.ci_rows("Y.%s.%s.%s.share_%s" % (s, lv, p, m), _share(F, gd, s, lv, p, m, R), ADM if (s in ("mem", "int") and lv == "B" and p == "new" and m == "e") else st0)
        x = _share(F, gd, s, lv, p, "e", R)
        rows += [("Y.%s.%s.%s.share_pos_frac" % (s, lv, p), float(np.mean(np.array(x) > 0)), st0)]
        rows += [("Y.%s.%s.%s.share_q%02d" % (s, lv, p, q), float(np.quantile(x, q / 100)), st0) for q in (5, 50, 95)]
    return rows


def _two_by_two(F: dict, s: str, lv: str, R: int, st0: str) -> list:
    """(д) эффект обучения, добавочный эффект часов, взаимодействие; (а) Δe(AM − AMP) — допуск только для S-mem′ на Б."""
    e = lambda k, p: np.array([F[(s, r)]["e.%s.%s.%s" % (lv, k, p)] for r in range(R)])
    rows = [x for k in ("AM", "AMT") for x in AS.ci_rows("Y.%s.%s.d_%s_new_minus_old_e" % (s, lv, k), e(k, "new") - e(k, "old"), st0)]
    a = {p: e("AMT", p) - e("AM", p) for p in PROCS}
    rows += [x for p in PROCS for x in AS.ci_rows("Y.%s.%s.%s.a_clock_e" % (s, lv, p), a[p], st0)] + AS.ci_rows("Y.%s.%s.interaction_e" % (s, lv), a["new"] - a["old"], st0)
    if "AMP" in LV[s][lv]:
        rows += AS.ci_rows("Y.%s.%s.new.d_AM_AMP_e" % (s, lv), e("AM", "new") - e("AMP", "new"), ADM if (s, lv) == ("mem", "B") else DIAG)
    return rows


def derive(F: dict, R: int, gd: dict) -> list:
    """Строки (key, value, status). F — плоские числа повторов {(сценарий, r): {ключ: число}}."""
    rs, rows = range(R), []
    for s in SCENS:
        for lv in LV[s]:
            st0 = WEAK if s == "weak" else DIAG
            rows += (_shares(F, gd, s, lv, R, st0) if (s, lv) in gd else []) + _two_by_two(F, s, lv, R, st0)
    q = lambda k: float(np.mean([F[("null", r)]["q.B.%s.new" % k] for r in rs]))
    v_amt, v_amp = 100 * (q("AM") - q("AMT")) / q("AMT"), 100 * (q("AMP") - q("AMT")) / q("AMT")                 # (в) как `al_syn.derive`: 100·(mean Q − mean Q_AMT)/mean Q_AMT
    rows += [("Y.null.B.dq_new_AM_AMT_pct", v_amt, ADM), ("Y.null.B.dq_new_AMP_AMT_pct", v_amp, ADM)]
    d = dict((a, b) for a, b, _ in rows)
    rows.append(("Y.rob.B.new.crit_a1_lo_ge_share_min", float(d["Y.rob.B.new.share_e.lo"] >= SHARE_MIN), DIAG))     # (е): печатается, в admitted не входит
    vd = AS.verdict(d["Y.mem.B.new.share_e.lo"], d["Y.mem.B.new.d_AM_AMP_e.hi"], d["Y.int.B.new.share_e.lo"], v_amt, v_amp)
    rows += [("Y.pass_a", float(vd["a"]), ADM), ("Y.pass_a1", float(vd["ap"]), ADM), ("Y.pass_v", float(vd["v"]), ADM), ("Y.admitted", float(vd["admitted"]), ADM)]
    for s in SCENS:                                                                                                  # (ж) параметры и средние по повторам
        st0 = WEAK if s == "weak" else DIAG
        for k in sorted(k for k in F[(s, 0)] if k.split(".")[0] in ("tf", "chg", "gam_c", "gam_p") or k.startswith("lam_")):
            rows.append(("Y.%s.%s" % (s, k), float(np.mean([F[(s, r)][k] for r in rs])), st0))
        for k in sorted(k for k in F[(s, 0)] if k.split(".")[0] in ("e", "efr", "q", "qfr")):
            rows += [("Y.%s.%s.%s" % (s, k, a), b, st0) for a, b in zip(("mean", "sd"), AS.ci([F[(s, r)][k] for r in rs])[:2])]
    return rows
