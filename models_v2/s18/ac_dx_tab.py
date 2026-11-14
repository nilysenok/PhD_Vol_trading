"""AC-DX (Ж-271 п. 1): разделение эффектов AL по сохранённым 64 повторам проверочного набора [20261114, 270, 2, r]. Новый счёт не запускается.
Статус: диагностика. Читает только `S_AL_SYN.csv` и ключ `S.AL.SYN` (g_s, q_or, пороги, R) из CHECKPOINT; ничего не пишет.
Определения (как `al_syn.py`): e — потеря против F* своего сценария, меньше — лучше; a(proc) = e(AMT) − e(AM) (> 0 — память по часам активности AM лучше календарной AMT);
share = a / g_s; d_proc(ряд) = e(new) − e(old) (< 0 — новое обучение лучше); взаимодействие = a(new) − a(old); слой: F — после X1/W5 (колонка `e`), F_fr — до слоёв (`efr`)."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "docs/otchety/harj_struct"
SYN, CKPT = H / "S_AL_SYN.csv", ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
INPUTS = (SYN, CKPT, H / "S_AL_SPEC.md", H / "AL_AUDIT.md", H / "S_AL_SYN_VERIFY.md", H / "S_AL_REPORT.md", H / "S_AL_TUNE.csv")
SCENS, PROCS, MET, TOL = ("mem", "int", "null", "weak"), ("old", "new"), ("e", "efr", "q", "qfr"), 1e-12
LV = (("F_fr", "efr"), ("F", "e"))
STATUS = "диагностика (Ж-271), из сохранённых повторов AL"


def tq(R: int) -> float:
    from scipy import stats
    return float(stats.t.ppf(0.95, R - 1))


def ci(x) -> tuple:
    """(mean, sd, hw, lo, hi) — 90 % интервал среднего, t, ddof = 1 (как `al_syn.ci`)."""
    x = np.asarray(x, float)
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    hw = tq(len(x)) * sd / math.sqrt(len(x))
    return mean, sd, hw, mean - hw, mean + hw


def load() -> tuple:
    """(A, Y, par): A[(scen, метрика, ряд, proc)] — массив R повторов; Y — агрегаты CSV; par — g_s, q_or, пороги, R из ключа."""
    par = json.loads(CKPT.read_text(encoding="utf-8"))["S.AL.SYN"]
    R, E, Y = par["R"], {}, {}
    with open(SYN, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        next(rd)
        for k, v, _ in rd:
            p = k.split(".")
            if p[0] == "Y":
                Y[k] = float(v)
            elif p[0] == "S" and len(p) == 6 and p[3] in MET and p[2][0] == "r":
                E.setdefault((p[1], p[3], p[4], p[5]), {})[int(p[2][1:])] = float(v)
    bad = [k for k, d in E.items() if sorted(d) != list(range(R))]
    want = {(s, m, k, p) for s in SCENS for m in MET for k in kinds(s) for p in PROCS}
    if bad or set(E) != want:
        raise SystemExit("AC-DX: неполные повторы: %s" % bad[:3])
    return {k: np.array([d[r] for r in range(R)]) for k, d in E.items()}, Y, par


def kinds(s: str) -> tuple:
    return ("AM", "AMT") if s == "weak" else ("AM", "AMT", "AMP")


def series(A: dict, s: str, m: str, gs: dict) -> dict:
    """Поповторные величины п. 2–3 одного сценария и метрики m (e или efr)."""
    e = lambda k, p: A[(s, m, k, p)]
    q = {"d_" + k: e(k, "new") - e(k, "old") for k in ("AM", "AMT")}
    q.update({"a_" + p: e("AMT", p) - e("AM", p) for p in PROCS})
    q["inter"] = q["a_new"] - q["a_old"]
    if s in gs:
        q.update({"sh_" + p: q["a_" + p] / gs[s] for p in PROCS})
        q["sh_inter"] = q["sh_new"] - q["sh_old"]
    return q


def st(key: str, x, with_ci: bool = True) -> list:
    x = np.asarray(x, float)
    out = [(key + ".mean", float(x.mean())), (key + ".sd", float(x.std(ddof=1))), (key + ".median", float(np.median(x)))]
    out += [(key + ".q%02d" % p, float(np.quantile(x, p / 100))) for p in (5, 25, 75, 95)] + [(key + ".min", float(x.min())), (key + ".max", float(x.max()))]
    if with_ci:
        c = ci(x)
        out += [(key + ".ci90_lo", c[3]), (key + ".ci90_hi", c[4]), (key + ".frac_lt0", float((x < 0).mean())), (key + ".frac_gt0", float((x > 0).mean()))]
    return out


def answer(hi_d_am: float, hi_d_amt: float, hi_inter: float) -> str:
    """Правило п. 6, объявлено до запуска. Верхние границы 90 % интервала среднего."""
    if hi_d_amt > 0 or hi_d_am > 0:
        return "ухудшает"
    if hi_d_am < 0 and hi_d_amt < 0 and hi_inter < 0:
        return "улучшает оба, уменьшая преимущество"
    return "не различимо"


def detail(c_am: tuple, c_amt: tuple, c_int: tuple) -> str:
    """Описание знаков по 90 % интервалам (не правило ответа): c = (mean, sd, hw, lo, hi)."""
    sg = lambda c, neg, pos: neg if c[4] < 0 else pos if c[3] > 0 else "≈0"
    return "AM %s; AMT %s; преимущество активной памяти %s" % (sg(c_am, "лучше", "хуже"), sg(c_amt, "лучше", "хуже"), sg(c_int, "уменьшается", "растёт"))


def expl(sr: dict) -> dict:
    """П. 5: поповторные флаги объяснения проверяющего (установлено на r = 0)."""
    fr, f = sr["F_fr"], sr["F"]
    up, down = fr["a_new"] > fr["a_old"], f["a_new"] <= f["a_old"]
    ab = (f["d_AM"] < 0) & (f["d_AMT"] < 0)
    return dict(up=up, down=down, both=up & down, abs=ab, all=up & down & ab)


def rows(A: dict, par: dict) -> tuple:
    """(строки AC_DX без шапки, словарь поповторных таблиц)."""
    gs, out, reps = par["g_s"], [], {}
    for s in SCENS:
        sr = {lv: series(A, s, m, gs) for lv, m in LV}
        for lv, m in LV:
            for k in kinds(s):
                for p in PROCS:
                    out += st("AC.%s.%s.abs.%s.%s" % (s, lv, k, p), A[(s, m, k, p)], False)
            for name, x in sr[lv].items():
                out += st("AC.%s.%s.%s" % (s, lv, name), x)
            h = {n: ci(sr[lv][n])[4] for n in ("d_AM", "d_AMT", "inter")}
            out.append(("AC.%s.%s.answer" % (s, lv), answer(h["d_AM"], h["d_AMT"], h["inter"])))
            out.append(("AC.%s.%s.answer_detail" % (s, lv), detail(*(ci(sr[lv][n]) for n in ("d_AM", "d_AMT", "inter")))))
        for name in sr["F"]:
            out += st("AC.%s.layer.%s" % (s, name), sr["F"][name] - sr["F_fr"][name])
        out += [("AC.%s.layer.corr_%s" % (s, n), float(np.corrcoef(sr["F_fr"][n], sr["F"][n])[0, 1])) for n in ("a_new", "a_old")]
        fl = expl(sr)
        out += [("AC.%s.expl.n_reps" % s, float(len(fl["up"])))] + [("AC.%s.expl.n_%s" % (s, n), float(fl[n].sum())) for n in ("up", "down", "both", "abs", "all")]
        reps[s] = dict(sr=sr, fl=fl)
    return out, reps


def reps_table(reps: dict, R: int) -> tuple:
    cols = ["scen", "r"]
    for lv, _ in LV:
        cols += ["%s_%s" % (n, lv) for n in ("a_old", "a_new", "inter", "d_AM", "d_AMT")]
    cols += ["a_up_before", "a_down_after", "expl_both", "abs_better_both_F", "expl_and_abs"]
    body = []
    for s in SCENS:
        sr, fl = reps[s]["sr"], reps[s]["fl"]
        for r in range(R):
            v = [repr(float(sr[lv][n][r])) for lv, _ in LV for n in ("a_old", "a_new", "inter", "d_AM", "d_AMT")]
            body.append([s, str(r)] + v + [str(int(fl[n][r])) for n in ("up", "down", "both", "abs", "all")])
    return cols, body


def y_mine(A: dict, par: dict) -> dict:
    """Агрегаты `Y.*` из поповторных строк — независимо от `al_syn.derive` (G1)."""
    gs, R, mine = par["g_s"], par["R"], {}

    def put(name, x):
        mine.update({"%s.%s" % (name, a): v for a, v in zip(("mean", "sd", "hw", "lo", "hi"), ci(x))})
    sh = lambda s, p, m: (A[(s, m, "AMT", p)] - A[(s, m, "AM", p)]) / gs[s]
    for s in ("mem", "int", "weak"):
        for p in PROCS:
            for m in MET:
                put("Y.%s.%s.share_%s" % (s, p, m), sh(s, p, m))
            put("Y.%s.%s.d_AM_AMT_e" % (s, p), A[(s, "e", "AM", p)] - A[(s, "e", "AMT", p)])
    for s in ("mem", "int"):
        put("Y.%s.new_minus_old.share_e" % s, sh(s, "new", "e") - sh(s, "old", "e"))
    put("Y.mem.new.d_AM_AMP_e", A[("mem", "e", "AM", "new")] - A[("mem", "e", "AMP", "new")])
    for k in ("AM", "AMT"):
        c = float(np.mean(A[("null", "e", k, "new")] - A[("null", "e", k, "old")]))
        mine["Y.null.cost_e_new_minus_old." + k], mine["Y.null.cost_pct_Qor." + k] = c, 100 * c / par["q_or"]
    qm = lambda k: float(np.mean(A[("null", "q", k, "new")]))
    v_amt, v_amp = 100 * (qm("AM") - qm("AMT")) / qm("AMT"), 100 * (qm("AMP") - qm("AMT")) / qm("AMT")
    mine["Y.null.dq_new_AM_ALT_pct"], mine["Y.null.dq_new_AMP_ALT_pct"] = v_amt, v_amp
    for k in ("AM", "AMP"):
        put("Y.null.dq_new_%s_ALT_pct_perrep" % k, 100 * (A[("null", "q", k, "new")] - A[("null", "q", "AMT", "new")]) / A[("null", "q", "AMT", "new")])
    th = par["thresholds"]
    a = mine["Y.mem.new.share_e.lo"] >= th["share_min"] and mine["Y.mem.new.d_AM_AMP_e.hi"] < 0
    ap, v = mine["Y.int.new.share_e.lo"] >= th["share_min"], v_amt >= th["null_min_pct"] and v_amp >= th["null_min_pct"]
    mine.update({"Y.pass_a": float(a), "Y.pass_a1": float(ap), "Y.pass_v": float(v), "Y.admitted": float(a and ap and v)})
    for (s, m, k, p), x in A.items():
        mine["Y.%s.%s.%s.%s.mean" % (s, m, k, p)], mine["Y.%s.%s.%s.%s.sd" % (s, m, k, p)] = float(x.mean()), float(x.std(ddof=1))
    return mine


def g1(A: dict, Y: dict, par: dict) -> tuple:
    """Сверка Y.* до 1e-12; иначе стоп (п. 7). Возвращает (число ключей, max|Δ|)."""
    mine, mx = y_mine(A, par), 0.0
    for k, v in mine.items():
        if k not in Y:
            raise SystemExit("AC-DX G1: ключа %s нет в CSV" % k)
        mx = max(mx, abs(v - Y[k]))
    if mx > TOL:
        raise SystemExit("AC-DX G1: расхождение %.3e > 1e-12 — стоп" % mx)
    return len(mine), mx
