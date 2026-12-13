"""AC-DX-T (Ж-271 п. 1): независимый оракул диагностики по контракту `docs/zadaniya/2026-11-14_ac_dx_kodir.md` (часть 1, п. 1–7), без импорта кода автора.
Вход — плоские числа повторов F[(scen, r)] = {"e.AM.old": …, "efr.AMT.new": …} (формат строк `S.<scen>.r<r>.<k>` в S_AL_SYN.csv).
`variant` — подложенная ошибка: sign_a, swap (F ↔ F_fr), ratio (отношение средних вместо поповторной разности), ddof0, drop_rep (пропуск повтора); `cond=False` — правило ответа без условия на a(new) − a(old).
Ничего не пишет."""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HS = ROOT / "docs/otchety/harj_struct"
LEVELS = {"F": "e", "F_fr": "efr"}
T95 = {3: 2.3533634348018264}


def t95(n):
    from scipy import stats
    return T95.get(n - 1) or float(stats.t.ppf(0.95, n - 1))


def load_reps(path=None) -> dict:
    df = pd.read_csv(path or HS / "S_AL_SYN.csv", dtype=str)
    out = {}
    for k, v, _ in df.itertuples(index=False):
        p = k.split(".")
        if p[0] == "S" and len(p) > 3 and p[2][0] == "r" and p[2][1:].isdigit():
            out.setdefault((p[1], int(p[2][1:])), {})[".".join(p[3:])] = float(v)
    return out


def stats_of(x, ddof=1) -> dict:
    x = np.asarray(x, float)
    sd = float(x.std(ddof=ddof))
    hw = t95(len(x)) * sd / math.sqrt(len(x))
    q = np.quantile(x, [0.05, 0.25, 0.75, 0.95])
    return dict(mean=float(x.mean()), sd=sd, median=float(np.median(x)), q05=float(q[0]), q25=float(q[1]), q75=float(q[2]), q95=float(q[3]),
                min=float(x.min()), max=float(x.max()), hi90=float(x.mean() + hw), lo90=float(x.mean() - hw), frac_neg=float((x < 0).mean()), frac_pos=float((x > 0).mean()))


def series(F: dict, scen: str, level: str, variant=None) -> dict:
    lv = LEVELS[{"F": "F_fr", "F_fr": "F"}[level]] if variant == "swap" else LEVELS[level]
    rs = sorted(r for (s, r) in F if s == scen)
    if variant == "drop_rep":
        rs = rs[:-1]
    e = lambda k, p: np.array([F[(scen, r)]["%s.%s.%s" % (lv, k, p)] for r in rs])
    out = {}
    for k in ("AM", "AMT"):
        out["d." + k] = e(k, "new") - e(k, "old")
        if variant == "ratio":
            out["d." + k] = np.full(len(rs), e(k, "new").mean() / e(k, "old").mean() - 1.0)
    for p in ("old", "new"):
        out["a." + p] = (e("AM", p) - e("AMT", p)) if variant == "sign_a" else (e("AMT", p) - e("AM", p))
    out["inter"] = out["a.new"] - out["a.old"]
    return out


def answer(s: dict, variant=None, cond=True) -> str:
    ddof = 0 if variant == "ddof0" else 1
    hi = lambda x: stats_of(x, ddof)["hi90"]
    if hi(s["d.AMT"]) > 0 or hi(s["d.AM"]) > 0:
        return "ухудшает"
    if hi(s["d.AM"]) < 0 and hi(s["d.AMT"]) < 0 and (hi(s["inter"]) < 0 or not cond):
        return "улучшает оба, уменьшая преимущество"
    return "не различимо"


# 2 сценария × 4 повтора, числа заданы руками (ответы выписаны в тесте независимо)
def mk(table: dict) -> dict:
    F = {}
    for (scen, lv), cols in table.items():
        for k, v in cols.items():
            for r, x in enumerate(v):
                F.setdefault((scen, r), {})["%s.%s" % (LEVELS[lv], k)] = x
    return F


SYN = mk({
    ("A", "F"): {"AM.old": [10] * 4, "AM.new": [11, 12, 11, 12], "AMT.old": [8] * 4, "AMT.new": [9] * 4},
    ("A", "F_fr"): {"AM.old": [10] * 4, "AM.new": [9, 9.5, 9, 9.5], "AMT.old": [8] * 4, "AMT.new": [7.5, 7.6, 7.4, 7.5]},
    ("B", "F"): {"AM.old": [10] * 4, "AM.new": [9, 8.8, 9.2, 9], "AMT.old": [12] * 4, "AMT.new": [9.5, 9.4, 9.6, 9.5]},
    ("B", "F_fr"): {"AM.old": [10] * 4, "AM.new": [9.5, 10.5, 9.7, 10.4], "AMT.old": [8] * 4, "AMT.new": [8.5, 7.4, 8.4, 7.5]},
})
