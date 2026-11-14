"""AMD-4 (Ж-269 п. 2; `docs/otchety/harj_struct/AMD_PLAN.md`, разд. 3–5): сводка лестницы из `reps.parquet` → `AMD_LADDER.csv` (key, value, status).
Статус: DIAGNOSTIC. Реестр отбора, CHECKPOINT не затрагиваются; реальная RV не читается (сторож `amd_guard`). Правило отнесения разд. 5 — как записано, не меняется после счёта.
Публичное API: `build() -> [(key, value, status)]`; `render(rows) -> str`; `repro(df, gs) -> [(key, моё, прежнее)]` (L4 = L3 на уровне F против `S_AM_SYN.csv`, допуск 0);
`stat(d, delta) -> (mean, se, lo, hi, вердикт)`; `ladder(S)` — разности ступеней (причины 1–5); `main_cause(D)`.
Запуск: `python3 -W ignore -m models_v2.s18.amd_tab --write | --check-repro | --check` (`--check` только читает)."""
from __future__ import annotations

from models_v2.s18 import amd_guard as G

G.install()     # первой строкой входа, до любого чтения parquet

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPS_P = ROOT / "data/regen/harj_struct/AMD/reps.parquet"
H = ROOT / "docs/otchety/harj_struct"
OUT, SYN, REPORT = H / "AMD_LADDER.csv", H / "S_AM_SYN.csv", H / "AMD_REPORT.md"
WATCH = (OUT, REPS_P, REPORT, ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv")
T95, DELTA, NREP = 1.895, 0.10, 8        # разд. 5: t_{0,95} при 7 степенях свободы; δ = 0,10
SHARE_POP, FISHER = 0.963, (0.37, 0.56)  # разд. 2.4, 2.2 плана (константы плана до счёта лестницы)
ORDER = ("L0", "L1", "L2", "L3", "P1", "D-l1", "D-l2", "D-m", "D-tie")
LV = {"fr": "Q_fr", "x1": "Q_x1", "F": "Q_F"}
LAD = {"L0": ("L0", "fr"), "L1": ("L1", "fr"), "L2": ("L2", "fr"), "L3": ("L3", "fr"), "L4": ("L3", "F")}
CAUSES = ("priznaki", "funkciya", "lambda", "pravilo", "sloi")
SCEN = ("mem", "null")


def stat(d, delta: float = DELTA) -> tuple:
    d = np.asarray(d, float)
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    lo, hi = m - T95 * se, m + T95 * se
    if m >= delta and lo > 0:
        v = "подавляет"
    elif m <= -delta and hi < 0:
        v = "компенсирует"
    elif lo > -delta and hi < delta:
        v = "не подавляет"
    else:
        v = "не различимо"
    return m, se, lo, hi, v


def ladder(S: dict) -> list:
    """Причины 1–5: признаки (против потолка), функция, λ, правило, слои; D = share(s) − share(s+1)."""
    return [SHARE_POP - S["L0"], S["L0"] - S["L1"], S["L1"] - S["L2"], S["L2"] - S["L3"], S["L3"] - S["L4"]]


def main_cause(D: list) -> str:
    st = [stat(d) for d in D]
    sup = sorted((i for i in range(5) if st[i][4] == "подавляет"), key=lambda i: -st[i][0])
    if not sup:
        return "нет ступени «подавляет»"
    if len(sup) > 1:
        _, _, lo, hi, _ = stat(D[sup[0]] - D[sup[1]])
        if lo <= 0 <= hi:
            return "%s+%s (главные, неразличимые между собой)" % (CAUSES[sup[0]], CAUSES[sup[1]])
    return CAUSES[sup[0]]


class Tab:
    def __init__(self, df: pd.DataFrame, gs: float):
        self.gs = gs
        self.T = {k: g.sort_values("r") for k, g in df.groupby(["step", "scen", "kind"])}
        if set(k[0] for k in self.T) != set(ORDER) or any(len(g) != NREP for g in self.T.values()):
            raise SystemExit("amd_tab: состав reps.parquet не 9 ступеней × 2 × 2 × 8")

    def col(self, st, sc, kd, c) -> np.ndarray:
        return self.T[(st, sc, kd)][c].to_numpy(float)

    def share(self, st, lv, sc) -> np.ndarray:
        return (self.col(st, sc, "AMT", LV[lv]) - self.col(st, sc, "AM", LV[lv])) / self.gs

    def share_m(self, st, lv, sc) -> float:     # отношение средних, как `am_syn.rows_of`
        return float((self.col(st, sc, "AMT", LV[lv]).mean() - self.col(st, sc, "AM", LV[lv]).mean()) / self.gs)

    def S(self, sc) -> dict:
        return {n: self.share(s, lv, sc) for n, (s, lv) in LAD.items()}

    def G(self, sc, c) -> dict:
        return {n: self.col(s, sc, "AM", c) for n, (s, _) in LAD.items()}


def lam_mode(df: pd.DataFrame) -> float:
    cnt: dict = {}
    for v in df[(df["step"] == "L3") & (df["scen"] == "mem") & (df["kind"] == "AM")]["lam_star"]:
        for lam in json.loads(v):
            cnt[lam] = cnt.get(lam, 0) + 1
    top = max(cnt.values())
    return float(max(k for k, v in cnt.items() if v == top))


def repro(df: pd.DataFrame, gs: float) -> list:
    syn = pd.read_csv(SYN, dtype=str).set_index("key")["value"]
    t = Tab(df, gs)
    out, q = [], {}
    for sc in SCEN:
        for kd in ("AM", "AMT"):
            q[sc, kd] = t.col("L3", sc, kd, "Q_F")
            out += [("S.%s.%s.Q" % (sc, kd), float(q[sc, kd].mean())), ("S.%s.%s.Qfr" % (sc, kd), float(t.col("L3", sc, kd, "Q_fr").mean()))]
        qt = q[sc, "AMT"].mean()
        out.append(("S.%s.AM.dq_pct" % sc, float(100 * (q[sc, "AM"].mean() - qt) / qt)))
        th = [json.loads(v) for v in t.T[("L3", sc, "AM")]["theta_last"]]
        out += [("S.%s.AM.theta_last.%s" % (sc, p), float(np.mean([x[p] for x in th]))) for p in th[0]]
    out.append(("S.mem.AM.share_s", float((q["mem", "AMT"].mean() - q["mem", "AM"].mean()) / gs)))
    return [(k, v, float(syn[k])) for k, v in out]


def build() -> list:    # xtask: длинная — одна сводка в одном месте; файл > 200 строк по той же причине (разбиение по ключам ухудшит сверку с таблицей)
    df = pd.read_parquet(REPS_P)
    gs = float(pd.read_csv(SYN, dtype=str).set_index("key").loc["A.g_s.0", "value"])
    t = Tab(df, gs)
    rows, add = [], lambda k, v, s="диагностика": rows.append((k, v, s))

    def st_rows(pre, d, delta=DELTA):
        m, se, lo, hi, v = stat(d, delta)
        for k, x in (("mean", m), ("se", se), ("lo", lo), ("hi", hi)):
            add("%s.%s" % (pre, k), x)
        add(pre + ".verdict", v, "вердикт")
        return v
    lam = lam_mode(df)
    if set(df["lam_fix"]) != {lam}:
        raise SystemExit("amd_tab: λ_fix файла %s ≠ моде L3 «память» AM %g" % (sorted(set(df["lam_fix"])), lam))
    for k, v, s in (("in.reps_sha16", hashlib.sha256(REPS_P.read_bytes()).hexdigest()[:16], "справочно"), ("in.g_s", gs, "справочно"), ("in.share_pop", SHARE_POP, "справочно (план)"),
                    ("in.t95", T95, "правило"), ("in.delta", DELTA, "правило"), ("in.level", 90.0, "правило"), ("in.n_rep", NREP, "правило"), ("lam_fix", lam, "правило")):
        add(k, v, s)
    for s in ORDER:
        for sc in SCEN:
            for lv in LV:
                add("sh.%s.%s.%s" % (s, lv, sc), t.share_m(s, lv, sc))
                qa, qt = t.col(s, sc, "AM", LV[lv]).mean(), t.col(s, sc, "AMT", LV[lv]).mean()
                add("dq.%s.%s.%s" % (s, lv, sc), float(100 * (qa - qt) / qt))
            for c in ("gam_c_med", "gam_p_med"):
                add("%s.%s.%s.mean" % (c[:5], s, sc), float(t.col(s, sc, "AM", c).mean()))
                add("%s.%s.%s.median" % (c[:5], s, sc), float(np.median(t.col(s, sc, "AM", c))))
            add("adm.%s.%s" % (s, sc), float(t.col(s, sc, "AM", "adm").mean()))
        add("sec.%s" % s, float(t.col(s, "mem", "AM", "sec").mean()))
        add("lam.%s" % s, float(t.col(s, "mem", "AM", "lam")[0]))
        add("orac.%s" % s, float((t.col(s, "mem", "AM", "Q_f0") - t.col(s, "mem", "AM", "Q_fr")).mean() / (t.col(s, "mem", "AM", "Q_f0") - t.col(s, "mem", "AM", "Q_or")).mean()))
    for s in ("L3", "D-tie"):
        for sc in SCEN:
            ls = [x for v in t.T[(s, sc, "AM")]["lam_star"] for x in json.loads(v)]
            for g in sorted(set(ls)):
                add("lamstar.%s.%s.%r" % (s, sc, g), float(np.mean([x == g for x in ls])))
    S, D = t.S("mem"), ladder(t.S("mem"))
    for n, (s, lv) in LAD.items():
        add("lad.%s.share" % n, t.share_m(s, lv, "mem"))
        add("lad.%s.sd" % n, float(np.std(t.share(s, lv, "mem"), ddof=1)))
    sts = [stat(d) for d in D]
    pos = sum(max(x[0], 0.0) for x in sts)
    for i, c in enumerate(CAUSES):
        st_rows("cause.%s" % c, D[i])
        add("cause.%s.part" % c, sts[i][0] / pos if sts[i][0] > 0 else "нет", "диагностика")
    add("cause.suppress_sum", pos)
    add("main", main_cause(D), "вердикт")
    add("dext.needed", "да" if sts[max(range(5), key=lambda i: sts[i][0])][4] == "не различимо" else "нет", "вердикт")
    for c in ("gam_c_med", "gam_p_med"):
        g = t.G("mem", c)
        for i, n in enumerate(("funkciya", "lambda", "pravilo", "sloi")):
            st_rows("gcause.%s.%s" % (c[:5], n), g["L%d" % i] - g["L%d" % (i + 1)])
    tele = float(np.mean(S["L0"] - S["L4"]) - sum(x[0] for x in sts[1:]))
    add("tele.sum", float(sum(x[0] for x in sts[1:])), "проверка")
    add("tele.diff", abs(tele), "проверка")
    fu, la = S["L0"] - S["L1"], S["L1"] - S["L2"]
    p_fu, p_la = t.share("P1", "fr", "mem") - S["L2"], S["L0"] - t.share("P1", "fr", "mem")
    vs = [st_rows("perm.%s" % n, d) for n, d in (("funkciya_P1", p_fu), ("lambda_P1", p_la))]
    add("perm.joint", float(np.mean(S["L0"] - S["L2"])))
    add("perm.verdict", "устойчиво" if (vs[0], vs[1]) == (sts[1][4], sts[2][4]) else "зависит от порядка", "вердикт")
    st_rows("dm", S["L1"] - t.share("D-m", "fr", "mem"))
    st_rows("dtie", t.share("D-tie", "fr", "mem") - S["L3"])      # знак «плюс — подавляет» (в первой версии был обратный: share(L3) − share(D-tie))
    st_rows("joint_L1_L3", S["L1"] - S["L3"])
    add("joint_L1_L3.note", "диагностика; добавлена после независимой проверки 14.11; в отнесение не входит", "справочно")
    for s in ORDER:
        sh = {lv: t.share(s, lv, "mem") for lv in LV}
        st_rows("lay.%s.x1" % s, sh["fr"] - sh["x1"])
        st_rows("lay.%s.w5" % s, sh["x1"] - sh["F"])
    for meas, f in (("share", lambda n, sc: t.S(sc)[n]), ("gam_c", lambda n, sc: t.G(sc, "gam_c_med")[n]), ("gam_p", lambda n, sc: t.G(sc, "gam_p_med")[n])):
        cls = []
        for n in LAD:
            v = st_rows("null.%s.%s" % (meas, n), f(n, "mem") - f(n, "null"))
            cls.append(v in ("подавляет", "компенсирует"))
            add("null.%s.%s.class" % (meas, n), "различимо" if cls[-1] else "неразличимо", "вердикт")
        sw = [n for i, n in enumerate(LAD) if not cls[i] and (i == 0 or cls[i - 1])]
        add("null.%s.switch" % meas, sw[0] if sw else "нет смены", "вердикт")
    g0 = [json.loads(v) for v in t.T[("L0", "mem", "AM")]["theta_last"]]
    ratios = []
    for p, f in zip(("gam_c", "gam_p"), FISHER):
        sd = float(np.std([x[p] for x in g0], ddof=1))
        add("fisher.%s.sd" % p, sd)
        add("fisher.%s.ratio" % p, sd / f)
        ratios.append(sd / f)
    add("fisher.verdict", "Фишер подтверждён" if all(0.5 <= r <= 2 for r in ratios) else "разбор", "вердикт")
    rp = repro(df, gs)
    add("repro.n_keys", len(rp), "проверка")
    add("repro.max_abs_diff", max(abs(a - b) for _, a, b in rp), "проверка")
    add("repro.exact", "да" if all(a == b for _, a, b in rp) else "нет", "проверка")
    return rows


def render(rows: list) -> str:
    return "key,value,status\n" + "".join("%s,%s,%s\n" % (k, repr(float(v)) if isinstance(v, (float, np.floating)) else v, s) for k, v, s in rows)


def _sha() -> dict:
    miss = [str(p) for p in WATCH if p not in (REPORT, OUT) and not p.exists()]    # таблицу `check` отмечает сам; отчёт появляется после (AMD-5)
    if miss:
        raise SystemExit("amd_tab: наблюдаемый путь не существует: %s" % miss)
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in WATCH if p.exists()}


def check() -> list:
    before, bad = _sha(), []
    rows = build()
    text, kv = render(rows), {k: v for k, v, _ in rows}
    if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
        bad.append("AMD_LADDER.csv ≠ пересчёту из reps.parquet")
    if kv["tele.diff"] > 1e-12:
        bad.append("тождество телескопа: %g" % kv["tele.diff"])
    if kv["repro.exact"] != "да":
        bad.append("L4 ≠ S_AM_SYN.csv побитно (%g)" % kv["repro.max_abs_diff"])
    if G.leaked():
        bad.append("READ_LOG с rv")
    if _sha() != before:
        bad.append("выходы изменились")
    return bad


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if a == ["--write"]:
        rows = build()
        OUT.write_text(render(rows), encoding="utf-8")
        print("--write: %d строк" % len(rows))
        return 0
    if a == ["--check-repro"]:
        df = pd.read_parquet(REPS_P)
        gs = float(pd.read_csv(SYN, dtype=str).set_index("key").loc["A.g_s.0", "value"])
        bad = ["%s: %r ≠ %r" % x for x in repro(df, gs) if x[1] != x[2]]
        print("--check-repro: %s" % ("ok" if not bad else "FAIL " + "; ".join(bad)))
        return 1 if bad else 0
    if a != ["--check"]:
        print("usage: python3 -W ignore -m models_v2.s18.amd_tab --write | --check-repro | --check")
        return 2
    bad = check()
    print("--check: %s" % ("ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
