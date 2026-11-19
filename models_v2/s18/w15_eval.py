"""W15 (Ж-300; `W15_STAT_PLAN.md` разд. 4–8): основной блок 6а, справочные 6б, межкомандные 6в, границы к порогам 3/4/5 п.п., годы / 24.02.2022 / без лучших дат — по рядам и ключам `S.W15.<ID>.eval`.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение. Код оценщика (`w1_eval*`, `a_eval_*`) не правится — импорт: DM, бутстрап, Холм, SPA.
Команда попадает в таблицы, только если есть ключ `S.W15.<ID>.eval` И каталог рядов; иначе — строка статуса в `W15_SHORT.csv` (модуль `w15_doc`), чисел нет.
Публичное API:
- `compute(ps=None) -> dict(main, bound, years, inputs, info)`: DataFrame-ы и сведения команд; перед возвратом — сверка строк 6а с `EVAL_STATS.csv` оценщика (12 знач. цифр), иначе SystemExit (запись не начинается).
- `texts(res) -> {имя: текст}` (шапка: статус, sha кода и входов); `write_tables()`; `check_tables()` — только читает.
- `row(...)`: строка сравнения `a_eval_tab._row` + интервалы 90/95/99 % (абс. и % Q_b, индивидуальные) + p Холма / Бонферрони N из ключа своей регистрации."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import w1_eval_ids  # noqa: F401  (до wave_of("W15"): двухбуквенные команды)
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import a_eval_yr as AY
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w1_eval_tab as T
from models_v2.s18 import w15_bound as B

WAVE, W9, DAY = "W15", B.W9, pd.Timestamp("2022-02-24")
VARIANTS = (("01", "DR", "геометрия диапазона"), ("02", "BD", "направление K2/K3"), ("03", "SV", "полудисперсии"), ("04", "HW", "Хаар"), ("05", "HR", "повтор HAR-J"),
            ("06", "LB", "обратный переход из логарифма"), ("07", None, "недельный прогноз"), ("08", "BR", "широта рынка"), ("09", "TW", "два окна"), ("10", "WP", "убыточные периоды"))
CTL = {"DR": "W15-DRr", "BD": "W15-BDx", "SV": "W15-SV1d", "HW": "W15-HWd", "HR": "W15-HRk", "LB": "W15-LB0", "BR": "W15-BRp"}    # разд. 2.1; у TW, WP — межкомандная строка 6в
CROSS = {"TW": "W15-DRr", "WP": "W15-DRr"}
REFS = ("W11-S1cA", "S-RCK", "S-RCD", "K1", "K2", "K3", "W12-CL-HARQJ", "W12-CL-RGARCH")
NUM_ONLY, MAIN_V, BOUND_V, YEARS_V = ("X1", "W5-G", "W1-A"), "w15-main-1", "w15-bound-1", "w15-years-1"
OUT = {"W15_MAIN.csv": "main", "W15_BOUND.csv": "bound", "W15_YEARS.csv": "years"}
STATUS = "посчитано, предварительно; DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение"
CAUTION = "номинально 90 %; на синтетике с тяжёлым хвостом фактическое одновременное покрытие ≈ 0,85–0,87"
PCT_COLS = ("lo90", "hi90", "lo95", "hi95", "lo99", "hi99")


def sha_text(*names) -> str:
    h = hashlib.sha256()
    for n in names:
        h.update(Path(__file__).with_name(n).read_bytes())
    return h.hexdigest()


def avail(x: str, ps: C.Paths, cp: dict) -> bool:
    d = ps.team_dir(x)
    return C.eval_key(x, WAVE) in cp and d.is_dir() and any(d.glob("*.parquet"))


def load(x: str, ps: C.Paths) -> dict:
    """Все команды — `load_inputs` оценщика; WP (одна строка, оценщик откажет — разд. 2.2) — тот же разбор без ролей."""
    if x != "WP":
        return C.load_inputs(x, ps)
    cp = C.read_cp(ps.ckpt)
    k = C.registered(cp, x, ps.wave)
    rows = C._rows_from(json.loads((ps.team_rep(x) / "REG.json").read_text(encoding="utf-8"))["rows"])
    rk = pd.read_parquet(ps.rck)
    fr = {r["id"]: C.frame(r["id"], ps.team_dir(x) / (r["id"] + ".parquet"), rk) for r in rows}
    fr["S-RCK"], fr["S-RCD"] = C.frame("S-RCK", ps.rck, rk), C.frame("S-RCD", ps.rcd, rk)
    for nm, rel, _ in ps.wave.saved:
        fr[nm] = C.frame(nm, ps.root / rel, rk)
    F = {n: a["F"].to_numpy(float) for n, a in fr.items()}
    F.update({n: np.asarray(v, float) for n, v in C.real_controls(rk).items()})
    return dict(team=x, rows=rows, key=k, N=k["n"], N_wide=k["n_wide"], rv=rk["rv"].to_numpy(float), tp=pd.DatetimeIndex(rk["t_plus"]), d=pd.DatetimeIndex(rk["d"]), F=F, L={}, frames=fr, inputs={})


def _fl(v) -> float:
    return float(v) if v is not None else float("nan")


MECH = {x: n for _, x, n in VARIANTS if x}


def _verdict(delta, p_dm, p_adj, p_spa, a, ctl: str, mech: str = "") -> str:
    """Разд. 11: «подтверждено» = Δ < 0 ∧ p Холма N < α ∧ p SPA < α; «номинально» = Δ < 0 ∧ p DM < α."""
    pre = "вклад механизма «%s» сверх %s: " % (mech, ctl) if ctl else ""
    if not delta < 0:
        return pre + "пользы не показала"
    if p_adj < a and p_spa < a:
        return pre + "подтверждено на уровне %g (на изученной истории, идеи выбраны после просмотра 2018–2026; не независимое подтверждение)" % a
    return pre + ("номинально на уровне %g, после поиска не подтверждено" % a if p_dm < a else "численно лучше, номинально не значимо")


def row(team, block, table, hid, h, b, ls, tp, N, ctl="", spa=False) -> dict:
    n, allm = len(tp), np.ones(len(tp), bool)
    r = AT._row("main", "M", hid, h, b, ls, tp, allm)
    d = ls[h] - ls[b]
    bm, qb = d[S.idx_for(n)].mean(axis=1), float(ls[b].mean())
    o = dict(team=team, block=block, table=table, hypothesis=hid, series=h, base=b, n=n, first=r["first"], last=r["last"], lag=r["lag"], qlike_h=r["qlike_h"], qlike_b=r["qlike_b"], delta_abs=float(d.mean()), delta_pct=r["delta_pct"])
    for lv, (lo, hi) in (("90", (5, 95)), ("95", (2.5, 97.5)), ("99", (0.5, 99.5))):
        a, z = np.percentile(bm, [lo, hi])
        o.update({"lo%s_abs" % lv: float(a), "hi%s_abs" % lv: float(z), "lo%s_pct" % lv: 100 * float(a) / qb, "hi%s_pct" % lv: 100 * float(z) / qb})
    o.update(ci_status="индивидуальный (поточечный)", p_dm=r["p_dm"], p_dm_lag5=r["p_dm_lag5"], p_boot=r["p_boot"], p_boot_note="обращение перцентильного интервала, вторично", n_holm=N)
    if block == "6а":
        o["p_adj"], o["p_adj_method"] = float(S.holm_n([r["p_dm"]], N)[0]), "Холм N (однострочный) = min(1, N·p)"
        o["p_spa_c"] = float(T.spa_blocks(ls, [(hid, h, b)])[b][1]["p_c"])
        for a, s in ((0.05, "05"), (0.10, "10"), (0.01, "01")):
            o["nominal_" + s], o["confirmed_" + s] = bool(r["delta_pct"] < 0 and r["p_dm"] < a), bool(r["delta_pct"] < 0 and o["p_adj"] < a and o["p_spa_c"] < a)
        o["verdict"] = _verdict(r["delta_pct"], r["p_dm"], o["p_adj"], o["p_spa_c"], 0.05, ctl, MECH.get(team, ""))
    else:
        o["p_adj"], o["p_adj_method"] = min(1.0, N * r["p_dm"]), "Бонферрони N = min(1, N·p)"
        o["verdict"] = "справочно, только числа" if h != b else ""
    return o


def _cross(x: str, data: dict) -> list:
    """6в: main (TW, WP) против DRr; только при ключах eval обеих команд. Иначе строки нет."""
    if x not in CROSS or "DR" not in data or x not in data:
        return []
    dr, me = data["DR"], data[x]
    if not (np.array_equal(dr["rv"], me["rv"]) and (dr["tp"] == me["tp"]).all()):
        raise SystemExit("межкомандная строка %s: даты или rv ≠ DR — отказ" % x)
    ls = {"m": me["ls"][me["main"]], "b": dr["ls"][CROSS[x]], W9: me["ls"][W9]}
    r = row(x, "6в", "архитектура", "H-%s:ctl" % x, "m", "b", ls, me["tp"], me["N"], CROSS[x], spa=True)
    r["series"], r["base"] = me["main"], CROSS[x]
    return [r]


def _team(x: str, inp: dict) -> dict:
    ls = dict(T.losses(inp["rv"], inp["F"]), **inp.get("L", {}))
    rows = {r["role"]: r["id"] for r in inp["rows"] if r["role"] in ("main", "abl")}
    main = rows["main"]
    ctl = rows.get("abl", "") if x in CTL else ""
    if x in CTL and ctl != CTL[x]:
        raise SystemExit("%s: главный контроль в REG = %s ≠ %s (разд. 2.1) — отказ" % (x, ctl, CTL[x]))
    return dict(ls=ls, tp=inp["tp"], N=inp["N"], main=main, ctl=ctl, inp=inp, F=inp["F"], rv=inp["rv"],
                others=[r["id"] for r in inp["rows"] if r["role"] == "ctrl"] + ([rows["abl"]] if x not in CTL and "abl" in rows else []))


def _rows_team(x: str, t: dict) -> list:
    ls, tp, N, m, ctl = t["ls"], t["tp"], t["N"], t["main"], t["ctl"]
    out = [row(x, "6а", "архив", "H-%s:U1n" % x, m, W9, ls, tp, N, spa=True)]
    if ctl:
        out.append(row(x, "6а", "архитектура", "H-%s:ctl" % x, m, ctl, ls, tp, N, ctl, spa=True))
    out += [row(x, "6б", "архив", "ref|%s|%s" % (m, b), m, b, ls, tp, N) for b in REFS]
    out += [row(x, "6б", "архитектура", "ctl|%s|%s" % (m, b), m, b, ls, tp, N) for b in t["others"]]
    return out + [row(x, "6б-ч", "архив", "num|%s|%s" % (m, b), m, b, ls, tp, N) for b in NUM_ONLY]


def bound_rows(x: str, t: dict) -> dict:
    """Строка границ main: на 2198 датах (основное число) и на 2197 без 24.02.2022 (диагностика, суффикс `_2197`)."""
    ls, tp, N, m = t["ls"], t["tp"], t["N"], t["main"]
    keep = np.asarray(tp != DAY)
    ad, th = B.adds(ls, m), B.thr(ls)
    o = dict(team=x, series=m, n_holm=N, active_dates=int(np.sum(t["F"][m] != t["F"][W9])), thr_3=th[3], thr_4=th[4], thr_5=th[5], d_w9_pct=ad["d_w9_pct"],
             G_K2=ad["G_K2_j"], G_K3=ad["G_K3_j"], G_K2_w9=ad["G_K2_w9"], G_K3_w9=ad["G_K3_w9"], caution=CAUTION)
    o.update(B.lower(ls, m, S.idx_for(len(tp)), N))
    ls2 = {k: np.asarray(ls[k])[keep] for k in (W9, m, "K2", "K3")}
    o.update({k + "_2197": v for k, v in B.lower(ls2, m, S.idx_for(int(keep.sum())), N).items() if k not in ("N", "binding")})
    return o


def years_rows(x: str, t: dict) -> list:
    ls, tp, m, ctl = t["ls"], t["tp"], t["main"], t["ctl"]
    n = len(tp)
    bases = [W9, "K1", "K2", "K3"] + ([ctl] if ctl else [])      # у TW, WP главный контроль — DRr другой команды: строка 6в, разложение по годам — отдельным поручением
    keys = {m, *bases}
    sub = {k: ls[k] for k in keys}
    yrs = AY.years(tp, sub, [(m, b) for b in bases])
    yrs = yrs[yrs["base"] != "-"]
    if AY.identity_gap(yrs) > 1e-10:
        raise SystemExit("%s: Σ c_p ≠ Δ (>1e-10) — годы не сходятся" % x)
    out = [dict(team=x, series=m, base=r.base, item="period", key=r.period, n=r.n, delta_pct=r.delta_pct, contrib_pct=r.contrib_pct, value=np.nan, p_dm=np.nan, note=r.kind) for r in yrs.itertuples()]
    for b in bases:
        lh, lb, qb = ls[m], ls[b], float(ls[b].mean())
        g, dall, day = lb - lh, 100.0 * (float(lh.mean()) / qb - 1.0), np.asarray(tp == DAY)
        if day.sum() != 1:
            raise SystemExit("дата 24.02.2022 не одна в t⁺ (%d)" % int(day.sum()))
        c_abs = float((lh - lb)[day].sum()) / n
        share = (100.0 * (lh - lb)[day].sum() / (lh - lb).sum()) if abs(dall) >= 0.10 else float("nan")
        out.append(dict(team=x, series=m, base=b, item="day_2022-02-24", key="c_abs / c_pp", n=n, delta_pct=dall, contrib_pct=100.0 * c_abs / qb, value=c_abs, p_dm=np.nan,
                        note="доля дня в Δ, %%: %.6g" % share if share == share else "|Δ| < 0,10 % — доля нестабильна"))
        k = ~day
        d2 = 100.0 * (float(lh[k].mean()) / float(lb[k].mean()) - 1.0)
        out.append(dict(team=x, series=m, base=b, item="no_day", key="2197", n=int(k.sum()), delta_pct=d2, contrib_pct=np.nan, value=np.nan, p_dm=S.dm_nw(lb[k], lh[k], S.nw_lag(int(k.sum())))["p_one"],
                        note="держится на 24.02.2022" if dall < 0 <= d2 else ""))
        order = np.argsort(-g, kind="stable")
        for kk in (22, 110):
            kp = np.ones(n, bool)
            kp[order[:kk]] = False
            out.append(dict(team=x, series=m, base=b, item="no_top_g", key=str(kk), n=int(kp.sum()), delta_pct=100.0 * (float(lh[kp].mean()) / float(lb[kp].mean()) - 1.0), contrib_pct=np.nan, value=np.nan,
                            p_dm=S.dm_nw(lb[kp], lh[kp], S.nw_lag(int(kp.sum())))["p_one"], note="описание (стресс после ранжирования), не тест"))
        gp, gm = 100.0 * float(np.clip(g, 0, None).sum()) / (n * qb), 100.0 * float(np.clip(-g, 0, None).sum()) / (n * qb)
        if abs(gp - gm + dall) > 1e-10:
            raise SystemExit("%s: G⁺ − G⁻ ≠ G (разность %.3g)" % (x, gp - gm + dall))
        out += [dict(team=x, series=m, base=b, item="gain_loss", key=kk, n=n, delta_pct=dall, contrib_pct=np.nan, value=v, p_dm=np.nan, note="в % Q_b; G = G⁺ − G⁻ = −Δ") for kk, v in (("G+", gp), ("G-", gm), ("G", gp - gm))]
        dl = np.log(t["F"][m]) - np.log(t["F"][b])
        out += [dict(team=x, series=m, base=b, item="delta_share", key=kk, n=n, delta_pct=np.nan, contrib_pct=np.nan, value=float(np.mean(v)), p_dm=np.nan, note="δ = ln F_h − ln F_b")
                for kk, v in (("delta==0", dl == 0), ("|delta|<1e-4", np.abs(dl) < 1e-4), ("|delta|<0.01", np.abs(dl) < 0.01))]
    return out


def _tie(x: str, t: dict, rows: list, ps: C.Paths) -> None:
    """Строки 6а = строки оценщика (`ref|main|W9-U1n`, main против abl): 12 значащих цифр; расхождение — отказ записи."""
    st = pd.read_csv(ps.team_rep(x) / "EVAL_STATS.csv", comment="#") if (ps.team_rep(x) / "EVAL_STATS.csv").exists() else None
    if st is None:
        return
    for r in rows:
        if r["block"] != "6а" or r["team"] != x or r["hypothesis"].endswith(":ctl") and not t["ctl"]:
            continue
        sel = st[(st["kind"] == "main") & (st["series"] == r["series"]) & (st["base"] == r["base"])] if r["base"] != W9 else st[st["hypothesis"] == "ref|%s|%s" % (r["series"], W9)]
        if len(sel) != 1:
            raise SystemExit("%s: нет строки оценщика для %s" % (x, r["hypothesis"]))
        e = sel.iloc[0]
        for a, b in (("qlike_h", "qlike_h"), ("qlike_b", "qlike_b"), ("delta_pct", "delta_pct"), ("p_dm", "p_dm"), ("lo90_pct", "lo90"), ("hi90_pct", "hi90")):
            if "%.12g" % r[a] != "%.12g" % float(e[b]):
                raise SystemExit("%s %s: %s %.12g ≠ оценщик %.12g — запись отказана" % (x, r["hypothesis"], a, r[a], float(e[b])))


def compute(ps: C.Paths | None = None) -> dict:
    ps = ps or C.Paths(wave=WAVE)
    cp, data, rows, bnd, yrs, ins, info = C.read_cp(ps.ckpt), {}, [], [], [], {}, {}
    for _, x, _n in VARIANTS:
        if x and avail(x, ps, cp):
            inp = load(x, ps)
            data[x] = _team(x, inp)
            ins.update(inp["inputs"])
    for x, t in data.items():
        r = _rows_team(x, t)
        _tie(x, t, r, ps)
        rows += r + _cross(x, data)
        bnd.append(bound_rows(x, t))
        yrs += years_rows(x, t)
        info[x] = dict(main=t["main"], ctl=t["ctl"], N=t["N"])
    return dict(main=pd.DataFrame(rows), bound=pd.DataFrame(bnd), years=pd.DataFrame(yrs), inputs=ins, info=info)


def head(kind: str, v: str, res: dict, code: tuple) -> str:
    n = sorted({r["N"] for r in res["info"].values()})
    return ("# %s · %s · статус: %s\n# код sha256: %s · D_M 2198 дат t⁺ 2018-01-04…2026-11-10 (включая 24.02.2022); Холм / Бонферрони N из ключа S.W15.<ID>.registered: %s; уровни 1/5/10 %%; B = %d, блок %d, seed %d; %s\n# входы sha256: %s\n") % (
        v, kind, STATUS, sha_text(*code), n, S.B, S.MEAN_BLOCK, S.SEED, CAUTION, "; ".join("%s=%s" % kv for kv in sorted(res["inputs"].items())))


def texts(res: dict) -> dict:
    vs = {"W15_MAIN.csv": MAIN_V, "W15_BOUND.csv": BOUND_V, "W15_YEARS.csv": YEARS_V}
    return {n: head(n, vs[n], res, ("w15_bound.py", "w15_eval.py")) + res[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for n, k in OUT.items()}


def _hashes(ps: C.Paths) -> dict:
    return {p.name: C.sha(p) for p in (ps.ckpt, ps.trials)}


def write_tables(ps: C.Paths | None = None) -> dict:
    ps = ps or C.Paths(wave=WAVE)
    before, res = _hashes(ps), compute(ps)
    tx = texts(res)
    if _hashes(ps) != before:                                    # до первой записи (№ 174)
        raise SystemExit("CHECKPOINT/ALL_TRIALS изменились во время расчёта — отказ до записи")
    for n, s in tx.items():
        p = ps.rep / n
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(s, encoding="utf-8")
        tmp.replace(p)
    if _hashes(ps) != before:
        raise SystemExit("CHECKPOINT/ALL_TRIALS изменились во время записи — отказ")
    return res


def check_tables(ps: C.Paths | None = None) -> list:
    ps = ps or C.Paths(wave=WAVE)
    before, res = _hashes(ps), compute(ps)
    bad = []
    for n, s in texts(res).items():
        p = ps.rep / n
        if not p.exists() or p.read_text(encoding="utf-8") != s:
            bad.append("%s: файл ≠ пересчёту из рядов и ключей" % n)
    return bad + ([] if _hashes(ps) == before else ["CHECKPOINT/ALL_TRIALS изменились — проверка не только читает"])


def main(a: list) -> int:
    if a == ["--write"]:
        write_tables()
        return 0
    if a == ["--check"]:
        bad = check_tables()
        print("\n".join(bad) or "OK: W15_MAIN/BOUND/YEARS = пересчёту; CHECKPOINT/ALL_TRIALS не тронуты")
        return 1 if bad else 0
    print("использование: --write | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
