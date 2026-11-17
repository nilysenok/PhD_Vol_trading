"""W1-EVAL (Ж-274 пп. 6, 8, 9; `docs/otchety/harj_struct/W1/W1_STAT_PLAN.md`): единый оценщик волны W1 — одна реализация QLIKE / Δ / бутстрапа / DM / Холма / SPA / лет / компенсации для всех команд.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение.
Выходы: `docs/otchety/harj_struct/W1/<X>/EVAL_{TABLE,STATS,YEARS,CHANGE}.csv` (`--team`, шапка «посчитано, предварительно»); ключ `S.W1.<X>.eval` в CHECKPOINT слиянием и строка `W1_SUMMARY.csv` (`--commit`, только координатор; ключ — до строки, № 30; сводная только дописывается).
Холм: N и N_wide — из СВОЕГО ключа `S.W1.<X>.registered` (№ 178, № 103). `--check` только читает (sha256 выходов, CHECKPOINT, ALL_TRIALS до и после; № 123).
Публичное API: `OUTS`, `SUMMARY_COLS`, `STATUSES`; `compute(inp) -> dict`, `texts(t, inp) -> {имя: csv}`, `write_team(x, ps)`, `commit(x, ps, status, note, now)`, `check(xs, ps) -> list`, `summary_row(t, inp, status, ...)`.
Запуск: `python3 -W ignore -m models_v2.s18.w1_eval --team X | --commit X [--status S] [--note T] | --check [X] | --self-test` (env `W1_ROOT` — копия дерева).
Волна W2 (`docs/otchety/harj_struct/W2/W2_STAT_PLAN.md`, версия 2): префикс `--wave W2` — команды G–J, пути `W2/<X>/`, ключи `S.W2.<X>.*`, N 981 / 3667, m волны 8; таблицы ещё `EVAL_BLOCKS`, `EVAL_FACTORIAL`; сводная `W2_SUMMARY.csv`
с колонками W1 + Δ к W1-A, разброс запусков, факторный план, блоки и пять статусов (`statuses`). Без `--wave` — W1 побайтно как прежде.
Волна W3 (`docs/otchety/harj_struct/W3/W3_STAT_PLAN.md`): `--wave W3` — команды K–N, N 1005 / 3715, те же шесть таблиц и колонки сводной W2 (`W3_SUMMARY.csv`); у M — архивные амплитуды 0 и 1 и проверка тождества интерполяции (`w1_eval_cfg.amp_check`).
Волны Wk (k ≥ 4; `W4_STAT_PLAN.md` разд. 5): константы — из машинных строк плана `Wk-N:`, `Wk-TEAMS:`, `Wk-SAVED:`, `Wk-OPT:` (`w1_eval_cfg.plan_wave`), правка кода не нужна;
сохранённые ряды-каналы, `srck=ref` (без H-X2), строки `H-X:<ряд>|<база>` (`base`-список у var, `vs`). `--wave Wk --self-test` — `w1_eval_syn.self_test_plan`."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import csv
import datetime as dt
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w1_eval_ids  # noqa: F401  (W12: идентификаторы команд из двух букв в плане волны)
from models_v2.s18 import w1_eval_tab as T

KEYS = ("table", "stats", "years", "change")
OUTS = tuple("EVAL_%s.csv" % k.upper() for k in KEYS)
PRELIM, VERIFIED = "посчитано, предварительно", "проверено"
STATUSES = ("идея", "дубль", "реализация", "технический отказ", PRELIM, VERIFIED)
SUMMARY_V = "w1-summary-1"
SUMMARY_COLS = ("v", "written_at", "team", "mechanism", "status", "n_dates", "qlike", "d_srck_pct", "d_srcd_pct", "d_k2_pct", "d_k3_pct", "lo90_srck", "hi90_srck", "abl_d_pct", "abl_lo90", "abl_hi90",
                "abl_p_holm_n", "abl_verdict", "srck_p_holm_n", "srck_p_spa", "srck_verdict", "years", "change", "remarks", "n_holm", "n_holm_wide", "p_holm_wave_x1", "p_holm_wave_x2", "eval_sha256", "verify_sha256")


def now_text() -> str:
    return dt.datetime.now().strftime("%d.%m.%Y %H:%M:%S")


def _sha_text(s: str) -> str:
    import hashlib
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


KEYS2 = KEYS + ("blocks", "factorial")
OUTS2 = tuple("EVAL_%s.csv" % k.upper() for k in KEYS2)
SUMMARY_COLS2 = SUMMARY_COLS + ("d_w1a_pct", "lo90_w1a", "hi90_w1a", "runs", "factorial", "blocks", "st_tech", "st_gain", "st_mech", "st_stat", "st_indep",
                                "k2_p_raw", "k2_p_holm_n", "k3_p_raw", "k3_p_holm_n", "boost")
INDEP = "не проводилась"


def wave_keys(w) -> tuple:
    """(KEYS, OUTS, SUMMARY_COLS) волны; W1 — прежние четыре таблицы и колонки."""
    return (KEYS, OUTS, SUMMARY_COLS) if C.wave_of(w) is C.W1 else (KEYS2, OUTS2, SUMMARY_COLS2)


def compute(inp: dict) -> dict:
    x, rv, tp, d, F, rows = inp["team"], inp["rv"], inp["tp"], inp["d"], inp["F"], inp["rows"]
    ls = dict(T.losses(rv, F), **inp.get("L", {}))
    if inp.get("wave", C.W1) is C.W1:
        fam, ref = T.family(x, rows), T.reference(rows)
        return dict(table=T.table(rv, tp, F, ls, rows), stats=T.stats(tp, d, ls, fam, ref, inp["N"], inp["N_wide"]), years=T.years(tp, ls, fam, ref), change=T.change(rv, d, F, inp["frames"], rows), fam=fam)
    w, c = inp["wave"], C.cell_ids(rows).get("")
    if c:
        ls[T.INTER_BASE] = ls[c["10"]] + ls[c["01"]] - ls[c["00"]]
    fam = T.family2(x, rows, w.generic, w.srck_ref)
    ref = T.reference2(rows, fam, tuple(s[0] for s in w.saved if s[0] != C.W1A) + (("S-RCK",) if w.srck_ref else ()))
    m = T.role(rows, "main")[0]
    upd = inp["frames"][m]["upd"].to_numpy(float) if "upd" in inp["frames"][m] else None
    tb = T.table(rv, tp, F, ls, rows, w.controls, inp["runs"])
    ch = T.change(rv, d, F, inp["frames"], rows, T.extra_pairs(rows))
    rem, flags = T.remarks2(rows, ch, tb, w is C.W3 and x == C.AMP_TEAM)
    st = T.boost_cols(T.stats(tp, d, ls, fam, ref, inp["N"], inp["N_wide"], w.m_wave, c["00"] if c else None), ls)
    return dict(table=tb, stats=st, years=T.years(tp, ls, fam, ref), change=ch,
                blocks=T.blocks(tp, ls, fam, x, upd), factorial=T.factorial(tp, ls, rows, inp.get("factors"), fam), fam=fam, remarks=rem, flags=flags)


def head(inp: dict) -> str:
    tp, w = inp["tp"], inp.get("wave", C.W1)
    lm = "" if w is C.W1 else "# W1-A — справочный ориентир (QLIKE %.6f); ориентиры %s — не пороги и не критерии (Ж-276 п. 3)\n" % (C.W1A_Q, ", ".join("%s: %.6f" % kv for kv in C.LANDMARKS))
    return ("# %s · статус: %s · команда %s · DEVELOPMENT / HISTORICAL WALK-FORWARD, %s\n# D_M: t⁺ %s…%s, n = %d; l = RV/F − ln(RV/F) − 1, QLIKE = среднее дневных потерь (без обрезки); Δ в %% QLIKE базы, минус — лучше; "
            "N Холма %d / %d из %s; m волны %d; B = %d, блок %d, seed %d; DM NW лаг %d\n%s# входы sha256: %s\n") % (
        w.v, PRELIM, inp["team"], T.HIST, tp.min().date(), tp.max().date(), len(tp), inp["N"], inp["N_wide"], C.reg_key(inp["team"], w), w.m_wave, S.B, S.MEAN_BLOCK, S.SEED, S.nw_lag(len(tp)),
        lm, "; ".join("%s=%s" % kv for kv in sorted(inp["inputs"].items())))


def texts(t: dict, inp: dict) -> dict:
    h = head(inp)
    keys, outs, _ = wave_keys(inp.get("wave", C.W1))
    return {n: h + t[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for k, n in zip(keys, outs)}


def _put(p: Path, s: str) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(s, encoding="utf-8")
    tmp.replace(p)


def write_team(x: str, ps: C.Paths | None = None, controls=None, sha_want=(C.T_SHA, C.P_SHA)) -> dict:
    ps = ps or C.Paths()
    if C.eval_key(x, ps.wave) in C.read_cp(ps.ckpt):
        raise SystemExit("ключ %s уже есть — таблицы команды закреплены, перезапись отказана" % C.eval_key(x, ps.wave))
    inp = C.load_inputs(x, ps, controls, sha_want)
    t = compute(inp)
    tx, out = texts(t, inp), ps.team_rep(x)
    out.mkdir(parents=True, exist_ok=True)
    for n, v in tx.items():
        _put(out / n, v)
    return dict(t=t, inp=inp, tx=tx)


def _r(st: pd.DataFrame, hid: str):
    return st[(st["kind"] == "main") & (st["hypothesis"] == hid)].iloc[0]


def _num(v) -> str:
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else "%.6g" % v


def summary_row(t: dict, inp: dict, status: str, now: str, eval_sha: str, verify_sha: str = "", note: str = "") -> dict:
    x, st, tb, rows = inp["team"], t["stats"], t["table"].set_index("series"), inp["rows"]
    m = T.role(rows, "main")[0]
    a1, a2 = (_r(st, h) for h in T.hx(t["fam"]))
    yr = t["years"]
    yr = yr[(yr["series"] == m) & (yr["base"] == "S-RCK") & (yr["kind"] == "period")]
    ch = t["change"]
    chg = []
    for pair, g in ch.groupby("pair", sort=False):
        v = g.set_index("key")
        chg.append("%s: p1 %.3f, S %.3f, κ %.4f — %s" % (pair, v.at["p1", "value"], v.at["S", "value"], v.at["kappa", "value"], v.at["formulation", "text"]))
    mech = next(q["name"] for q in rows if q["id"] == m)
    rem = "; ".join(s for s in (inp.get("remark", ""), note) if s)
    return dict(v=SUMMARY_V, written_at=now, team=x, mechanism="%s (%s)" % (m, mech) if mech else m, status=status, n_dates=len(inp["tp"]), qlike=_num(tb.at[m, "qlike"]),
                d_srck_pct=_num(tb.at[m, "d_S-RCK_pct"]), d_srcd_pct=_num(tb.at[m, "d_S-RCD_pct"]), d_k2_pct=_num(tb.at[m, "d_K2_pct"]), d_k3_pct=_num(tb.at[m, "d_K3_pct"]),
                lo90_srck=_num(tb.at[m, "lo90_S-RCK"]), hi90_srck=_num(tb.at[m, "hi90_S-RCK"]), abl_d_pct=_num(a1["delta_pct"]), abl_lo90=_num(a1["lo90"]), abl_hi90=_num(a1["hi90"]),
                abl_p_holm_n=_num(a1["p_holm_N"]), abl_verdict=a1["verdict"], srck_p_holm_n=_num(a2["p_holm_N"]), srck_p_spa=_num(a2["p_spa_c"]), srck_verdict=a2["verdict"],
                years="|".join("%s:%+.3f" % (p, v) for p, v in zip(yr["period"], yr["delta_pct"])), change=" || ".join(chg), remarks=rem, n_holm=inp["N"], n_holm_wide=inp["N_wide"],
                p_holm_wave_x1=_num(a1["p_holm_wave"]), p_holm_wave_x2=_num(a2["p_holm_wave"]), eval_sha256=eval_sha, verify_sha256=verify_sha)


def st_tech(status: str) -> str:
    return {PRELIM: "оценщик принял входы", VERIFIED: "оценщик принял входы; независимый пересчёт совпал", "технический отказ": "не пройдена"}.get(status, "нет данных")


def statuses(t: dict, inp: dict, status: str) -> dict:
    """W2_STAT_PLAN.md разд. 9: пять раздельных статусов — механически из таблиц."""
    rows, st, tb = inp["rows"], t["stats"], t["table"].set_index("series")
    m, x = T.role(rows, "main")[0], inp["team"]
    dw, dr = tb.at[m, "d_%s_pct" % C.W1A], tb.at[m, "d_S-RCK_pct"]
    if dw < 0:
        gain = "численно лучше W1-A (Δ %+.3f %%): новый численный рекорд на изученной истории" % dw
    elif dr < 0:
        gain = "численно лучше S-RCK (Δ %+.3f %%), не лучше W1-A (Δ %+.3f %%): не рекорд" % (dr, dw)
    elif tb.at[m, "d_K2_pct"] < 0 and tb.at[m, "d_K3_pct"] < 0:
        gain = "численно лучше K2 и K3, не лучше S-RCK (Δ %+.3f %%)" % dr
    else:
        gain = "численного прироста нет"
    kind = {r["id"]: r["kind"] for r in rows}
    abls = [(h, b) for h, b in ((T.hx(t["fam"])[0], C.abl_of(rows)), ("H-%s1x" % x, C.ablx_of(rows))) if b]
    fl = t.get("flags", {})
    if "degen" in fl.get(C.abl_of(rows), set()):
        mech = "не оценивается: абляция вырождена"
    else:
        won = [kind.get(b) or ("амплитуда 0" if b == C.abl_of(rows) else "амплитуда 1") for h, b in abls if _r(st, h)["delta_pct"] < 0]
        mech = ("численно поддержан абляцией %s" % " и ".join(won) if len(won) == len(abls) else "частично: только абляция %s" % " и ".join(won)) if won else "не поддержан"
        mech += " (абляция переобучением хуже S-RCK)" if any("retrain_worse" in fl.get(b, set()) for _, b in abls) else ""
    fam = st[st["kind"] == "main"]
    ok = [h for h, v in zip(fam["hypothesis"], fam["verdict"]) if "; подтверждено" in v]
    stat = "подтверждено: %s" % ", ".join(ok) if ok else "не подтверждено ни одной строкой семейства (N = %d)" % inp["N"]
    stat += "; Ж-277 на 10 %%: %s" % " | ".join(v for v in fam["verdict10"] if v)
    return dict(st_tech=st_tech(status), st_gain=gain, st_mech=mech, st_stat=stat, st_indep=INDEP)


def summary_row2(t: dict, inp: dict, status: str, now: str, eval_sha: str, verify_sha: str = "", note: str = "") -> dict:
    r = summary_row(t, inp, status, now, eval_sha, verify_sha, note)
    tb, m, x = t["table"].set_index("series"), T.role(inp["rows"], "main")[0], inp["team"]
    r["v"] = inp["wave"].summary_v
    r["remarks"] = "; ".join(s for s in (r["remarks"], "; ".join(t["remarks"])) if s)
    rr = tb.loc[m]
    runs = ("%d запусков, QLIKE %.6f…%.6f, sd %.2g" % (rr["runs_k"], rr["qlike_runs_min"], rr["qlike_runs_max"], rr["qlike_runs_sd"])) if rr["runs_k"] > 0 else "детерминирован (по REG.json)"
    fa = t["factorial"]
    fa = fa[fa["set"] == "основной"].set_index("quantity")["value_pct"]
    st = t["stats"]
    hi = "H-%si" % x
    fac = "" if not len(fa) else "|".join("%s:%+.3f" % (k.split(":")[0], v) for k, v in fa.items()) + ("|p Холма %s %.4g" % (hi, _r(st, hi)["p_holm_N"]) if hi in set(st["hypothesis"]) else "")
    bl = t["blocks"]
    bt = "; ".join("%s: %d из %d блоков Δ < 0" % (h, int((g["delta_pct"] < 0).sum()), len(g)) for h, g in bl.groupby("hypothesis", sort=False))
    if x == "J" and bl["upd_prev"].notna().any():
        for h, g in bl[bl["hypothesis"].isin(["H-J1", "H-J3"])].groupby("hypothesis", sort=False):
            bt += "; %s после блоков с обновлением %+.3f %%, без %+.3f %%" % (h, g.loc[g["upd_prev"] > 0, "contrib_pct"].sum(), g.loc[g["upd_prev"] == 0, "contrib_pct"].sum())
    ch = t["change"]
    chg = []
    for pair, g in ch[ch["pair"].str.startswith(m + "|")].groupby("pair", sort=False):
        v = g.set_index("key")
        chg.append("%s: p1 %.3f, S %.3f, κ %.4f — %s" % (pair, v.at["p1", "value"], v.at["S", "value"], v.at["kappa", "value"], v.at["formulation", "text"]))
    r["change"] = " || ".join(chg)
    if inp["wave"].srck_ref:            # W4+ с `srck=ref`: S-RCK — справочная база, строки семейства против него нет
        r.update(srck_p_holm_n="", srck_p_spa="", srck_verdict="справочно (S-RCK — справочная база волны)", p_holm_wave_x2="")
    k2r, k2h, k3r, k3h, btx = T.boost_text(st, x)
    r.update(k2_p_raw=_num(k2r), k2_p_holm_n=_num(k2h), k3_p_raw=_num(k3r), k3_p_holm_n=_num(k3h), boost=btx)
    r.update(d_w1a_pct=_num(rr["d_%s_pct" % C.W1A]), lo90_w1a=_num(rr["lo90_%s" % C.W1A]), hi90_w1a=_num(rr["hi90_%s" % C.W1A]), runs=runs, factorial=fac, blocks=bt, **statuses(t, inp, status))
    return r


def _append_summary(p: Path, row: dict, cols=SUMMARY_COLS) -> None:
    if p.exists():
        first = p.read_text(encoding="utf-8").split("\n", 1)[0]
        if first != ",".join(cols):
            raise SystemExit("%s: шапка ≠ колонкам плана — дописывание отказано" % p.name)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    if not p.exists():
        w.writeheader()
    w.writerow({k: row.get(k, "") for k in cols})
    prior = p.read_bytes() if p.exists() else b""
    with p.open("a", encoding="utf-8", newline="") as fh:
        fh.write(("" if not prior or prior.endswith(b"\n") else "\n") + buf.getvalue())


def _dump(cp: dict) -> str:
    return json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False)


def _cp_strict(ckpt: Path) -> dict:
    raw = Path(ckpt).read_text(encoding="utf-8")
    cp = json.loads(raw)
    if _dump(cp) != raw:
        raise SystemExit("CHECKPOINT.json: формат не indent 1 / sorted keys — слияние ключа сломало бы прочие ключи")
    return cp


def code_sha() -> dict:
    here = Path(__file__).resolve().parent
    return {p.name: C.sha(p) for p in sorted(here.glob("w1_eval*.py"))}


def _eval_files(x: str, ps: C.Paths) -> dict:
    return {n: (ps.team_rep(x) / n).read_text(encoding="utf-8") for n in wave_keys(ps.wave)[1] if (ps.team_rep(x) / n).exists()}


def commit(x: str, ps: C.Paths | None = None, status: str = PRELIM, note: str = "", now: str | None = None, controls=None, sha_want=(C.T_SHA, C.P_SHA)) -> str:
    ps, now = ps or C.Paths(), now or now_text()
    if status not in STATUSES:
        raise SystemExit("статус %r не из плана разд. 9" % status)
    cp, w = _cp_strict(ps.ckpt), ps.wave
    ek, cols = C.eval_key(x, w), wave_keys(w)[2]
    if status not in (PRELIM, VERIFIED):
        row = dict(v=w.summary_v, written_at=now, team=C.team(x, w), mechanism=note or "нет данных", status=status, remarks=note)
        row.update({} if w is C.W1 else dict(st_tech=st_tech(status), st_gain="нет данных", st_mech="нет данных", st_stat="нет данных", st_indep=INDEP))
        _append_summary(ps.summary, row, cols)
        return status
    inp = C.load_inputs(x, ps, controls, sha_want)
    t = compute(inp)
    tx, have = texts(t, inp), _eval_files(x, ps)
    if have != tx:
        raise SystemExit("EVAL_*.csv команды %s отсутствуют или ≠ пересчёту — сначала --team %s" % (x, x))
    outs = {n: _sha_text(v) for n, v in tx.items()}
    esha = _sha_text(json.dumps(outs, sort_keys=True))
    k, vsha = cp.get(ek), ""
    if status == PRELIM:
        if k is not None:
            raise SystemExit("ключ %s уже есть — повторная запись отказана" % ek)
    else:
        vp = ps.team_rep(x) / "VERIFY.md"
        if k is None or k.get("outputs") != outs or not vp.exists():
            raise SystemExit("«проверено» требует ключ %s с теми же sha таблиц и VERIFY.md" % ek)
        vsha = C.sha(vp)
    if k is None:
        hyp = {}
        labs = list(zip(("H-%s1" % x, "H-%s2" % x), T.hx(t["fam"])))[:1 if w.srck_ref else 2]
        if w is not C.W1:
            labs += [(h, h) for h, _, _ in t["fam"] if h in ("H-%s1x" % x, "H-%sK2" % x, "H-%sK3" % x, "H-%si" % x, "H-J3") or (w.generic and h not in dict(labs))]
        for lab, hid in labs:
            r = _r(t["stats"], hid)
            hyp[lab] = dict(row=hid, series=str(r["series"]), base=str(r["base"]), **{c: float(r[c]) for c in ("delta_pct", "lo90", "hi90", "p_dm", "p_holm_N", "p_spa_c")}, verdict=str(r["verdict"]))
        cp[ek] = dict(v=w.v, written_at=now, n=len(inp["tp"]), n_holm=inp["N"], n_holm_wide=inp["N_wide"], m_wave=w.m_wave, boot=S.B, boot_block=S.MEAN_BLOCK, boot_seed=S.SEED,
                      lag_main=S.nw_lag(len(inp["tp"])), outputs=outs, inputs=inp["inputs"], code=code_sha(), plan_sha256=C.sha(ps.plan) if ps.plan.exists() else "", hyp=hyp)
        _put(ps.ckpt, _dump(cp))          # ключ — до строки сводной (№ 30)
    _append_summary(ps.summary, (summary_row if w is C.W1 else summary_row2)(t, inp, status, now, esha, vsha, note), cols)
    return status


def tree_hash(ps: C.Paths) -> dict:
    fs = [ps.ckpt, ps.trials, ps.summary] + [p for x in ps.wave.teams for p in (ps.team_rep(x) / n for n in wave_keys(ps.wave)[1])]
    return {str(p): C.sha(p) for p in fs if p.exists()}


def check(xs=None, ps: C.Paths | None = None, controls=None, sha_want=(C.T_SHA, C.P_SHA)) -> list:
    ps = ps or C.Paths()
    w = ps.wave
    h0, cp = tree_hash(ps), C.read_cp(ps.ckpt)
    xs = list(xs) if xs else [x for x in w.teams if C.eval_key(x, w) in cp or _eval_files(x, ps)]
    bad = []
    for x in xs:
        inp = C.load_inputs(x, ps, controls, sha_want)
        t = compute(inp)
        tx = texts(t, inp)
        bad += [] if _eval_files(x, ps) == tx else ["%s: EVAL_*.csv ≠ пересчёту" % x]
        k = cp.get(C.eval_key(x, w))
        if k is not None:
            outs = {n: _sha_text(v) for n, v in tx.items()}
            bad += [] if k.get("outputs") == outs else ["%s: sha таблиц ≠ ключу %s" % (x, C.eval_key(x, w))]
            bad += [] if k.get("n_holm") == inp["N"] else ["%s: N ключа оценки ≠ N своей регистрации" % x]
            esha = _sha_text(json.dumps(outs, sort_keys=True))
            sm = pd.read_csv(ps.summary, dtype=str, keep_default_na=False) if ps.summary.exists() else pd.DataFrame(columns=wave_keys(w)[2])
            mine = sm[(sm["team"] == x) & sm["status"].isin([PRELIM, VERIFIED])]
            bad += [] if len(mine) and (mine["eval_sha256"] == esha).all() else ["%s: строки сводной ≠ sha таблиц" % x]
        st = t["stats"]
        print("%s: N %d / %d; %s" % (x, inp["N"], inp["N_wide"], "; ".join("%s Δ %+.4f %%, p Холма N %.4g — %s" % (hid, _r(st, hid)["delta_pct"], _r(st, hid)["p_holm_N"], _r(st, hid)["verdict"]) for hid in dict.fromkeys(T.hx(t["fam"])))))
    if not xs:
        print("нет команд с таблицами или ключом оценки")
    return bad + ([] if tree_hash(ps) == h0 else ["--check изменил выходы (№ 123)"])


def main(a: list) -> int:
    wn = "W1"
    if len(a) >= 2 and a[0] == "--wave":          # `--wave W2 …` (W2_STAT_PLAN.md); без него — W1, как прежде
        wn, a = C.wave_of(a[1]).name, a[2:]
    ps = C.Paths(wave=wn)
    if len(a) == 2 and a[0] == "--team":
        r = write_team(C.team(a[1], wn), ps)
        print("%s %s: таблицы записаны (%s), статус «%s»" % (wn, a[1], ", ".join(wave_keys(wn)[1]), PRELIM))
        return 0
    if len(a) >= 2 and a[0] == "--commit":
        opt = dict(zip(a[2::2], a[3::2]))
        if len(a) % 2 or set(opt) - {"--status", "--note"}:
            sys.exit("--commit X [--status S] [--note T]")
        print("%s %s: записано, статус «%s»" % (wn, a[1], commit(C.team(a[1], wn), ps, status=opt.get("--status", PRELIM), note=opt.get("--note", ""))))
        return 0
    if a and a[0] == "--check" and len(a) <= 2:
        b = check([C.team(a[1], wn)] if len(a) == 2 else None, ps)
        print("%s eval --check: %s" % (wn, "ok" if not b else "FAIL " + "; ".join(b)))
        return 1 if b else 0
    if a == ["--self-test"]:
        from models_v2.s18 import w1_eval_syn as Y
        b = {"W1": Y.self_test, "W2": Y.self_test_w2, "W3": Y.self_test_w3}.get(wn, lambda: Y.self_test_plan(wn))()
        print("%s eval --self-test: %s" % (wn, "ok" if not b else "FAIL " + "; ".join(b)))
        return 1 if b else 0
    sys.exit("укажите [--wave W2] --team X, --commit X [--status S] [--note T], --check [X] или --self-test")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
