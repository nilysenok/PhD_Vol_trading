"""W1-EVAL (Ж-274 пп. 6, 8, 9; `docs/otchety/harj_struct/W1/W1_STAT_PLAN.md`): единый оценщик волны W1 — одна реализация QLIKE / Δ / бутстрапа / DM / Холма / SPA / лет / компенсации для всех команд.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение.
Выходы: `docs/otchety/harj_struct/W1/<X>/EVAL_{TABLE,STATS,YEARS,CHANGE}.csv` (`--team`, шапка «посчитано, предварительно»); ключ `S.W1.<X>.eval` в CHECKPOINT слиянием и строка `W1_SUMMARY.csv` (`--commit`, только координатор; ключ — до строки, № 30; сводная только дописывается).
Холм: N и N_wide — из СВОЕГО ключа `S.W1.<X>.registered` (№ 178, № 103). `--check` только читает (sha256 выходов, CHECKPOINT, ALL_TRIALS до и после; № 123).
Публичное API: `OUTS`, `SUMMARY_COLS`, `STATUSES`; `compute(inp) -> dict`, `texts(t, inp) -> {имя: csv}`, `write_team(x, ps)`, `commit(x, ps, status, note, now)`, `check(xs, ps) -> list`, `summary_row(t, inp, status, ...)`.
Запуск: `python3 -W ignore -m models_v2.s18.w1_eval --team X | --commit X [--status S] [--note T] | --check [X] | --self-test` (env `W1_ROOT` — копия дерева)."""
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


def compute(inp: dict) -> dict:
    x, rv, tp, d, F, rows = inp["team"], inp["rv"], inp["tp"], inp["d"], inp["F"], inp["rows"]
    ls = dict(T.losses(rv, F), **inp.get("L", {}))
    fam, ref = T.family(x, rows), T.reference(rows)
    return dict(table=T.table(rv, tp, F, ls, rows), stats=T.stats(tp, d, ls, fam, ref, inp["N"], inp["N_wide"]), years=T.years(tp, ls, fam, ref), change=T.change(rv, d, F, inp["frames"], rows), fam=fam)


def head(inp: dict) -> str:
    tp = inp["tp"]
    return ("# %s · статус: %s · команда %s · DEVELOPMENT / HISTORICAL WALK-FORWARD, %s\n# D_M: t⁺ %s…%s, n = %d; l = RV/F − ln(RV/F) − 1, QLIKE = среднее дневных потерь (без обрезки); Δ в %% QLIKE базы, минус — лучше; "
            "N Холма %d / %d из %s; m волны %d; B = %d, блок %d, seed %d; DM NW лаг %d\n# входы sha256: %s\n") % (
        C.V, PRELIM, inp["team"], T.HIST, tp.min().date(), tp.max().date(), len(tp), inp["N"], inp["N_wide"], C.reg_key(inp["team"]), C.M_WAVE, S.B, S.MEAN_BLOCK, S.SEED, S.nw_lag(len(tp)),
        "; ".join("%s=%s" % kv for kv in sorted(inp["inputs"].items())))


def texts(t: dict, inp: dict) -> dict:
    h = head(inp)
    return {n: h + t[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for k, n in zip(KEYS, OUTS)}


def _put(p: Path, s: str) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(s, encoding="utf-8")
    tmp.replace(p)


def write_team(x: str, ps: C.Paths | None = None, controls=None, sha_want=(C.T_SHA, C.P_SHA)) -> dict:
    ps = ps or C.Paths()
    if C.eval_key(x) in C.read_cp(ps.ckpt):
        raise SystemExit("ключ %s уже есть — таблицы команды закреплены, перезапись отказана" % C.eval_key(x))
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


def _append_summary(p: Path, row: dict) -> None:
    if p.exists():
        first = p.read_text(encoding="utf-8").split("\n", 1)[0]
        if first != ",".join(SUMMARY_COLS):
            raise SystemExit("%s: шапка ≠ колонкам плана — дописывание отказано" % p.name)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=SUMMARY_COLS, lineterminator="\n")
    if not p.exists():
        w.writeheader()
    w.writerow({k: row.get(k, "") for k in SUMMARY_COLS})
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
    return {n: (ps.team_rep(x) / n).read_text(encoding="utf-8") for n in OUTS if (ps.team_rep(x) / n).exists()}


def commit(x: str, ps: C.Paths | None = None, status: str = PRELIM, note: str = "", now: str | None = None, controls=None, sha_want=(C.T_SHA, C.P_SHA)) -> str:
    ps, now = ps or C.Paths(), now or now_text()
    if status not in STATUSES:
        raise SystemExit("статус %r не из плана разд. 9" % status)
    cp = _cp_strict(ps.ckpt)
    if status not in (PRELIM, VERIFIED):
        _append_summary(ps.summary, dict(v=SUMMARY_V, written_at=now, team=C.team(x), mechanism=note or "нет данных", status=status, remarks=note))
        return status
    inp = C.load_inputs(x, ps, controls, sha_want)
    t = compute(inp)
    tx, have = texts(t, inp), _eval_files(x, ps)
    if have != tx:
        raise SystemExit("EVAL_*.csv команды %s отсутствуют или ≠ пересчёту — сначала --team %s" % (x, x))
    outs = {n: _sha_text(v) for n, v in tx.items()}
    esha = _sha_text(json.dumps(outs, sort_keys=True))
    k, vsha = cp.get(C.eval_key(x)), ""
    if status == PRELIM:
        if k is not None:
            raise SystemExit("ключ %s уже есть — повторная запись отказана" % C.eval_key(x))
    else:
        vp = ps.team_rep(x) / "VERIFY.md"
        if k is None or k.get("outputs") != outs or not vp.exists():
            raise SystemExit("«проверено» требует ключ %s с теми же sha таблиц и VERIFY.md" % C.eval_key(x))
        vsha = C.sha(vp)
    if k is None:
        hyp = {}
        for lab, hid in zip(("H-%s1" % x, "H-%s2" % x), T.hx(t["fam"])):
            r = _r(t["stats"], hid)
            hyp[lab] = dict(row=hid, series=str(r["series"]), base=str(r["base"]), **{c: float(r[c]) for c in ("delta_pct", "lo90", "hi90", "p_dm", "p_holm_N", "p_spa_c")}, verdict=str(r["verdict"]))
        cp[C.eval_key(x)] = dict(v=C.V, written_at=now, n=len(inp["tp"]), n_holm=inp["N"], n_holm_wide=inp["N_wide"], m_wave=C.M_WAVE, boot=S.B, boot_block=S.MEAN_BLOCK, boot_seed=S.SEED,
                                 lag_main=S.nw_lag(len(inp["tp"])), outputs=outs, inputs=inp["inputs"], code=code_sha(), plan_sha256=C.sha(ps.plan) if ps.plan.exists() else "", hyp=hyp)
        _put(ps.ckpt, _dump(cp))          # ключ — до строки сводной (№ 30)
    _append_summary(ps.summary, summary_row(t, inp, status, now, esha, vsha, note))
    return status


def tree_hash(ps: C.Paths) -> dict:
    fs = [ps.ckpt, ps.trials, ps.summary] + [p for x in C.TEAMS for p in (ps.team_rep(x) / n for n in OUTS)]
    return {str(p): C.sha(p) for p in fs if p.exists()}


def check(xs=None, ps: C.Paths | None = None, controls=None, sha_want=(C.T_SHA, C.P_SHA)) -> list:
    ps = ps or C.Paths()
    h0, cp = tree_hash(ps), C.read_cp(ps.ckpt)
    xs = list(xs) if xs else [x for x in C.TEAMS if C.eval_key(x) in cp or _eval_files(x, ps)]
    bad = []
    for x in xs:
        inp = C.load_inputs(x, ps, controls, sha_want)
        t = compute(inp)
        tx = texts(t, inp)
        bad += [] if _eval_files(x, ps) == tx else ["%s: EVAL_*.csv ≠ пересчёту" % x]
        k = cp.get(C.eval_key(x))
        if k is not None:
            outs = {n: _sha_text(v) for n, v in tx.items()}
            bad += [] if k.get("outputs") == outs else ["%s: sha таблиц ≠ ключу %s" % (x, C.eval_key(x))]
            bad += [] if k.get("n_holm") == inp["N"] else ["%s: N ключа оценки ≠ N своей регистрации" % x]
            esha = _sha_text(json.dumps(outs, sort_keys=True))
            sm = pd.read_csv(ps.summary, dtype=str, keep_default_na=False) if ps.summary.exists() else pd.DataFrame(columns=SUMMARY_COLS)
            mine = sm[(sm["team"] == x) & sm["status"].isin([PRELIM, VERIFIED])]
            bad += [] if len(mine) and (mine["eval_sha256"] == esha).all() else ["%s: строки сводной ≠ sha таблиц" % x]
        st = t["stats"]
        print("%s: N %d / %d; %s" % (x, inp["N"], inp["N_wide"], "; ".join("%s Δ %+.4f %%, p Холма N %.4g — %s" % (hid, _r(st, hid)["delta_pct"], _r(st, hid)["p_holm_N"], _r(st, hid)["verdict"]) for hid in dict.fromkeys(T.hx(t["fam"])))))
    if not xs:
        print("нет команд с таблицами или ключом оценки")
    return bad + ([] if tree_hash(ps) == h0 else ["--check изменил выходы (№ 123)"])


def main(a: list) -> int:
    if len(a) == 2 and a[0] == "--team":
        r = write_team(C.team(a[1]))
        print("W1 %s: таблицы записаны (%s), статус «%s»" % (a[1], ", ".join(OUTS), PRELIM))
        return 0
    if len(a) >= 2 and a[0] == "--commit":
        opt = dict(zip(a[2::2], a[3::2]))
        if len(a) % 2 or set(opt) - {"--status", "--note"}:
            sys.exit("--commit X [--status S] [--note T]")
        print("W1 %s: записано, статус «%s»" % (a[1], commit(C.team(a[1]), status=opt.get("--status", PRELIM), note=opt.get("--note", ""))))
        return 0
    if a and a[0] == "--check" and len(a) <= 2:
        b = check([C.team(a[1])] if len(a) == 2 else None)
        print("W1 eval --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        return 1 if b else 0
    if a == ["--self-test"]:
        from models_v2.s18 import w1_eval_syn as Y
        b = Y.self_test()
        print("W1 eval --self-test: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        return 1 if b else 0
    sys.exit("укажите --team X, --commit X [--status S] [--note T], --check [X] или --self-test")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
