"""W15 (Ж-300; `W15_STAT_PLAN.md` разд. 2.2, 5.7, 6в, 10): команда WP — ОДНА строка; оценщик `w1_eval` её не принимает (роли main 1, abl 0; как W13/W14 разд. 10).
Строки WP, `EVAL_{TABLE,STATS,YEARS}.csv` в `W15/WP/` и ключ `S.W15.WP.eval` пишет этот модуль раньше любой таблицы с p (`w15_eval --write`, `w15_doc`). Код оценщика не правится: импорт DM / бутстрапа / Холма / SPA.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение.
- `load(ps)`: ряд W15-WP1, контроль W15-DRr (ряд команды DR, только чтение), сохранённые каналы, K1–K3 — на D_M (d, t⁺, rv = rck побитно).
- `refusals(ps, cp, k)`: отказ ДО записи — нет `S.W15.WP.registered`, ряда WP1 или DRr, расхождение sha REG / CARD с ключом регистрации и ADMIT.json, допуск не пройден, sha DRr ≠ входам ключа `S.W15.DR.eval`, лишние parquet.
- `commit(ps)`: рассчитать всё в памяти → проверки → EVAL_*.csv (tmp + replace) → ключ слиянием в CHECKPOINT (формат indent 1 / sorted keys сохранён; повторная запись отказана; класс № 145).
  Холм / Бонферрони N — из ключа своей регистрации (1091). `check(ps)` — только читает.
CLI: `python3 -m models_v2.s18.w15_eval --commit-wp | --check-wp` (то же: `python3 -m models_v2.s18.w15_wp --commit-wp | --check-wp`); `--commit-wp` — только координатор (единственный писатель CHECKPOINT)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import a_eval_yr as AY
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w1_eval_tab as T
from models_v2.s18 import w15_bound as B
from models_v2.s18 import w15_eval as E

X, MAIN, DRR, V, PRELIM = "WP", "W15-WP1", "W15-DRr", "w15-eval-1", "посчитано, предварительно"
OUTS = ("EVAL_TABLE.csv", "EVAL_STATS.csv", "EVAL_YEARS.csv")
YB = (B.W9, DRR, "K1", "K2", "K3")
CODE = ("w15_wp.py", "w15_eval.py", "w15_bound.py")
TOL_ID = 1e-10


def now_text() -> str:
    return dt.datetime.now().strftime("%d.%m.%Y %H:%M:%S")


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _rel(p: Path, ps: C.Paths) -> str:
    return str(p.relative_to(ps.root)) if ps.root in p.parents else str(p)


def _dr(ps: C.Paths) -> Path:
    return ps.team_dir("DR") / (DRR + ".parquet")


def load(ps: C.Paths) -> dict:
    """Входы WP на D_M. Отказ — до расчёта; роли — ровно одна строка main = W15-WP1."""
    cp = C.read_cp(ps.ckpt)
    k = C.registered(cp, X, ps.wave)
    rows = C._rows_from(json.loads((ps.team_rep(X) / "REG.json").read_text(encoding="utf-8"))["rows"])
    if [(r["id"], r["role"]) for r in rows] != [(MAIN, "main")]:
        raise SystemExit("WP: REG.json — не одна строка main %s (%s) — оценка отказана" % (MAIN, [(r["id"], r["role"]) for r in rows]))
    rk = pd.read_parquet(ps.rck)
    if len(rk) != C.N_D or C.dates_sha(rk["d"], rk["t_plus"]) != (C.T_SHA, C.P_SHA):
        raise SystemExit("rck.parquet: не 2198 пар или sha дат ≠ пакету — оценка отказана")
    paths = {MAIN: ps.team_dir(X) / (MAIN + ".parquet"), DRR: _dr(ps)}
    gone = [_rel(p, ps) for p in paths.values() if not p.exists()]
    if gone:
        raise SystemExit("нет рядов %s — оценка отказана" % ", ".join(gone))
    fr = {n: C.frame(n, p, rk) for n, p in paths.items()}
    fr["S-RCK"], fr["S-RCD"] = C.frame("S-RCK", ps.rck, rk), C.frame("S-RCD", ps.rcd, rk)
    saved = [ps.root / rel for _, rel, _ in ps.wave.saved]
    for (nm, _, _), p in zip(ps.wave.saved, saved):
        fr[nm] = C.frame(nm, p, rk)
    F = {n: a["F"].to_numpy(float) for n, a in fr.items()}
    F.update({n: np.asarray(v, float) for n, v in C.real_controls(rk).items()})
    ins = {_rel(p, ps): C.sha(p) for p in list(paths.values()) + [ps.rck, ps.rcd, ps.team_rep(X) / "REG.json"] + saved if p.exists()}
    return dict(team=X, rows=rows, key=k, N=k["n"], N_wide=k["n_wide"], rv=rk["rv"].to_numpy(float), tp=pd.DatetimeIndex(rk["t_plus"]), d=pd.DatetimeIndex(rk["d"]), F=F, L={}, frames=fr, inputs=ins)


def refusals(ps: C.Paths, cp: dict, k: dict) -> list:
    """Условия отказа до записи (разд. «EW»): sha REG / CARD, допуск, ряды, DRr против входов ключа `S.W15.DR.eval`."""
    bad, rep, ek = [], ps.team_rep(X), C.eval_key("DR", ps.wave)
    for nm, f in (("reg_sha256", "REG.json"), ("card_sha256", "CARD.md")):
        if not (rep / f).exists() or C.sha(rep / f) != k.get(nm):
            bad.append("%s ≠ %s ключа регистрации" % (f, nm))
    ap = rep / "ADMIT.json"
    a = json.loads(ap.read_text(encoding="utf-8")) if ap.exists() else {}
    if not (a.get("admitted") is True and a.get("fail") == {} and a.get("read_only") is True):
        bad.append("ADMIT.json: допуск не пройден или файла нет")
    for rel, h in a.get("sha256", {}).get("files", {}).items():
        if rel.endswith(("REG.json", "CARD.md")) and ((ps.root / rel).exists() and C.sha(ps.root / rel) != h):
            bad.append("%s ≠ sha в ADMIT.json" % rel)
    td = ps.team_dir(X)
    have = sorted(p.stem for p in td.glob("*.parquet")) if td.exists() else []
    if have != [MAIN]:
        bad.append("ряды WP в %s: %s ≠ [%s]" % (_rel(td, ps), have, MAIN))
    dk, d = cp.get(ek), _dr(ps)
    if dk is None:
        bad.append("нет ключа %s (контроль DRr)" % ek)
    elif not d.exists() or dk.get("inputs", {}).get(_rel(d, ps)) != C.sha(d):
        bad.append("sha %s ≠ входам ключа %s" % (DRR, ek))
    if C.reg_key("DR", ps.wave) not in cp or cp[C.reg_key("DR", ps.wave)].get("n") != k.get("n"):
        bad.append("N регистрации DR ≠ N регистрации WP")
    return bad


def _fam(kind: str, hid: str, b: str, ls: dict, tp, N: int, ctl: str) -> dict:
    r = AT._row(kind, "M", hid, MAIN, b, ls, tp, np.ones(len(tp), bool))
    ps_ = float(T.spa_blocks(ls, [(hid, MAIN, b)])[b][1]["p_c"])
    ph = float(S.holm_n([r["p_dm"]], N)[0])
    r.update(p_spa_c=ps_, p_holm_N=ph, p_holm_wave=float(S.holm_n([r["p_dm"]], C.wave_of(E.WAVE).m_wave)[0]) if ctl else np.nan, n_holm=N,
             verdict=E._verdict(r["delta_pct"], r["p_dm"], ph, ps_, 0.05, ctl, E.MECH.get(X, "")))
    return r


def stats(ls: dict, tp, N: int) -> tuple:
    """H-WP:ctl (main против DRr, SPA, Холм N); `ref|WP1|W9-U1n` (строка 6а модуля; ключ для сверки `_tie`); справочные против E.REFS и числовых (только p DM)."""
    ctl, w9 = _fam("main", "H-WP:ctl", DRR, ls, tp, N, DRR), _fam("reference", "ref|%s|%s" % (MAIN, B.W9), B.W9, ls, tp, N, "")
    ref = [AT._row("reference", "M", "ref|%s|%s" % (MAIN, b), MAIN, b, ls, tp, np.ones(len(tp), bool)) for b in E.REFS + E.NUM_ONLY]
    df = pd.DataFrame([ctl, w9] + ref)
    df["n_holm"], df["B"] = N, S.B
    hyp = {lab: dict(row=r["hypothesis"], series=r["series"], base=r["base"], verdict=r["verdict"], **{c: float(r[c]) for c in ("delta_pct", "lo90", "hi90", "p_dm", "p_holm_N", "p_spa_c")})
           for lab, r in (("H-WP:ctl", ctl), ("H-WP:U1n", w9))}
    return df, hyp


def table(ls: dict, tp) -> pd.DataFrame:
    idx, q, out = S.idx_for(len(tp)), {k: float(ls[k].mean()) for k in ls}, []
    for k in (MAIN, DRR, B.W9, "S-RCK", "S-RCD", "K1", "K2", "K3"):
        r = dict(series=k, role="main" if k == MAIN else "control (не пересчитывается)", n=len(tp), first_tplus=str(tp.min().date()), last_tplus=str(tp.max().date()), qlike=q[k])
        for b in YB:
            ci = S.boot_ci(ls[k], ls[b], idx) if k == MAIN else dict(lo90=np.nan, hi90=np.nan)
            r["d_%s_pct" % b], r["lo90_%s" % b], r["hi90_%s" % b] = 100.0 * (q[k] - q[b]) / q[b], ci["lo90"], ci["hi90"]
        out.append(r)
    return pd.DataFrame(out)


def years(ls: dict, tp) -> pd.DataFrame:
    yrs = AY.years(tp, {k: ls[k] for k in sorted({MAIN, *YB})}, [(MAIN, b) for b in YB])
    if not AY.identity_gap(yrs) <= TOL_ID:
        raise SystemExit("WP: Σ вкладов периодов ≠ Δ (> %g) — оценка отказана" % TOL_ID)
    return yrs


def head(inp: dict, ps: C.Paths) -> str:
    tp = inp["tp"]
    return ("# %s · статус: %s · команда WP · DEVELOPMENT / HISTORICAL WALK-FORWARD, %s · строки пишет модуль W15 (оценщик w1_eval отказывает команде из одной строки: main 1, abl 0; план W15 разд. 2.2, 5.7)\n"
            "# D_M: t⁺ %s…%s, n = %d; l = RV/F − ln(RV/F) − 1, QLIKE = среднее дневных потерь (без обрезки); Δ в %% QLIKE базы, минус — лучше; N Холма %d / %d из %s; m волны %d; B = %d, блок %d, seed %d; DM NW лаг %d\n"
            "# входы sha256: %s\n") % (V, PRELIM, T.HIST, tp.min().date(), tp.max().date(), len(tp), inp["N"], inp["N_wide"], C.reg_key(X, ps.wave), C.wave_of(E.WAVE).m_wave,
                                      S.B, S.MEAN_BLOCK, S.SEED, S.nw_lag(len(tp)), "; ".join("%s=%s" % kv for kv in sorted(inp["inputs"].items())))


def compute(ps: C.Paths) -> tuple:
    inp = load(ps)
    ls = T.losses(inp["rv"], inp["F"])
    st, hyp = stats(ls, inp["tp"], inp["N"])
    res = dict(EVAL_TABLE=table(ls, inp["tp"]), EVAL_STATS=st, EVAL_YEARS=years(ls, inp["tp"]))
    h = head(inp, ps)
    return inp, hyp, {n: h + res[n[:-4]].to_csv(index=False, lineterminator="\n", float_format="%.12g") for n in OUTS}


def _dump(cp: dict) -> str:
    return json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False)


def _cp_strict(p: Path) -> dict:
    raw = Path(p).read_text(encoding="utf-8")
    cp = json.loads(raw)
    if _dump(cp) != raw:
        raise SystemExit("CHECKPOINT.json: формат не indent 1 / sorted keys — слияние ключа сломало бы прочие ключи")
    return cp


def _put(p: Path, s: str) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(s, encoding="utf-8")
    tmp.replace(p)


def code_sha() -> dict:
    here = Path(__file__).resolve().parent
    return {p.name: C.sha(p) for p in sorted(here.glob("w1_eval*.py")) + [here / n for n in CODE]}


def _hashes(ps: C.Paths) -> dict:
    return {**E._hashes(ps), **{n: C.sha(ps.team_rep(X) / n) for n in OUTS if (ps.team_rep(X) / n).exists()}}


def commit(ps: C.Paths | None = None, now: str | None = None) -> str:
    ps, now = ps or C.Paths(wave=E.WAVE), now or now_text()
    ek, h0 = C.eval_key(X, ps.wave), E._hashes(ps)
    cp = _cp_strict(ps.ckpt)
    if ek in cp:
        raise SystemExit("ключ %s уже есть — повторная запись отказана" % ek)
    bad = refusals(ps, cp, C.registered(cp, X, ps.wave))
    if bad:
        raise SystemExit("; ".join(bad) + " — запись отказана до первого файла")
    inp, hyp, tx = compute(ps)
    for n, s in tx.items():
        p = ps.team_rep(X) / n
        if p.exists() and p.read_text(encoding="utf-8") != s:
            raise SystemExit("%s есть и ≠ пересчёту — перезапись отказана" % n)
    if E._hashes(ps) != h0:
        raise SystemExit("CHECKPOINT/ALL_TRIALS изменились во время расчёта — отказ до записи")
    for n, s in tx.items():
        _put(ps.team_rep(X) / n, s)
    cp = _cp_strict(ps.ckpt)
    if E._hashes(ps) != h0 or ek in cp:
        raise SystemExit("CHECKPOINT изменился во время записи таблиц — ключ не записан")
    cp[ek] = dict(v=V, written_at=now, n=len(inp["tp"]), n_holm=inp["N"], n_holm_wide=inp["N_wide"], m_wave=C.wave_of(E.WAVE).m_wave, boot=S.B, boot_block=S.MEAN_BLOCK, boot_seed=S.SEED,
                  lag_main=S.nw_lag(len(inp["tp"])), outputs={n: sha_text(s) for n, s in tx.items()}, inputs=inp["inputs"], code=code_sha(),
                  plan_sha256=C.sha(ps.plan) if ps.plan.exists() else "", hyp=hyp)
    _put(ps.ckpt, _dump(cp))
    return ek


def check(ps: C.Paths | None = None) -> list:
    """Только читает: файлы и ключ = пересчёту из рядов; N ключа = N своей регистрации; sha выходов, CHECKPOINT, ALL_TRIALS до и после."""
    ps = ps or C.Paths(wave=E.WAVE)
    h0, cp, ek = _hashes(ps), C.read_cp(ps.ckpt), C.eval_key(X, ps.wave)
    k = cp.get(ek)
    if k is None:
        return ["нет ключа %s" % ek]
    reg = C.registered(cp, X, ps.wave)
    bad = refusals(ps, cp, reg)
    inp, hyp, tx = compute(ps)
    for n, s in tx.items():
        p = ps.team_rep(X) / n
        bad += [] if p.exists() and p.read_text(encoding="utf-8") == s else ["%s: файл ≠ пересчёту из рядов" % n]
    bad += [] if k.get("outputs") == {n: sha_text(s) for n, s in tx.items()} else ["sha таблиц ≠ ключу %s" % ek]
    bad += [] if (k.get("n_holm"), k.get("n_holm_wide")) == (reg["n"], reg["n_wide"]) else ["N ключа оценки ≠ N своей регистрации"]
    bad += [] if k.get("hyp") == hyp and k.get("inputs") == inp["inputs"] and k.get("v") == V else ["hyp / inputs / v ключа ≠ пересчёту"]
    return bad + ([] if _hashes(ps) == h0 else ["--check-wp изменил выходы (№ 123)"])


def main(a: list) -> int:
    if a == ["--commit-wp"]:
        print("W15 WP: записан ключ %s; таблицы %s" % (commit(), ", ".join(OUTS)))
        return 0
    if a == ["--check-wp"]:
        b = check()
        print("W15 WP --check-wp: %s" % ("OK: EVAL_*.csv и ключ S.W15.WP.eval = пересчёту; CHECKPOINT/ALL_TRIALS не тронуты" if not b else "FAIL " + "; ".join(b)))
        return 1 if b else 0
    print("использование: --commit-wp | --check-wp")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
