"""RG (Ж-305; `STAT_PLAN.md` разд. 4, 9, 10): оценка пилота RG по сохранённым рядам `data/regen/harj_struct/DRE/RG/RG-{e,r,s}.parquet` и ключам CHECKPOINT.
Статус: разведочный пилот на изученной истории, правило выбрано после просмотра Ж-304; не подтверждение. N программы — только из `S.RG.registered` (не число строк, не максимум по ключам, не N ключа DR).
Публичное API: `compute(ps=None) -> dict`; `texts(res) -> {имя: текст}`; `write(ps=None)`; `check(ps=None) -> list` (только читает).
`write`: все проверки и таблицы — в памяти до первой записи; существующий файл с иным содержимым — отказ; ключ `S.RG.eval` (sha рядов, кода, выходов) пишется раньше таблиц, атомарно, остальные ключи побитно.
CLI: `python3 -W ignore -m models_v2.s18.drg_eval --write | --check`."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import drg_doc as DOC
from models_v2.s18 import drg_eval_t as T
from models_v2.s18 import dre_dx_feat as DX
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w1_eval_tab as WT
from models_v2.s18 import w15_eval as E

V, IDS, KEY_REG, KEY_EVAL = "drg-eval-1", (T.RGE, T.RGR, T.RGS), "S.RG.registered", "S.RG.eval"
REP, DATA, DRE_DIR = "docs/otchety/harj_struct/DRE/RG", "data/regen/harj_struct/DRE/RG", "docs/otchety/harj_struct/DRE"
OUT = {"RG_MAIN.csv": ("main", "rg-main-1"), "RG_BOUND.csv": ("bound", "rg-bound-1"), "RG_REGIME.csv": ("regime", "rg-regime-1"), "RG_YEARS.csv": ("years", "rg-years-1"), "RG_TIES.csv": ("ties", "rg-ties-1")}
REPORT = "RG_REPORT.md"
CODE = ("drg_eval.py", "drg_eval_t.py", "drg_doc.py")
STATUS = "разведочный пилот на изученной истории (2018-01-04…2026-11-10, 2198 дат t⁺, 24.02.2022 входит); правило выбрано после просмотра Ж-304; не независимая проверка гипотезы"


def registered(cp: dict) -> dict:
    k = cp.get(KEY_REG)
    ks = ("n", "n_base", "n_wide", "n_wide_base", "rows")
    if not (isinstance(k, dict) and all(isinstance(k.get(f), int) for f in ks) and isinstance(k.get("ids"), list)):
        raise SystemExit("нет %s с n, n_base, n_wide, n_wide_base, rows, ids — оценка отказана" % KEY_REG)
    bad = []
    if k["n"] != k["n_base"] + k["rows"] or k["n_wide"] < k["n_wide_base"] + 2 * k["rows"]:
        bad.append("n ≠ n_base + rows или n_wide < n_wide_base + 2·rows")
    if sorted(k["ids"]) != sorted(IDS) or k["rows"] != len(IDS):
        bad.append("ids %s ≠ %s" % (k["ids"], list(IDS)))
    if bad:
        raise SystemExit("%s: %s — оценка отказана" % (KEY_REG, "; ".join(bad)))
    return k


def _sha_code() -> dict:
    here = Path(__file__).resolve().parent
    return {n: C.sha(here / n) for n in CODE}


def load(ps: C.Paths) -> dict:
    """Ряды DR и контроли — `w15_eval.load("DR")` (N оттуда не берётся); ряды RG — parquet с проверкой d, t⁺, rv = rck побитно, F > 0, sha = ключу `S.RG.eval` (если он есть)."""
    cp = C.read_cp(ps.ckpt)
    reg = registered(cp)
    inp = E.load("DR", ps)
    rk = pd.read_parquet(ps.rck)
    F, sha, cols = dict(inp["F"]), {}, {}
    for i in IDS:
        p = ps.root / DATA / (i + ".parquet")
        if not p.exists():
            raise SystemExit("нет ряда %s — оценка отказана" % p)
        a = C.frame(i, p, rk)
        miss = [c for c in ("src", "label", "rv_d", "q", "n_hist") if c not in a]
        if miss:
            raise SystemExit("%s: нет колонок %s — оценка отказана" % (i, miss))
        F[i], sha[i], cols[i] = a["F"].to_numpy(float), C.sha(p), a
    ek = cp.get(KEY_EVAL)
    if ek is not None and ek.get("series_sha256") != sha:
        raise SystemExit("sha рядов RG ≠ ключу %s — оценка отказана" % KEY_EVAL)
    ls = dict(WT.losses(inp["rv"], F), **inp.get("L", {}))
    return dict(rv=inp["rv"], tp=pd.DatetimeIndex(inp["tp"]), d=pd.DatetimeIndex(inp["d"]), F=F, ls=ls, N=reg["n"], reg=reg, sha=sha, cols=cols, inputs=dict(inp["inputs"]), cp=cp)


def _same(a, b) -> bool:
    return np.array_equal(np.asarray(a, float).view(np.int64), np.asarray(b, float).view(np.int64))


def _ties_check(ps: C.Paths, L: dict) -> list:
    """STAT_PLAN разд. 9: источник каждой строки, метки против `dre_dx_feat`, счёты и вклады против `DX_T4.csv`, Q и строка DRe против `DRE_HIST_T1.csv`."""
    F, cols, ls, tp, rv = L["F"], L["cols"], L["ls"], L["tp"], L["rv"]
    out, src = [], {T.RGE: T.DRE, T.RGR: T.DRR, T.RGS: T.DRE}
    for i, a in cols.items():
        s = a["src"].to_numpy(object)
        want = np.where(s == "W9", F[T.W9], F[T.DRE] if src[i] == T.DRE else F[T.DRR])
        if not set(s) <= {"W9", src[i][4:]} or not _same(want, F[i]):
            raise SystemExit("%s: строка ≠ выбранному источнику (src) побитно — оценка отказана" % i)
    out.append("каждая строка RG-e / RG-r / RG-s побитно равна выбранному архивному ряду")
    A = dict(d=L["d"].to_numpy("datetime64[ns]"), tp=tp.to_numpy("datetime64[ns]"), rv=rv, F0=F[T.W9], Fe=F[T.DRE], Fr=F[T.DRR], x=np.full(len(rv), np.nan))
    f = DX.features(A)["lab"]["f"]
    top = cols[T.RGE]["label"].to_numpy(object) == "верх"
    if not np.array_equal(top, f == "RV_d верх"):
        raise SystemExit("метка «верх» RG ≠ признак f «RV_d верх» (dre_dx_feat) — оценка отказана")
    t4 = pd.read_csv(ps.root / DRE_DIR / "DX/DX_T4.csv", comment="#")
    t4 = t4[t4["feature"] == "f"].set_index("value")
    act = F[T.DRE] != F[T.W9]
    for g, n_, na in (("RV_d верх", int(top.sum()), int((top & act).sum())), ("мало истории", int((f == "мало истории").sum()), 0), ("нет RV_d", int((f == "нет RV_d").sum()), int(((f == "нет RV_d") & act).sum()))):
        if int(t4.loc[g, "n"]) != n_ or int(t4.loc[g, "n_active"]) != na:
            raise SystemExit("счёты метки %s ≠ DX_T4.csv — оценка отказана" % g)
    t1 = pd.read_csv(ps.root / DRE_DIR / "DRE_HIST_T1.csv", comment="#").set_index("base")
    for b, k in ((T.W9, T.W9), (T.DRR, T.DRR), ("K1", "K1"), ("K2", "K2"), ("K3", "K3")):
        if "%.12g" % ls[k].mean() != "%.12g" % t1.loc[b, "qlike_base"]:
            raise SystemExit("Q %s ≠ DRE_HIST_T1.csv — оценка отказана" % k)
    r = E.row("RG", "6б", "сверка", "сверка", T.DRE, T.W9, ls, tp, 1)
    for a, b in (("delta_pct", "delta_pct"), ("p_dm", "p_dm"), ("lo90_pct", "lo90_pct"), ("hi90_pct", "hi90_pct")):
        if "%.12g" % r[a] != "%.12g" % t1.loc[T.W9, b]:
            raise SystemExit("DRe против W9: %s ≠ DRE_HIST_T1.csv — оценка отказана" % a)
    out.append("метка = признак f; счёты, Q рядов и строка DRe против W9 = DX_T4.csv / DRE_HIST_T1.csv")
    return out, t4, f


def compute(ps: C.Paths | None = None) -> dict:
    ps = ps or C.Paths(wave=E.WAVE)
    L = load(ps)
    ls, F, tp, N = L["ls"], L["F"], L["tp"], L["N"]
    if len(tp) != 2198 or int((tp == E.DAY).sum()) != 1:
        raise SystemExit("не 2198 дат или 24.02.2022 не одна — оценка отказана")
    chk, t4, f = _ties_check(ps, L)
    main = T.main_rows(ls, tp, N)
    r2 = main[main["hypothesis"] == "RG-e:W9"].iloc[0]
    if "%.12g" % r2["delta_pct"] != "%.12g" % t4.loc["RV_d верх", "contrib_dre"]:
        raise SystemExit("Δ % RG-e к W9 ≠ вкладу группы «RV_d верх» DX_T4.csv — оценка отказана")
    qw = float(ls[T.W9].mean())
    dq = float(ls[T.RGE].mean() - ls[T.DRE].mean())
    other = -float(t4.loc[["RV_d низ", "RV_d сред", "мало истории", "нет RV_d"], "contrib_dre"].sum()) * qw / 100.0
    if abs(dq - other) > 1e-9:
        raise SystemExit("Δ_Q R1 ≠ −Σ вкладов остальных групп f (%.3g) — оценка отказана" % abs(dq - other))
    chk.append("Δ % RG-e к W9 = вклад «RV_d верх» (12 знач. цифр); Δ_Q R1 = −Σ вкладов остальных групп (1e-9)")
    adm = ps.root / REP / "ADMIT.json"
    if not adm.exists():
        raise SystemExit("нет ADMIT.json — допуск обязателен — оценка отказана")
    if L["reg"].get("admit_sha256") not in (None, C.sha(adm)):
        raise SystemExit("sha ADMIT.json ≠ ключу %s — оценка отказана" % KEY_REG)
    res = dict(main=main, bound=T.bound_rows(ls, F, tp, N), regime=T.regime(ls, F, f, L["rv"], tp), years=T.years(ls, F, tp), ties=T.ties(ls, F), N=N, reg=L["reg"], sha=L["sha"],
               inputs=L["inputs"], checks=chk, admit=json.loads(adm.read_text(encoding="utf-8")), verify=DOC.verified(ps.root / REP), root=ps.root)
    return res


def head(name: str, v: str, res: dict) -> str:
    code = "; ".join("%s=%s" % kv for kv in _sha_code().items())
    ins = "; ".join("%s=%s" % kv for kv in sorted(res["inputs"].items()))
    ser = "; ".join("%s=%s" % kv for kv in res["sha"].items())
    return "# %s · %s · статус: %s\n# код sha256: %s\n# входы sha256: %s; ряды RG: %s\n# N программы %d из ключа %s; Холм внутри 8 строк; B = 10000, блок 20, seed 0\n" % (v, name, STATUS, code, ins, ser, res["N"], KEY_REG)


def texts(res: dict) -> dict:
    tx = {n: head(n, v, res) + res[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for n, (k, v) in OUT.items()}
    tx[REPORT] = DOC.report(res, head(REPORT, DOC.V, res))
    return tx


def _hashes(ps: C.Paths) -> dict:
    return {p.name: C.sha(p) for p in (ps.ckpt, ps.trials)}


def _dump(cp: dict) -> str:
    return json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False)


def _put(p: Path, s: str) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(s, encoding="utf-8")
    tmp.replace(p)


def _key(res: dict, tx: dict, ps: C.Paths) -> dict:
    plan = ps.root / REP / "STAT_PLAN.md"
    return dict(v=V, written_at=datetime.now().astimezone().isoformat(timespec="seconds"), n_holm=res["N"], series_sha256=res["sha"], code_sha256=_sha_code(),
                outputs_sha256={n: __import__("hashlib").sha256(s.encode()).hexdigest() for n, s in tx.items()}, plan_sha256=C.sha(plan) if plan.exists() else "")


def write(ps: C.Paths | None = None) -> dict:
    ps = ps or C.Paths(wave=E.WAVE)
    h0, raw = _hashes(ps), ps.ckpt.read_text(encoding="utf-8")
    cp = json.loads(raw)
    if _dump(cp) != raw:
        raise SystemExit("CHECKPOINT.json: формат не indent 1 / sorted keys — слияние ключа сломало бы прочие ключи")
    res = compute(ps)
    tx, d = texts(res), ps.root / REP
    stale = [n for n, s in tx.items() if (d / n).exists() and (d / n).read_text(encoding="utf-8") != s]
    if stale or not d.is_dir():
        raise SystemExit("файл уже есть с иным содержимым: %s (или нет каталога) — запись отказана до записи" % ", ".join(stale))
    if _hashes(ps) != h0:
        raise SystemExit("CHECKPOINT/ALL_TRIALS изменились во время расчёта — отказ до записи")
    if KEY_EVAL not in cp:
        new = dict(cp)
        new[KEY_EVAL] = _key(res, tx, ps)
        _put(ps.ckpt, _dump(new))                                 # ключ — раньше любой таблицы с p
    for n, s in tx.items():
        if not (d / n).exists():
            _put(d / n, s)
    after = json.loads(ps.ckpt.read_text(encoding="utf-8"))
    if C.sha(ps.trials) != h0[ps.trials.name] or {k: v for k, v in after.items() if k != KEY_EVAL} != {k: v for k, v in cp.items() if k != KEY_EVAL}:
        raise SystemExit("CHECKPOINT/ALL_TRIALS изменились сверх ключа %s" % KEY_EVAL)
    return res


def check(ps: C.Paths | None = None) -> list:
    ps = ps or C.Paths(wave=E.WAVE)
    d, h0 = ps.root / REP, _hashes(ps)
    snap = {p.name: C.sha(p) for p in d.glob("*") if p.is_file()}
    cp = C.read_cp(ps.ckpt)
    bad = [] if KEY_EVAL in cp else ["нет ключа %s — таблицы с p без ключа" % KEY_EVAL]
    res = compute(ps)
    tx = texts(res)
    for n, s in tx.items():
        p = d / n
        if not p.exists() or p.read_text(encoding="utf-8") != s:
            bad.append("%s: файл ≠ пересчёту из рядов и ключей" % n)
    osha = cp.get(KEY_EVAL, {}).get("outputs_sha256", {})
    bad += ["%s: sha ≠ ключу %s" % (n, KEY_EVAL) for n, s in osha.items() if (d / n).exists() and C.sha(d / n) != s]
    snap2 = {p.name: C.sha(p) for p in d.glob("*") if p.is_file()}
    return bad + ([] if _hashes(ps) == h0 and snap == snap2 else ["CHECKPOINT/ALL_TRIALS/выходы изменились — проверка не только читает"])


def main(a: list) -> int:
    if a == ["--write"]:
        write()
        return 0
    if a == ["--check"]:
        bad = check()
        print("\n".join(bad) or "OK: RG_*.csv и RG_REPORT.md = пересчёту; ключ S.RG.eval = рядам; CHECKPOINT/ALL_TRIALS не тронуты")
        return 1 if bad else 0
    print("использование: --write | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
