"""S-TA-SYN (Ж-269 п. 5; `docs/otchety/harj_struct/S_TA_SPEC.md`, разд. 5, 10): синтетический допуск. Пять рядов (S-TA1, S-TA, S-TAC, S-TAX, S-TAP) — вся процедура `ta_core.series` на реальных M, C, s, β, gap, активности
и синтетической Y = F*·Z. Реальная RV не читается (`ta_core.inputs()` без rv; TA-M8). Реестр и `TA/*.parquet` не пишутся.
Истина: рекурсия вида kind с фиксированным α* = 0,05 по парам, закрытым к дню; «скорость» — TA, «нулевой» — TA1, «средняя скорость» — TAC. Эксперты: M̃ = M, C̃ = M·(C/M)^k (k = 1 — C побитно).
Z = `iv_syn.noise(default_rng(SeedSequence([20261114, 269, r])), 2198, "cal")`, r = 0…R − 1, R = 200; k — по аналитическому разрыву g_C **до** прохода процедуры (`plan`).
Допуск: (а) «скорость»: share_1 ≥ 0,15 ∧ share_C ≥ 0,15 ∧ Δe(TA − TAP) < 0; (б) «средняя скорость»: Δe(TA − TAC), Δe(TAX − TA1) ≥ −0,15 %; (в) «нулевой»: Δe(X − TA1) ≥ −0,15 % для TA, TAC, TAX, TAP. Пороги не меняются.
Запуск: `python3 -W ignore -m models_v2.s18.ta_syn --plan | --write | --check | --check-rules | --check-iso | --check-truth` (проверки — `ta_syn_chk.py`); процессов 2."""
from __future__ import annotations

import torch  # noqa: F401  (iv_syn тянет torch; первым, класс № 152)
import bisect
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from models_v2.s18 import iv_syn as IS
from models_v2.s18 import ta_core as T

ROOT = T.ROOT
CSV, SPEC = ROOT / "docs/otchety/harj_struct/S_TA_SYN.csv", ROOT / "docs/otchety/harj_struct/S_TA_SPEC.md"
KEY, REPS, SEED, N = "S.TA.SYN", 200, (20261114, 269), 2198
SHARE_MIN, NULL_MIN, THR, ASTAR, KGRID = 0.15, -0.15, 0.005, 0.05, (1, 2, 3, 4)
SERIES, TRUTH = ("TA1", "TA", "TAC", "TAX", "TAP"), {"speed": "TA", "zero": "TA1", "mean": "TAC"}
PAIRS = (("TA", "TA1"), ("TA", "TAC"), ("TA", "TAP"), ("TAC", "TA1"), ("TAX", "TA1"), ("TAP", "TA1"))
PROCS = 2                      # лимит процессов; 1 — в процессе (проверки с подменами)
_w: dict = {}


def inp() -> dict:
    """Y-независимые замороженные входы (без RV)."""
    if not _w:
        _w["x"] = T.inputs()
    return _w["x"]


def noise_of(r: int) -> np.ndarray:
    return IS.noise(np.random.default_rng(np.random.SeedSequence([*SEED, r])), N, "cal")


def experts(X: dict, k: int) -> tuple:
    """M̃ = M; C̃ = M·(C/M)^k; k = 1 — C побитно."""
    return X["M"], (X["C"] if k == 1 else X["M"] * (X["C"] / X["M"]) ** k)


def mult_of(kind: str, X: dict):
    ab = T.abar_of(X) if kind == "TAC" else None
    return {"TA1": None, "TA": lambda i, j, k: X["a"][j], "TAC": lambda i, j, k: ab[i, k]}[kind]


def e_of(Fs, F) -> float:
    """e(F) = mean(r − ln r − 1), r = F*/F: ожидаемая избыточная QLIKE F над истиной (при E Z = 1); e(F*) = 0."""
    r = np.asarray(Fs, float) / np.asarray(F, float)
    return float(np.mean(r - np.log(r) - 1.0))


def truth(Z, M, C, X, kind: str, astar: float = ASTAR) -> tuple:
    """Последовательная истина: π*_i по парам, закрытым к d_i (пара j = i − 1 входит в день i), с фиксированным α*; F*_i = final; Y_i = F*_i·Z_i. -> (Y, F*)."""
    n, s, mult = len(Z), X["s"], mult_of(kind, X)
    if not np.array_equal(X["ncl"], np.arange(n)):
        raise SystemExit("ncl ≠ 0…n−1: пара не входит на следующий день D_M")
    lg, pool, eta = [0.0, 0.0], [], np.nan
    Y, Fs, qc, qm = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        if i >= 1:
            j, k = i - 1, int(s[i - 1])
            bisect.insort(pool, qc[j])
            bisect.insort(pool, qm[j])
            eta = 1.0 / max(0.5 * (pool[len(pool) // 2] + pool[(len(pool) - 1) // 2]), T.EPS)
            lg[k] -= eta * (qc[j] - qm[j])
            a = astar if mult is None else T.alpha_eff(astar, mult(i, j, k))
            lg[k] = float(logit((1.0 - a) * expit(lg[k]) + a / 2.0))
        sl = slice(i, i + 1)
        Fs[i] = T.final(M[sl], C[sl], expit(np.array([lg[int(s[i])]])), dict(on=X["on"][sl], beta=X["beta"][sl]))[0]
        Y[i] = Fs[i] * Z[i]
        qc[i], qm[i] = T.qlike(Y[sl], C[sl])[0], T.qlike(Y[sl], M[sl])[0]
    return Y, Fs


def fixed_F(Y, M, C, X, kind: str, astar: float = ASTAR) -> np.ndarray:
    """F^cal (TA1) / F^const (TAC) / F^speed (TA): рекурсия kind с фиксированным α* на тех же Y (аналитический разрыв; выбор α не участвует)."""
    pis, _ = T.recurse(T.qlike(Y, C), T.qlike(Y, M), X["s"], X["ncl"], lambda i: (astar, astar), mult_of(kind, X))
    return T.final(M, C, pis[np.arange(X["n"]), X["s"]], X)


def gaps(args) -> dict:
    """Задача плана (k, r): истина «скорость», g_1 = e(F^cal), g_C = e(F^const) — до прохода процедуры (вызова `series`/`run` нет)."""
    k, r = args
    X = inp()
    M, C = experts(X, k)
    Y, Fs = truth(noise_of(r), M, C, X, "TA")
    return dict(g1=e_of(Fs, fixed_F(Y, M, C, X, "TA1")), gC=e_of(Fs, fixed_F(Y, M, C, X, "TAC")))


def one(args) -> dict:
    """Один повтор (scen, k, r): истина, пять рядов процедуры, разрывы; e и Q по рядам, выбор α и b."""
    scen, k, r = args
    X, Z = inp(), noise_of(r)
    M, C = experts(X, k)
    Y, Fs = truth(Z, M, C, X, TRUTH[scen])
    out = dict(qor=float(np.mean(Z - np.log(Z) - 1.0)), e={}, Q={}, sel={}, aeff={}, bnz=0.0, e_star=e_of(Fs, Fs),
               g1=e_of(Fs, fixed_F(Y, M, C, X, "TA1")), gC=e_of(Fs, fixed_F(Y, M, C, X, "TAC")))
    for kind in SERIES:
        s = T.series(kind, Y, M, C, X)
        out["e"][kind], out["Q"][kind] = e_of(Fs, s["F"]), float(np.mean(T.qlike(Y, s["F"])))
        out["sel"][kind] = [[float(np.mean(s["alpha"][:, st] == g)) for g in T.GRID] for st in (0, 1)]
        out["aeff"][kind] = float(np.nanmean(s["alpha_eff"]))
        if kind == "TAX":
            out["bnz"] = float(np.mean(s["b"][X["mstart"]] != 0))
    return out


def _map(fn, tasks: list) -> list:
    if PROCS == 1 or len(tasks) <= 2:
        return [fn(t) for t in tasks]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(2) as pool:
        return list(pool.imap(fn, tasks, chunksize=4))      # imap — порядок задач сохранён


def choose(qor: float, gc: dict) -> tuple:
    """k — наименьшее из {1; 2; 3; 4} с g_C ≥ 0,5 % Q_or; нет — 4 и k_bound."""
    for k in KGRID:
        if gc[k] >= THR * qor:
            return k, False
    return KGRID[-1], True


def plan(reps: int = REPS) -> dict:
    """k и разрывы по сидам допуска до прохода процедуры."""
    res = _map(gaps, [(k, r) for k in KGRID for r in range(reps)])
    g1, gc = ({k: float(np.mean([x[nm] for x in res[i * reps:(i + 1) * reps]])) for i, k in enumerate(KGRID)} for nm in ("g1", "gC"))
    qor = float(np.mean([np.mean(z - np.log(z) - 1.0) for z in map(noise_of, range(reps))]))
    k, bound = choose(qor, gc)
    return dict(g_1=g1, g_C=gc, Q_or=qor, k=k, k_bound=bound)


def run(scen: str, k: int, reps: int = REPS) -> list:
    """Повторы r = 0…reps − 1 сценария scen ∈ {speed, zero, mean} при k; по порядку r."""
    return _map(one, [(scen, k, r) for r in range(reps)])


def admit(reps: int = REPS, pl: dict | None = None) -> dict:
    """Весь допуск: план (k), пять сценариев, строки, части (а)–(в), admitted. -> dict(plan, rows, adm, sec)."""
    from models_v2.s18 import ta_syn_rows as RW
    t0, pl = time.time(), pl or plan(reps)
    k = pl["k"]
    runs = {"speed": run("speed", k, reps), "zero": run("zero", k, reps), "mean": run("mean", k, reps)}
    runs["real_speed"], runs["real_zero"] = (runs["speed"], runs["zero"]) if k == 1 else (run("speed", 1, reps), run("zero", 1, reps))
    rows = RW.build(pl, runs)
    return dict(plan=pl, rows=rows, adm=RW.admission({a: b for a, b, _ in rows}), sec=time.time() - t0)


def _num(x) -> str:
    return repr(float(x))


def write(reps: int = REPS) -> dict:
    from models_v2.s18 import r_reg as RR
    a = admit(reps)
    pl, rows = a["plan"], a["rows"]
    print("k = %d%s; g_1 %s; g_C %s; Q_or %.6g" % (pl["k"], " (максимум в границах)" if pl["k_bound"] else "", pl["g_1"], pl["g_C"], pl["Q_or"]), flush=True)
    pd.DataFrame([(key, _num(v), st) for key, v, st in rows], columns=["key", "value", "status"]).to_csv(CSV, index=False, lineterminator="\n")
    raw = RR.CKPT.read_text(encoding="utf-8")
    if RR._dump(json.loads(raw)) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    cp = json.loads(raw)                      # слияние ключей: читается свежее содержимое, чужие ключи не меняются (№ 145)
    cp[KEY] = key_of(a, RR.now_text())
    tmp = RR.CKPT.with_suffix(".json.tmp")
    tmp.write_text(RR._dump(cp), encoding="utf-8")
    tmp.replace(RR.CKPT)
    return a["adm"]


def key_of(a: dict, when: str) -> dict:
    pl, adm = a["plan"], a["adm"]
    vals = {key: val for key, val, st in a["rows"] if st not in ("диагностика (д)", "диагностика (е)")}      # средние, с. о., 90 % интервалы долей и Δe, g
    return dict(adm, k=pl["k"], k_bound=bool(pl["k_bound"]), g_1={str(k): g for k, g in pl["g_1"].items()}, g_C={str(k): g for k, g in pl["g_C"].items()}, Q_or=pl["Q_or"], R=REPS,
                values=vals, csv_sha256=hashlib.sha256(CSV.read_bytes()).hexdigest(), spec_sha256=hashlib.sha256(SPEC.read_bytes()).hexdigest(), written_at=when, wall_sec=a["sec"])


def main(argv=None) -> int:
    from models_v2.s18 import ta_syn_chk as chk
    a = list(sys.argv[1:] if argv is None else argv)
    if a in (["--write"], ["--plan"]):
        print(write() if a == ["--write"] else plan())
        return 0
    cmds = {"--check": chk.check_syn, "--check-rules": chk.check_rules, "--check-iso": chk.check_iso, "--check-truth": chk.check_truth}
    if len(a) == 1 and a[0] in cmds:
        return chk.run(cmds[a[0]], a[0])
    print("usage: python3 -W ignore -m models_v2.s18.ta_syn --plan | --write | --check | --check-rules | --check-iso | --check-truth")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
