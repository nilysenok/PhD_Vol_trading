"""W4-O (Ж-279 пп. 6–8; карточка `docs/otchety/harj_struct/W4/O/CARD.md`): помесячный проход веса α перехода от A (W1-A1) к K (W3-K1).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории; гипотеза предложена после просмотра W1–W3 — исследовательское продолжение, не независимое подтверждение.
F_d = F_A,d·exp(α_d·h_d), h = ln(F_K/F_A), α ∈ [0; 1] (`wo_model.forecast`). Ряды (`VARS`):
- wo1 (W4-O1, main) — α_d = expit(x̃_dᵀw), x = (h, y^A, ln σ̂_K) дня d (`wo_data`);
- wo1a (W4-O1a) — α ≡ ½ на всех датах (без обучения): F = √(F_A·F_K);
- wo1b (W4-O1b) — обучаемый постоянный вес α_D = expit(w₀) без состояния; та же потеря, штраф, λ, окна, пул, блоки, что wo1;
- wo1c (W4-O1c) — контроль: как wo1, но x := x строки i − 252 (D_M, без переноса) и для пар пула, и для дня прогноза.
Обучаемые (wo1, wo1b, wo1c): переоценка в первый торговый день D месяца (`x1_ya_walk.month_starts`); пул T_D = {j: t⁺_j ≤ D (`v6_1_wf.closed_rows`), h_j ≠ 0, x_j и x_{j−252} конечны} — общий для трёх;
|T_D| < MIN_T (630) ⇒ α = 0 (возврат к A, код `hist`); иначе λ* по прошлым блокам (`wo_model.choose_lam`), подгонка на T_D, α дня — по выпущенным входам дня; вход дня не конечен ⇒ α = 0 (код `inp`);
λ* = inf ⇒ α = 0 (код `lam`). Стандартизация z̃ — `wk_model.std` по своему обучению (ddof 1, обрезка ±4). Даты не удаляются.
API: `VARS`, `OUT`, `IDS`; `walk(inp, rv, var, closed=closed_rows, std=WKM.std) -> dict`; `series(inp, rv, var) -> DataFrame`; `load_rv() -> ndarray` (только после регистрации);
`guard(write=True)`; `run(var)` — после регистрации всех строк, без перезаписи. Запуск: python3 -W ignore -m models_v2.s18.wo_walk --run wo1|wo1a|wo1b|wo1c"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s13.v6_1_wf import closed_rows  # noqa: E402
from models_v2.s16.x1_ya_walk import month_starts  # noqa: E402
from models_v2.s18 import w1_reg as WR  # noqa: E402
from models_v2.s18 import wk_model as WKM  # noqa: E402
from models_v2.s18 import wo_data as OD  # noqa: E402
from models_v2.s18 import wo_model as OM  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/regen/harj_struct/W4/O"
VARS = {
    "wo1": dict(id="W4-O1", kind="state", x="X"),
    "wo1a": dict(id="W4-O1a", kind="half", x=None),
    "wo1b": dict(id="W4-O1b", kind="const", x=None),
    "wo1c": dict(id="W4-O1c", kind="state", x="Xc"),
}
IDS = tuple(v["id"] for v in VARS.values())
CODES = ("pre", "hist", "inp", "lam", "fit", "half")


def walk(inp: dict, rv, var: str, closed=closed_rows, std=WKM.std, blk=OM.blocks) -> dict:
    """-> dict(alpha, code, refit_D, n_pool, lam, w0…w3) по строкам; rv нужна только на парах пула."""
    v = VARS[var]
    n, d, tp, h = len(inp["h"]), inp["d"], inp["tp"], inp["h"]
    rv = np.asarray(rv, float)
    r = rv / inp["fa"]
    a, code = np.zeros(n), np.full(n, "pre", dtype=object)
    ref, npool, lamc, rhoc, W = np.empty(n, "datetime64[ns]"), np.zeros(n, int), np.full(n, np.nan), np.full(n, np.nan), np.full((n, 4), np.nan)
    if v["kind"] == "half":
        a[:], code[:] = 0.5, "half"
        return dict(alpha=a, code=code, refit_D=ref, n_pool=npool, lam=lamc, rho=rhoc, W=W)
    Z = None if v["x"] is None else inp[v["x"]]
    okd = np.ones(n, bool) if Z is None else np.isfinite(Z).all(1)
    okT = (h != 0) & inp["ok"] & inp["okc"]
    pos = month_starts(d)
    for s, e in zip(pos, pos[1:] + [n]):
        D = d[s]
        j = np.asarray(closed(tp, D), int)
        if len(j) and tp[j].max() > np.datetime64(D):
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        T = j[okT[j]]
        T = T[np.argsort(tp[T], kind="stable")]
        R = np.arange(s, e)
        ref[R], npool[R] = np.datetime64(D), len(T)
        if len(T) < OM.MIN_T:
            code[R] = "hist"
            continue
        ZT = None if Z is None else Z[T]
        lam, rho, _ = OM.choose(ZT, h[T], r[T], tp[T], d.to_numpy("datetime64[ns]")[T], std, blk)
        lamc[R], rhoc[R] = lam, rho
        if not np.isfinite(lam):
            code[R] = "lam"
            continue
        Rk = R[okd[R]]
        if Z is None:
            XT, XR = np.ones((len(T), 1)), np.ones((len(Rk), 1))
        else:
            XT, XR = std(ZT, Z[Rk])
        w = OM.fit(XT, h[T], r[T], lam, rho)
        W[R, :len(w)] = w
        a[Rk], code[Rk] = OM.alpha(w, XR), "fit"
        code[R[~okd[R]]] = "inp"
    return dict(alpha=a, code=code, refit_D=ref, n_pool=npool, lam=lamc, rho=rhoc, W=W)


def series(inp: dict, rv, var: str, **kw) -> pd.DataFrame:
    w = walk(inp, rv, var, **kw)
    F = OM.forecast(inp["fa"], inp["fk"], w["alpha"])
    df = pd.DataFrame(dict(d=inp["d"].to_numpy(), t_plus=inp["tp"], rv=np.asarray(rv, float), F=F, alpha=w["alpha"], h=inp["h"], code=w["code"].astype(str),
                           refit_D=w["refit_D"], n_pool=w["n_pool"], lam=w["lam"], rho=w["rho"], F_A=inp["fa"], F_K=inp["fk"]))
    for i in range(4):
        df["w%d" % i] = w["W"][:, i]
    return df


def load_rv() -> np.ndarray:
    """RV t⁺ D_M (`R/rck.parquet`, sha пакета) — только в `run` после регистрации."""
    guard(write=False)
    from models_v2.s18 import wf_data as WFD
    if WFD.sha_file(WFD.RCK) != WFD.RCK_SHA:
        raise SystemExit("sha256 rck.parquet ≠ пакету — отказ")
    x = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv"])
    a = pd.read_parquet(OD.PA, columns=["d", "t_plus"])
    if not (x["d"].equals(a["d"]) and x["t_plus"].equals(a["t_plus"])):
        raise SystemExit("даты rck ≠ датам A — отказ")
    rv = x["rv"].to_numpy(float)
    for p in (OD.PA, OD.PK):
        if not np.array_equal(rv, pd.read_parquet(p, columns=["rv"])["rv"].to_numpy(float)):
            raise SystemExit("rv %s ≠ rv S-RCK — отказ" % p.name)
    return rv


def guard(write: bool = True, var: str | None = None) -> None:
    """Отказ ДО чтения RV и записи: любая строка W4-O* не в реестре (реестр до прогона) или выход ряда уже есть."""
    for i in IDS:
        WR.require("O", i)
    if write and var is not None and (OUT / (VARS[var]["id"] + ".parquet")).exists():
        raise SystemExit("%s уже есть — перезапись отказана" % VARS[var]["id"])


def run(var: str) -> pd.DataFrame:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    guard(True, var)
    inp = OD.load()
    rv = load_rv()
    df = series(inp, rv, var)
    a = df["alpha"].to_numpy(float)
    if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all() and (a >= 0).all() and (a <= 1).all()):
        raise SystemExit("F не конечен / ≤ 0 или α ∉ [0; 1] — запись отказана")
    lnF = np.log(df["F"].to_numpy(float))
    geo = (1.0 - a) * np.log(inp["fa"]) + a * np.log(inp["fk"])
    if np.max(np.abs(lnF - geo) / np.maximum(1.0, np.abs(geo))) > 1e-12:
        raise SystemExit("тождество ln F = (1 − α) ln F_A + α ln F_K нарушено — запись отказана")
    (OUT / "_part").mkdir(parents=True, exist_ok=True)
    tmp = OUT / "_part" / (VARS[var]["id"] + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(OUT / (VARS[var]["id"] + ".parquet"))
    return df


def main(argv) -> int:
    if "--run" in argv:
        i = argv.index("--run") + 1
        t0 = time.time()
        df = run(argv[i] if i < len(argv) else "")
        print("%s: записан, %.1f с; строк по кодам %s" % (VARS[argv[i]]["id"], time.time() - t0, df["code"].value_counts().to_dict()))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
