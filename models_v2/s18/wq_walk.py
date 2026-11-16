"""W6-Q, помесячный проход (карточка `docs/otchety/harj_struct/W6/Q/CARD.md`, разд. 3–6): слой над S-RCK, ln F = ln F⁰ + ln A(x).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Те же даты, вход, пул (`r_loss.pool_of("CK")`, t⁺ ≤ D), T (пул без маски), включение 630 (`r_walk.MIN_POOL`), стандартизация z̃, калибровка k_T и обрезка h (`wk_model.std/calibrate`), что у W3-K и W5-P; построитель матрицы — `wp_walk.design` (импорт без правки).
Отличие от W5-P — только подгонка: раздельные штрафы λ_L (3 наклона z̃) и λ_Q (3 столбца z̃²/sd_T), фиксированные (`wq_model.LAM_L`, `LAM_Q`), Ньютон (Q1) или замкнутая форма (Q2). Отбора λ, блоков и правила «2 из 3» нет. До включения и в строках маски F = F⁰ копией.
Ряды (`VARS`, регистрируются): wq1 — W6-Q1 (QLIKE уровня), wq2 — W6-Q2 (гребень МНК ln U), wq1l — W6-Q1L (Q1 без квадратов: λ_Q = ∞), wq1e — W6-Q1e (Q1, состояние на 252 сессии склада раньше, маска K1e).
Варианты только для проверок (`CHK`, не записываются): p1s, k1a — λ = 1e-3 (вложение в W5-P1s, W3-K1a); q1big, q2big — λ_Q = 1e12 (вложение в путь без квадратов); q2l — Q2 без квадратов; q2p2 — путь W5-P2 (столбцы z̃² без масштаба, штраф 1e-3·σ̂²).
Публичное API: `VARS`, `CHK`, `OUT`; `spec(var)`; `walk(D, var, pool=None) -> list`; `assemble(D, var, parts) -> DataFrame`; `run(var)` — только после регистрации (`w1_reg.require`), отказ при существующем выходе.
Запуск: python3 -W ignore -m models_v2.s18.wq_walk --run wq1|wq2|wq1l|wq1e"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wp_walk as W  # noqa: E402
from models_v2.s18 import wq_model as QM  # noqa: E402

OUT = WKD.ROOT / "data/regen/harj_struct/W6/Q"
NP = WK.NP
INF = np.inf
VARS = {
    "wq1": dict(id="W6-Q1", z="main", fit="point", quad="scale", lam=(QM.LAM_L, QM.LAM_Q)),
    "wq2": dict(id="W6-Q2", z="main", fit="ln", quad="scale", lam=(QM.LAM_L, QM.LAM_Q)),
    "wq1l": dict(id="W6-Q1L", z="main", fit="point", quad="off", lam=(QM.LAM_L, INF)),
    "wq1e": dict(id="W6-Q1e", z="shift", fit="point", quad="scale", lam=(QM.LAM_L, QM.LAM_Q)),
}
CHK = {
    "p1s": dict(z="main", fit="point", quad="scale", lam=(1e-3, 1e-3)),
    "k1a": dict(z="main", fit="point", quad="off", lam=(1e-3, INF)),
    "q1big": dict(z="main", fit="point", quad="scale", lam=(QM.LAM_L, 1e12)),
    "q2big": dict(z="main", fit="ln", quad="scale", lam=(QM.LAM_L, 1e12)),
    "q2l": dict(z="main", fit="ln", quad="off", lam=(QM.LAM_L, INF)),
    "q2p2": dict(z="main", fit="ln_sigma", quad="on", lam=(1e-3, 1e-3)),
}
ZKEY = {"main": "wk1a", "shift": "wk1e"}       # ряд K с той же маской — для `wk_walk.assemble`


def spec(var: str) -> dict:
    v = VARS.get(var) or CHK.get(var)
    if v is None:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS) + sorted(CHK)))
    return v


def _fit(v: dict, QT: np.ndarray, UT: np.ndarray) -> np.ndarray:
    if v["fit"] == "point":
        return QM.fit_point(QT, UT, QM.lam_vec(*v["lam"], QT.shape[1]))
    if v["fit"] == "ln":
        return QM.fit_ln(QT, np.log(UT), QM.lam_vec(*v["lam"], QT.shape[1]))
    if v["fit"] == "ln_sigma":
        return QM.fit_ln_sigma(QT, np.log(UT), v["lam"][0])
    raise SystemExit("вид подгонки %r ∉ point, ln, ln_sigma" % v["fit"])


def walk(D: dict, var: str, pool=None) -> list:
    """[(a, b, res)] по месяцам, как `wk_walk.walk`. pool(a) -> индексы пар пула (по умолчанию `r_loss.pool_of("CK")`); пара с t⁺ > D — отказ."""
    v = spec(var)
    x, U = D["x"], D["rv"] / D["F0"]
    Z, mask = D["Z"][v["z"]], D["masks"][v["z"]]
    pool = pool or (lambda a: RL.pool_of("CK", None, x, a))
    pos, out = YA.month_starts(x["d"]), []
    for a, b in zip(pos, pos[1:] + [len(x)]):
        P = np.asarray(pool(a), int)
        if len(P) and D["tp"][P].max() > D["d"][a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        R = np.arange(a, b)
        okR = ~mask[R]
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nT=0, k=np.nan, p=np.full(NP, np.nan), nclip=0, nzclip=0, lnA=None, sha="")
        if res["active"]:
            T = P[~mask[P]]
            XT, XR = M.std(Z[T], Z[R[okR]])
            QT, QR = W.design(XT, XR, v["quad"])
            th = _fit(v, QT, U[T])
            lnA = np.zeros(len(R))
            lnA[okR], k, nclip = M.calibrate(QT @ th, U[T], QR @ th)
            res.update(nT=len(T), k=k, p=np.pad(th, (0, NP - len(th)), constant_values=np.nan), nclip=nclip,
                       nzclip=int(np.sum(np.abs(XR[:, 1:]) >= M.ZCLIP)), lnA=lnA, sha=WK._sha(T, XT, XR))
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    return WK.assemble(D, ZKEY[spec(var)["z"]], parts)


def run(var: str) -> pd.DataFrame:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s (варианты проверок не записываются)" % (var, sorted(VARS)))
    REG.require("Q", VARS[var]["id"])
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    if not WKD.OUT.exists():
        raise SystemExit("нет склада %s (W3-K) — отказ" % WKD.OUT)
    D = WK.load(st=WKD.load(WKD.OUT))
    df = assemble(D, var, walk(D, var))
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv"])
    if len(df) != WFD.N_D or not all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")):
        raise SystemExit("d, t_plus, rv ≠ rck побитно или не 2198 дат — запись отказана")
    if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
        raise SystemExit("прогноз не конечен или ≤ 0 — запись отказана")
    (OUT / "_part").mkdir(parents=True, exist_ok=True)      # временный файл — в подкаталоге (оценщик читает только верхний уровень)
    tmp = OUT / "_part" / (VARS[var]["id"] + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)
    print("%s: записан %s; активных месяцев %d, строк маски %d, строк с обрезкой формы %d" % (VARS[var]["id"], f.name, int(df.groupby("refit")["active"].first().sum()),
                                                                                          int(df["masked"].sum()), int(df.groupby("refit")["nclip"].first().sum())))
    return df


def main(argv) -> int:
    if "--run" in argv:
        i = argv.index("--run") + 1
        run(argv[i] if i < len(argv) else "")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
