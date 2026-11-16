"""W8-T, помесячный проход (карточка `docs/otchety/harj_struct/W8/T/CARD.md`, разд. 2–6): слой над S-RCK, ln F = ln F⁰ + ln A(x), форма ранга 1.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Те же даты, вход, пул (`r_loss.pool_of("CK")`, t⁺ ≤ D), T (пул без маски), включение 630 (`r_walk.MIN_POOL`), стандартизация z̃, калибровка k_T и обрезка h (`wk_model.std/calibrate`), что у W6-Q2;
масштаб квадратичной части s_j = sd_T(z̃_j²) — как столбцы z̃²/s W6-Q2 (`wt_model.wcoords`). Отличие от W6-Q2 — только форма квадратичной части (M̃ = c·vv' вместо диагональной) и её подгонка (профиль по v, 13 фиксированных стартов).
Отбора λ, блоков и правила «2 из 3» нет; λ_L = 0,25, λ_Q = 0,5 — `wq_model`. До включения и в строках маски F = F⁰ копией.
Ряды (`VARS`, регистрируются): wt1 — W8-T1 (форма ранга 1); wt1d — W8-T1d (те же подгонки, перекрёстные члены выключены при фиксированных параметрах: M̃ → diag(M̃), k_T и обрезка — общим правилом уровня);
wt1e — W8-T1e (как W8-T1, x — состояние сессии на 252 сессии склада раньше, маска K1e).
Варианты только для проверок (`CHK`, не записываются): t1big — λ_Q = 1e12 (вложение в путь без квадратов `wq_walk` q2l); t1ax0…t1ax2 и t1ax0d…t1ax2d — v зафиксирована на оси j (известный ответ: T1d ≡ T побитно).
Параметры месяца p0…p7 = (a, b₁, b₂, b₃, c, v₁, v₂, v₃); `start` — номер выбранного старта; `J` — цель обучения.
Публичное API: `VARS`, `CHK`, `OUT`; `spec(var)`; `walk(D, var, pool=None) -> list`; `assemble(D, var, parts) -> DataFrame`; `run(var)` — только после регистрации (`w1_reg.require`), отказ при существующем выходе.
Запуск: python3 -W ignore -m models_v2.s18.wt_walk --run wt1|wt1d|wt1e"""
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
from models_v2.s18 import wt_model as TM  # noqa: E402

OUT = WKD.ROOT / "data/regen/harj_struct/W8/T"
NP = WK.NP
_E = np.eye(3)
VARS = {
    "wt1": dict(id="W8-T1", z="main", form="r1", lam=(TM.LAM_L, TM.LAM_Q), fix=None),
    "wt1d": dict(id="W8-T1d", z="main", form="offdiag0", lam=(TM.LAM_L, TM.LAM_Q), fix=None),
    "wt1e": dict(id="W8-T1e", z="shift", form="r1", lam=(TM.LAM_L, TM.LAM_Q), fix=None),
}
CHK = {"t1big": dict(z="main", form="r1", lam=(TM.LAM_L, 1e12), fix=None)}
CHK.update({"t1ax%d" % j: dict(z="main", form="r1", lam=(TM.LAM_L, TM.LAM_Q), fix=j) for j in range(3)})
CHK.update({"t1ax%dd" % j: dict(z="main", form="offdiag0", lam=(TM.LAM_L, TM.LAM_Q), fix=j) for j in range(3)})
ZKEY = {"main": "wk1a", "shift": "wk1e"}       # ряд K с той же маской — для `wk_walk.assemble`
HF = {"r1": TM.h_r1, "offdiag0": TM.h_offdiag0}


def spec(var: str) -> dict:
    v = VARS.get(var) or CHK.get(var)
    if v is None:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS) + sorted(CHK)))
    return v


def fit_month(v: dict, XT: np.ndarray, XR: np.ndarray, e: np.ndarray, U: np.ndarray) -> tuple:
    """-> (ln A_R, k_T, nclip, p (8), start, J, g): подгонка формы ранга 1 по T, форма вида v["form"], уровень и обрезка — `wk_model.calibrate`; g — max |∇_v| по стартам."""
    WT, WR, _ = TM.wcoords(XT, XR)
    lam = TM.lam_vec(*v["lam"])
    if v["fix"] is None:
        f = TM.fit_r1(XT, WT, e, lam)
        th, vv, start, J, g = f["theta"], f["v"], f["start"], f["J"], f["g"]
    else:
        vv = _E[v["fix"]]
        th, J, _ = TM.inner(XT, (WT @ vv) ** 2, e, lam)
        start, g = -1, 0.0
    h = HF[v["form"]]
    lnA, k, nclip = M.calibrate(h(XT, WT, th, vv), U, h(XR, WR, th, vv))
    return lnA, k, nclip, np.r_[th, vv], start, J, g


def walk(D: dict, var: str, pool=None) -> list:
    """[(a, b, res)] по месяцам, как `wq_walk.walk`. pool(a) -> индексы пар пула (по умолчанию `r_loss.pool_of("CK")`); пара с t⁺ > D — отказ."""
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
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nT=0, k=np.nan, p=np.full(NP, np.nan), nclip=0, nzclip=0, lnA=None, sha="", start=-1, J=np.nan, g=np.nan)
        if res["active"]:
            T = P[~mask[P]]
            XT, XR = M.std(Z[T], Z[R[okR]])
            lnA = np.zeros(len(R))
            lnA[okR], k, nclip, p, start, J, g = fit_month(v, XT, XR, np.log(U[T]), U[T])
            res.update(nT=len(T), k=k, p=p, nclip=nclip, nzclip=int(np.sum(np.abs(XR[:, 1:]) >= M.ZCLIP)), lnA=lnA, sha=WK._sha(T, XT, XR), start=start, J=J, g=g)
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    df = WK.assemble(D, ZKEY[spec(var)["z"]], parts)
    st, J = np.full(len(df), -1), np.full(len(df), np.nan)
    for a, b, r in parts:
        st[a:b], J[a:b] = r["start"], r["J"]
    df["start"], df["J"] = st, J
    return df


def run(var: str) -> pd.DataFrame:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s (варианты проверок не записываются)" % (var, sorted(VARS)))
    REG.require("T", VARS[var]["id"])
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
