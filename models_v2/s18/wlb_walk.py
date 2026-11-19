"""W15-LB, помесячный проход (карточка `docs/otchety/harj_struct/W15/LB/CARD.md`, разд. 2–7; отличие и тождества — `W15/LB/DIFF.md`; Ж-300, вариант 06).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Опора F⁰ — выпущенный W9-U1n (`wlb_data.load`), не пересчитывается; цель — прежняя RV; e = ln(RV/W9), U = RV/W9.
Месяц D (индекс a): пул P — пары t⁺ ≤ D по возрастанию t⁺ (`r_loss.pool_of("CK")`), включение |P| ≥ 630 (`r_walk.MIN_POOL`); T = P вне маски LB; R — строки месяца вне маски.
- Блоки (`blocks`): K = ⌊(|T| − 252)/126⌋, V_k — последние K отрезков T по 126, T_k — все пары T раньше V_k. Остатки центра вне обучения (`oos`): r_j = e_j − X_j b_k, j ∈ V_k, b_k — гребень по T_k.
- Центр a = X_R b̂, b̂ = `wq_model.fit_ln`(X_T, e_T, Λ), (X_T, X_R) = `wk_model.std`(z_T, z_R); Λ = diag(0; λ_L×3), λ_L = 0,25.
- Множитель по остаткам Ω = ∪V_k, (X_Ω, X_R^J) = `std`(z_Ω, z_R): LB1 — ln J = X_R^J γ̂, γ̂ = `fit_point`(X_Ω, e^{r}, Λ); LB0 — ln J₀ = ln mean_Ω e^{r}; LBc — 0;
  LBn — σ²/2, σ² = e^{X_R^J ŝ}, ŝ = `fit_point`(X_Ω, r², Λ); LBd — без центра и остатков: ln A = X_R θ̂, θ̂ = `fit_point`(X_T, U_T, Λ).
- ln A_R = a + слагаемое множителя (LBd — X_R θ̂). Нормировки и обрезки ln A нет (CARD разд. 7). F = W9·e^{ln A} на обученных строках вне маски, иначе W9 копией.
- Тождества месяца (`res["id"]`, из тех же массивов, что входят в F): mean_Ω e^{r − ln J(z_Ω)} − 1 (LB1), mean_T U·e^{−ln A_T} − 1 (LBd); LB0: ln J₀ = `lme`(r).
Ряды (`VARS`, регистрируются): lb1 — W15-LB1 (main), lb0 — W15-LB0 (abl), lbc — W15-LBc, lbn — W15-LBn, lbd — W15-LBd.
Колонки ряда: d, t_plus, rv, F, lnA, a, lnJ, lnJ0, active, masked, refit, n_pool, n_train, n_oos, n_blocks, p0…p3 (p0–p1 — b̂ или θ̂ у LBd; p2–p3 — γ̂ у LB1 / ŝ у LBn), F_W9.
API: `VARS`, `OUT`, `LAM`, `VAL`, `MIN_T`; `spec(var)`; `blocks(T)`; `oos(e, Z, T) -> (r, Ω, K)`; `walk(D, var, pool=None) -> list`; `assemble(D, var, parts)`; `run(var)` — только после регистрации; `check()` — только чтение.
Запуск: python3 -W ignore -m models_v2.s18.wlb_walk --run lb1|lb0|lbc|lbn|lbd | --check"""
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
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wlb_data as LD  # noqa: E402
from models_v2.s18 import wlb_syn as SY  # noqa: E402
from models_v2.s18 import wq_model as QM  # noqa: E402
from models_v2.s18 import ws_model as SM  # noqa: E402

OUT = LD.WKD.ROOT / "data/regen/harj_struct/W15/LB"
VAL, MIN_T = 126, 252
ZCOL = [1]                                           # состояние z = z2 склада K (CARD разд. 2)
LAM = np.r_[0.0, np.full(len(ZCOL), QM.LAM_L)]
JOFF = 1 + len(ZCOL)                                 # p0…p{JOFF−1} — центр (или θ̂ у LBd), дальше — γ̂ / ŝ
NP = 2 * JOFF
VARS = {
    "lb1": dict(id="W15-LB1", mult="cond"),
    "lb0": dict(id="W15-LB0", mult="common"),
    "lbc": dict(id="W15-LBc", mult="none"),
    "lbn": dict(id="W15-LBn", mult="lognorm"),
    "lbd": dict(id="W15-LBd", mult="direct"),
}
TOL_ID = 1e-10


def spec(var: str) -> dict:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    return VARS[var]


def blocks(T: np.ndarray) -> list:
    """[(T_k, V_k)] — последние K = ⌊(|T| − 252)/126⌋ отрезков T по 126; T_k — все пары T раньше V_k (по возрастанию t⁺)."""
    T = np.asarray(T)
    n = len(T)
    K = max((n - MIN_T) // VAL, 0)
    return [(T[: n - VAL * (K - k)], T[n - VAL * (K - k): n - VAL * (K - k - 1)]) for k in range(K)]


def oos(e: np.ndarray, Z: np.ndarray, T: np.ndarray) -> tuple:
    """Остатки центра вне его обучения: для каждого блока гребень e на [1, z̃] по T_k, остаток на V_k. -> (r по Ω, Ω, K)."""
    bl = blocks(T)
    if not bl:
        return np.zeros(0), np.zeros(0, int), 0
    r = []
    for Tk, Vk in bl:
        XT, XV = M.std(Z[Tk], Z[Vk])
        r.append(e[Vk] - XV @ QM.fit_ln(XT, e[Tk], LAM))
    return np.concatenate(r), np.concatenate([v for _, v in bl]), len(bl)


def _month(D: dict, v: dict, e: np.ndarray, U: np.ndarray, a: int, b: int, P: np.ndarray) -> dict:
    mask, Z = D["mask_lb"], D["Z"]["main"][:, ZCOL]
    R = np.arange(a, b)
    okR = ~mask[R]
    T = P[~mask[P]]
    Rr = R[okR]
    p = np.full(NP, np.nan)
    lnA, ca, cj = (np.zeros(len(R)) for _ in range(3))
    res = dict(nT=len(T), p=p, nO=0, K=0, lnJ0=np.nan, id=np.nan)
    XT, XR = M.std(Z[T], Z[Rr])
    if v["mult"] == "direct":
        th = QM.fit_point(XT, U[T], LAM)
        p[: len(th)] = th
        lnA[okR] = XR @ th
        res["id"] = float(np.mean(U[T] * np.exp(-(XT @ th)))) - 1.0
        return dict(res, lnA=lnA, a=ca, lnJ=lnA.copy())
    bh = QM.fit_ln(XT, e[T], LAM)
    p[: len(bh)] = bh
    ca[okR] = XR @ bh
    r, Om, K = oos(e, Z, T)
    res.update(nO=len(Om), K=K, lnJ0=SM.lme(r))
    XO, XRJ = M.std(Z[Om], Z[Rr])
    if v["mult"] == "cond":
        g = QM.fit_point(XO, np.exp(r), LAM)
        p[JOFF:] = g
        cj[okR] = XRJ @ g
        res["id"] = float(np.mean(np.exp(r - XO @ g))) - 1.0
    elif v["mult"] == "common":
        cj[okR] = res["lnJ0"]
    elif v["mult"] == "lognorm":
        s = QM.fit_point(XO, r * r, LAM)
        p[JOFF:] = s
        cj[okR] = 0.5 * np.exp(XRJ @ s)
    lnA[okR] = ca[okR] + cj[okR]
    return dict(res, lnA=lnA, a=ca, lnJ=cj)


def walk(D: dict, var: str, pool=None) -> list:
    """[(a, b, res)] по месяцам; pool(a) -> индексы пар пула по возрастанию t⁺ (по умолчанию `r_loss.pool_of("CK")`); пара с t⁺ > D — отказ."""
    v = spec(var)
    x, U = D["x"], D["rv"] / D["F0"]
    e = np.log(U)
    pool = pool or (lambda a: RL.pool_of("CK", None, x, a))
    pos, out = YA.month_starts(x["d"]), []
    for a, b in zip(pos, pos[1:] + [len(x)]):
        P = np.asarray(pool(a), int)
        if len(P) and D["tp"][P].max() > D["d"][a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nT=0, p=np.full(NP, np.nan), nO=0, K=0, lnJ0=np.nan, id=np.nan, lnA=None, a=None, lnJ=None)
        if res["active"]:
            res.update(_month(D, v, e, U, a, b, P))
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    """F = W9·exp(ln A) на обученных строках вне маски, иначе W9 копией (ветка)."""
    spec(var)
    x, n, mk = D["x"], parts[-1][1], D["mask_lb"]
    arr = {k: np.zeros(n) for k in ("lnA", "a", "lnJ")}
    done = np.zeros(n, bool)
    cols = {k: np.full(n, np.nan) for k in ["n_pool", "n_train", "n_oos", "n_blocks", "lnJ0"] + ["p%d" % i for i in range(NP)]}
    act, ref = np.zeros(n, bool), np.empty(n, "datetime64[ns]")
    for a, b, r in parts:
        act[a:b], ref[a:b] = r["active"], D["d"][a]
        for k, key in (("n_pool", "n"), ("n_train", "nT"), ("n_oos", "nO"), ("n_blocks", "K"), ("lnJ0", "lnJ0")):
            cols[k][a:b] = r[key]
        for i in range(NP):
            cols["p%d" % i][a:b] = r["p"][i]
        if r["lnA"] is not None:
            for k in arr:
                arr[k][a:b] = r[k]
            done[a:b] = ~mk[a:b]
    F0 = D["F0"][:n]
    F = np.where(done, F0 * np.exp(arr["lnA"]), F0)
    df = pd.DataFrame({"d": x["d"].iloc[:n].to_numpy(), "t_plus": x["t_plus"].iloc[:n].to_numpy(), "rv": x["rv"].iloc[:n].to_numpy(), "F": F,
                       **{k: np.where(done, v, 0.0) for k, v in arr.items()}, "active": act, "masked": mk[:n], "refit": ref})
    for k, v in cols.items():
        df[k] = v
    df["F_W9"] = F0
    return df


def run(var: str) -> pd.DataFrame:
    REG.require("LB", spec(var)["id"])       # реестр до прогона — до чтения данных
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    D = LD.load()
    parts = walk(D, var)
    bad = _id_bad(var, parts)
    if bad:
        raise SystemExit("тождество месяца нарушено: %s — запись отказана" % "; ".join(bad[:5]))
    df = assemble(D, var, parts)
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv"])
    if len(df) != WFD.N_D or not all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")):
        raise SystemExit("d, t_plus, rv ≠ rck побитно или не 2198 дат — запись отказана")
    if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
        raise SystemExit("прогноз не конечен или ≤ 0 — запись отказана")
    (OUT / "_part").mkdir(parents=True, exist_ok=True)      # временный файл — в подкаталоге (оценщик читает только верхний уровень)
    tmp = OUT / "_part" / (VARS[var]["id"] + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)
    print("%s: записан %s; активных месяцев %d, строк маски %d" % (VARS[var]["id"], f.name, int(df.groupby("refit")["active"].first().sum()), int(df["masked"].sum())))
    return df


def _id_bad(var: str, parts: list) -> list:
    """Тождество калибровки множителя на своих данных (LB1 — Ω, LBd — T): |mean e^{r − ln J} − 1| ≤ 1e-10 на каждом активном месяце."""
    if spec(var)["mult"] not in ("cond", "direct"):
        return []
    return ["месяц %d: |калибровка − 1| = %.1e > %.0e" % (i, abs(r["id"]), TOL_ID) for i, (_, _, r) in enumerate(parts) if r["active"] and not abs(r["id"]) <= TOL_ID]


def syn_frame() -> dict:
    """Кадр LB с полем rv = NaN и колонкой rv кадра x = NaN (реальная RV t⁺ не участвует и не попадает в сборку)."""
    D = LD.load()
    nan = np.full(len(D["F0"]), np.nan)
    return KS.with_rv(dict(D, x=D["x"].assign(rv=nan)), nan)


def idents(D: dict) -> dict:
    """Тождества `DIFF.md` разд. 6 п. 3–4 по месяцам на кадре D: калибровка LB1 и LBd; ln F_LB0 − ln F_LBc = ln J₀ (константа месяца); ln F_LB1 − ln F_LB0 = ln J − ln J₀."""
    P = {v: walk(D, v) for v in VARS}
    F = {v: assemble(D, v, P[v]) for v in VARS}
    act = (F["lb1"]["active"] & ~F["lb1"]["masked"]).to_numpy()
    lf = {v: np.log(F[v]["F"].to_numpy()) for v in VARS}
    j0 = F["lb0"]["lnJ0"].to_numpy()
    d0c = float(np.max(np.abs((lf["lb0"] - lf["lbc"] - j0)[act])))
    d10 = float(np.max(np.abs((lf["lb1"] - lf["lb0"] - (F["lb1"]["lnJ"].to_numpy() - j0))[act])))
    ca = float(np.max(np.abs((F["lb1"]["a"] - F["lbc"]["a"]).to_numpy())))
    cal = {v: max(abs(r["id"]) for _, _, r in P[v] if r["active"]) for v in ("lb1", "lbd")}
    rat = (F["lb1"]["lnJ"].to_numpy() - j0)[act]
    return dict(d0c=d0c, d10=d10, center_same=ca, cal=cal, sd_ratio=float(np.std(rat)), max_ratio=float(np.max(np.abs(rat))), bad=sum((_id_bad(v, P[v]) for v in VARS), []))


def check() -> list:
    """Только чтение. Ряды записаны — тождества на реальном пути и сверка с повторным walk побитно; нет — тождества на синтетике над W9 (seeds разработки), реальная RV не используется."""
    bad = []
    saved = {v: OUT / (VARS[v]["id"] + ".parquet") for v in VARS}
    if not all(f.exists() for f in saved.values()):
        D = syn_frame()
        print("check: ряды W15-LB не записаны (до регистрации) — тождества на синтетике над W9, seeds %d, %d, %d; реальная RV не используется" % (SY.PRE_NULL, SY.PRE_EFF, SY.PRE_LN))
        for name, Ds in (("нуль %d" % SY.PRE_NULL, KS.with_rv(D, SY.null(D, SY.PRE_NULL))), ("хвост %d" % SY.PRE_EFF, KS.with_rv(D, SY.eff(D, SY.PRE_EFF))),
                         ("логнорм. %d" % SY.PRE_LN, KS.with_rv(D, SY.lnorm(D, SY.PRE_LN)))):
            s = idents(Ds)
            ok = s["d0c"] <= 1e-12 and s["d10"] <= 1e-12 and s["center_same"] == 0.0 and not s["bad"]
            bad += [] if ok else ["[%s] тождества: %s" % (name, {k: s[k] for k in ("d0c", "d10", "center_same", "cal")})]
            print("check [%s]: ln F_LB0 − ln F_LBc − ln J₀ max %.1e; ln F_LB1 − ln F_LB0 − ln(J/J₀) max %.1e; центр LB1 = LBc побитно: %s; калибровка LB1 %.1e, LBd %.1e; sd ln(J/J₀) %.4f, max |·| %.4f"
                  % (name, s["d0c"], s["d10"], s["center_same"] == 0.0, s["cal"]["lb1"], s["cal"]["lbd"], s["sd_ratio"], s["max_ratio"]))
        return bad
    D = LD.load()
    for v, f in saved.items():
        parts = walk(D, v)
        bad += ["%s %s" % (v, b) for b in _id_bad(v, parts)]
        again, old = assemble(D, v, parts), pd.read_parquet(f)
        same = list(old.columns) == list(again.columns) and all(np.array_equal(old[c].to_numpy(), again[c].to_numpy(), equal_nan=old[c].dtype.kind == "f") for c in again.columns)
        bad += [] if same else ["%s: записанный ряд ≠ повторный walk" % VARS[v]["id"]]
        print("check: %s записанный = повторный walk: %s" % (VARS[v]["id"], same))
    return bad


def main(argv) -> int:
    if "--run" in argv:
        i = argv.index("--run") + 1
        run(argv[i] if i < len(argv) else "")
        return 0
    if "--check" in argv:
        bad = check()
        print("OK" if not bad else "ОТКАЗ: " + "; ".join(bad[:20]))
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
