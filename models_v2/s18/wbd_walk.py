"""W15-BD, помесячный проход (карточка `docs/otchety/harj_struct/W15/BD/CARD.md`, разд. 2–7; отличие и доказательства — `W15/BD/DIFF.md`; Ж-300, вариант 02).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Опора F⁰ — выпущенный W9-U1n (`wbd_data.load`), не пересчитывается; цель — прежняя RV.
Месяц D (индекс a): пул P — пары t⁺ ≤ D (`r_loss.pool_of("CK")`), включение ≥ 630 (`r_walk.MIN_POOL`); T = P вне маски BD; R — строки месяца вне маски; S_D — строки < a вне маски.
- Ê_D: МНК d на [1, s̃] по S_D (s — `wbd_data.states`, s̃ — `wk_model.std` по S_D); остаток r = d − Ê_D для T ∪ R одним Ê_D месяца (№ 146).
- Вход u: BD1, BDx — r; BDa — |d|; X = [1, ũ], ũ — `wk_model.std` по T; b̂ — гребень ln(RV/W9) по T, Λ = diag(0; λ_L), λ_L = 0,25 (`wq_model.fit_ln`).
- ln A = `ws_model.final`(h_T, h_R): clip(h_R; min_T h, max_T h) − ln mean_T e^{h_T}; mean_T A = 1 после обрезки — показатели уровня `lev` (dA_T, nclip_T, mlnA_T) из того же применённого
  множителя `_applied` на парах T (↺ D1). BDl — только уровень k_T = ln mean_T(RV/W9) (`wk_model.calibrate`, h ≡ 0).
- До включения и в маске F = W9 копией (ветка). Колонки: p0, p1 — b̂; p2…p7 — γ̂ Ê_D; k — −m_T (BD1, BDa, BDx) или k_T (BDl).
Ряды (`VARS`, регистрируются): bd1 — W15-BD1 (main), bdl — W15-BDl, bda — W15-BDa, bdx — W15-BDx (обмен K2 ↔ K3 в месяцах с нечётным 12·год + месяц).
Только для проверок (`CHK`, не записываются): bdg — глобальный обмен на всех датах (≡ BD1 по лемме `DIFF.md` разд. 6).
API: `VARS`, `CHK`, `OUT`, `NORM`; `spec(var)`; `chan(D, var)`; `walk(D, var, pool=None) -> list`; `assemble(D, var, parts) -> DataFrame`; `run(var)` — только после регистрации; `check()` — только чтение.
Запуск: python3 -W ignore -m models_v2.s18.wbd_walk --run bd1|bdl|bda|bdx | --check"""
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
from models_v2.s18 import wbd_data as BD  # noqa: E402
from models_v2.s18 import wbd_syn as SY  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wq_model as QM  # noqa: E402
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402

OUT = BD.WKD.ROOT / "data/regen/harj_struct/W15/BD"
NP = WK.NP
LAM = np.array([0.0, QM.LAM_L])
VARS = {
    "bd1": dict(id="W15-BD1", inp="res", flip="none"),
    "bdl": dict(id="W15-BDl", inp="level", flip="none"),
    "bda": dict(id="W15-BDa", inp="abs", flip="none"),
    "bdx": dict(id="W15-BDx", inp="res", flip="months"),
}
CHK = {"bdg": dict(id="BD-global-swap", inp="res", flip="all")}
NORM = ("bd1", "bda", "bdx")


def spec(var: str) -> dict:
    v = VARS.get(var) or CHK.get(var)
    if v is None:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS) + sorted(CHK)))
    return v


def chan(D: dict, var: str) -> np.ndarray:
    """Канал d ряда: исходный; σ_m·d (обмен имён в месяцах с нечётным 12·год + месяц); −d (глобальный обмен, только проверка). Отрицание точное: B и |d| сохраняются побитно."""
    f = spec(var)["flip"]
    if f == "none":
        return D["c"]
    return -D["c"] if f == "all" else BD.flip_months(D) * D["c"]


def ehat(D: dict, c: np.ndarray, a: int, Q: np.ndarray) -> tuple:
    """Ê_D по строкам S_D = {i < a вне маски} -> (остаток c − Ê на строках Q, γ̂, n_S, R²). Строки ≥ a не читаются."""
    S = BD.states(D, c)
    rows = np.flatnonzero(~D["mask_bd"][:a])
    XS, XQ = M.std(S[rows], S[Q])
    gam = QM.fit_ln(XS, c[rows], np.zeros(XS.shape[1]))
    e = c[rows] - XS @ gam
    r2 = 1.0 - float(np.var(e)) / float(np.var(c[rows]))
    return c[Q] - XQ @ gam, gam, len(rows), r2


def _applied(hT: np.ndarray, hR: np.ndarray, U: np.ndarray, T: np.ndarray, okR: np.ndarray) -> tuple:
    """Применённый множитель -> (ln A длины len(okR), m, обрезанных строк). Одна строка кода и для выпуска на R, и для свойства mean_T A = 1 на парах T (↺ D1, CARD разд. 7)."""
    lnA = np.zeros(len(okR))
    lnA[okR], m, nclip = SM.final(hT, hR)
    return lnA, m, nclip


def _month(D: dict, v: dict, c: np.ndarray, a: int, b: int, P: np.ndarray, U: np.ndarray) -> dict:
    mask = D["mask_bd"]
    R = np.arange(a, b)
    okR = ~mask[R]
    T = P[~mask[P]]
    lnA = np.zeros(len(R))
    res = dict(nT=len(T), p=np.full(NP, np.nan), nzclip=0, lev=None, nS=0, r2e=np.nan)
    if v["inp"] == "level":
        lnA[okR], k, nclip = M.calibrate(np.zeros(len(T)), U[T], np.zeros(int(okR.sum())))
        return dict(res, k=k, nclip=nclip, lnA=lnA, sha=WK._sha(T, U[T]))
    Q = np.r_[T, R[okR]]
    if v["inp"] == "res":
        u, gam, res["nS"], res["r2e"] = ehat(D, c, a, Q)
        res["p"][2:2 + len(gam)] = gam
    else:
        u = np.abs(c[Q])
    XT, XR = M.std(u[: len(T), None], u[len(T):, None])
    th = QM.fit_ln(XT, np.log(U[T]), LAM)
    hT, hR = XT @ th, XR @ th
    lnA, m, nclip = _applied(hT, hR, U, T, okR)
    lnT, _, ncT = _applied(hT, hT, U, T, np.ones(len(T), bool))      # тот же применённый множитель на обучающих парах T — показатели уровня из него (↺ D1)
    res["p"][:2] = th
    lev = dict(m=m, dA_T=float(np.mean(np.exp(lnT)) - 1.0), nclip_T=ncT, mlnA_T=float(np.mean(lnT)), mlnA_R=float(np.mean(lnA[okR])) if okR.any() else np.nan,
               mA_R=float(np.mean(np.exp(lnA[okR]))) if okR.any() else np.nan)
    return dict(res, k=-m, nclip=nclip, nzclip=int(np.sum(np.abs(XR[:, 1]) >= M.ZCLIP)), lnA=lnA, sha=WK._sha(T, XT, XR), lev=lev)


def walk(D: dict, var: str, pool=None) -> list:
    """[(a, b, res)] по месяцам; pool(a) -> индексы пар пула (по умолчанию `r_loss.pool_of("CK")`); пара с t⁺ > D — отказ."""
    v = spec(var)
    x, U, c = D["x"], D["rv"] / D["F0"], chan(D, var)
    pool = pool or (lambda a: RL.pool_of("CK", None, x, a))
    pos, out = YA.month_starts(x["d"]), []
    for a, b in zip(pos, pos[1:] + [len(x)]):
        P = np.asarray(pool(a), int)
        if len(P) and D["tp"][P].max() > D["d"][a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nT=0, k=np.nan, p=np.full(NP, np.nan), nclip=0, nzclip=0, lnA=None, sha="", lev=None, nS=0, r2e=np.nan)
        if res["active"]:
            res.update(_month(D, v, c, a, b, P, U))
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    """F = W9·exp(ln A) на обученных строках вне маски, иначе W9 копией (ветка); колонки как у `wk_walk.assemble` + F_W9."""
    spec(var)
    x, n, mk = D["x"], parts[-1][1], D["mask_bd"]
    lnA, done = np.zeros(n), np.zeros(n, bool)
    cols = {k: np.full(n, np.nan) for k in ["n_pool", "n_train", "n_ehat", "k", "nclip", "nzclip"] + ["p%d" % i for i in range(NP)]}
    act, ref = np.zeros(n, bool), np.empty(n, "datetime64[ns]")
    for a, b, r in parts:
        act[a:b], ref[a:b] = r["active"], D["d"][a]
        for k, key in (("n_pool", "n"), ("n_train", "nT"), ("n_ehat", "nS"), ("k", "k"), ("nclip", "nclip"), ("nzclip", "nzclip")):
            cols[k][a:b] = r[key]
        for i in range(NP):
            cols["p%d" % i][a:b] = r["p"][i]
        if r["lnA"] is not None:
            lnA[a:b], done[a:b] = r["lnA"], ~mk[a:b]
    F0 = D["F0"][:n]
    F = np.where(done, F0 * np.exp(lnA), F0)
    df = pd.DataFrame({"d": x["d"].iloc[:n].to_numpy(), "t_plus": x["t_plus"].iloc[:n].to_numpy(), "rv": x["rv"].iloc[:n].to_numpy(), "F": F,
                       "lnA": np.where(done, lnA, 0.0), "active": act, "masked": mk[:n], "refit": ref})
    for k, v in cols.items():
        df[k] = v
    df["F_W9"] = F0
    return df


def run(var: str) -> pd.DataFrame:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s (варианты проверок не записываются)" % (var, sorted(VARS)))
    REG.require("BD", VARS[var]["id"])       # реестр до прогона — до чтения данных
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    D = BD.load()
    parts = walk(D, var)
    bad = SW._prop_bad(D, parts) if var in NORM else []
    if bad:
        raise SystemExit("свойство mean_T A = 1 нарушено: %s — запись отказана" % "; ".join(bad[:5]))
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


def syn_frame() -> dict:
    """Кадр BD с полем rv = NaN и колонкой rv кадра x = NaN (реальная RV t⁺ не участвует и не попадает в сборку)."""
    D = BD.load()
    nan = np.full(len(D["F0"]), np.nan)
    return KS.with_rv(dict(D, x=D["x"].assign(rv=nan)), nan)


def _diag(parts: list) -> str:
    act = [r for _, _, r in parts if r["active"]]
    b1 = np.array([r["p"][1] for r in act])
    r2 = np.array([r["r2e"] for r in act])
    return "b̂₁ ∈ [%.4f; %.4f], R² Ê ∈ [%.3f; %.3f]" % (np.nanmin(b1), np.nanmax(b1), np.nanmin(r2), np.nanmax(r2)) if act else "нет активных месяцев"


def check() -> list:
    """Только чтение. Ряды записаны — свойство на реальном пути и сверка с повторным walk побитно; нет — свойство на синтетике над W9 (seeds разработки), реальная RV не используется."""
    bad = []
    saved = {v: OUT / (VARS[v]["id"] + ".parquet") for v in VARS}
    if not all(f.exists() for f in saved.values()):
        D = syn_frame()
        print("check: ряды W15-BD не записаны (до регистрации) — свойство уровня на синтетике над W9, seeds %d, %d; реальная RV не используется" % (SY.PRE_NULL, SY.PRE_EFF))
        for name, Ds in (("нуль %d" % SY.PRE_NULL, KS.with_rv(D, SY.null(D, SY.PRE_NULL))), ("эффект %d" % SY.PRE_EFF, KS.with_rv(D, SY.eff(D, SY.PRE_EFF)))):
            for v in NORM:
                parts = walk(Ds, v)
                bad += ["[%s] %s %s" % (name, v, b) for b in SW._prop_bad(Ds, parts)]
                print("check [%s] %s; %s" % (name, SW._summary(VARS[v]["id"], SW.levels(Ds, parts)), _diag(parts)))
        return bad
    D = BD.load()
    for v, f in saved.items():
        parts = walk(D, v)
        bad += ["%s %s" % (v, b) for b in (SW._prop_bad(D, parts) if v in NORM else [])]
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
