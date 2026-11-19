"""W15-HR, кадр и помесячный проход (карточка `docs/otchety/harj_struct/W15/HR/CARD.md`, разд. 2–7; отличие и доказательства — `W15/HR/DIFF.md`; Ж-300, вариант 05).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Опора F⁰ — выпущенный W9-U1n, не пересчитывается; цель — прежняя RV.
Кадр `load()`: `wk_walk.load` (rck: d, t⁺, rv) + F⁰ = W9-U1n + входы: Δ = ln F_копия(RV) − ln F_копия(K1) (`whr_graph.copy`; F_копия(K1) = W9 побитно — иначе отказ) и ln(K1/W9).
Копия от RV t⁺ не зависит (rv := 1 в данных C-K, NaN в ступени W9, π и β заморожены), поэтому Δ — вход и в синтетике тот же.
Месяц D (индекс a): пул P — пары t⁺ ≤ D (`r_loss.pool_of("CK")`), включение ≥ 630 (`r_walk.MIN_POOL`); T = P вне маски HR (= маска W9); R — строки месяца вне маски.
- ũ = `wk_model.std`(u_T; u_R) (по T, обрезка ±4); X = [1, ũ]; b̂ — гребень ln(RV/W9) по T, Λ = diag(0; λ_L), λ_L = 0,25 (`wq_model.fit_ln`).
- ln A = `_applied`(h_T, h_R) = `ws_model.final`: clip(h_R; min_T h, max_T h) − ln mean_T e^{h_T}; показатели уровня (dA_T, nclip_T, mlnA_T) — из того же `_applied`(h_T, h_T) (урок D1, № 205).
- До включения и в маске F = W9 копией (ветка). Колонки: p0, p1 — b̂; k — −m_T.
Ряды (`VARS`, регистрируются): hr1 — W15-HR1 (main, u = Δ), hrk — W15-HRk (abl, retrain, u = ln K1 − ln W9).
API: `VARS`, `OUT`, `LAM`; `spec(var)`; `load(check=True)`; `syn_frame()`; `walk(D, var, pool=None) -> list`; `assemble(D, var, parts) -> DataFrame`; `run(var)` — только после регистрации; `check()` — только чтение.
Запуск: python3 -W ignore -m models_v2.s18.whr_walk --run hr1|hrk | --check"""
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
from models_v2.s18 import whr_graph as GR  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wq_model as QM  # noqa: E402
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402

OUT = WKD.ROOT / "data/regen/harj_struct/W15/HR"
W9_SHA = "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313"
NP = 2
LAM = np.array([0.0, QM.LAM_L])
VARS = {"hr1": dict(id="W15-HR1", inp="delta"), "hrk": dict(id="W15-HRk", inp="k1")}
_C = {}


def spec(var: str) -> dict:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    return VARS[var]


def load_w9(D: dict, check: bool = True) -> np.ndarray:
    """F W9-U1n (колонки d, t_plus, F; rv не читается); отказ при чужом sha, датах ≠ rck, F ≤ 0 или не конечен."""
    if check and WFD.sha_file(GR.FILES["w9"]) != W9_SHA:
        raise SystemExit("W9-U1n: sha256 ≠ зафиксированному — отказ")
    w = pd.read_parquet(GR.FILES["w9"], columns=["d", "t_plus", "F"])
    if not (len(w) == len(D["d"]) and np.array_equal(w["d"].to_numpy("datetime64[ns]"), D["d"]) and np.array_equal(w["t_plus"].to_numpy("datetime64[ns]"), D["tp"])):
        raise SystemExit("W9-U1n: d, t_plus ≠ rck побитно — отказ")
    F = w["F"].to_numpy(float)
    if not (np.isfinite(F).all() and (F > 0).all()):
        raise SystemExit("W9-U1n: F не конечен или ≤ 0 — отказ (подстановок нет, Д4)")
    return F


def inputs(D: dict, A: dict | None = None, over: dict | None = None) -> dict:
    """Входы HR на датах кадра: delta = ln F_копия(RV) − ln F_копия(K1), k1 = ln(K1/W9). Отказ, если F_копия(K1) ≠ W9 побитно (без `over`) или даты копии ≠ кадру."""
    A = A or GR.arch()
    x = A["x"]
    if not (np.array_equal(x["d"].to_numpy("datetime64[ns]"), D["d"]) and np.array_equal(x["t_plus"].to_numpy("datetime64[ns]"), D["tp"])):
        raise SystemExit("окно M копии и кадр HR: d, t⁺ расходятся — отказ")
    c1, c0 = GR.copy(A, "RV", over), GR.copy(A, "K1", over)
    if over is None and c0["F"].tobytes() != D["F0"].tobytes():
        raise SystemExit("копия при опоре K1 ≠ W9-U1n побитно — вход Δ не определён, отказ")
    K1 = x["K1"].to_numpy(float)
    return dict(delta=np.log(c1["F"]) - np.log(c0["F"]), k1=np.log(K1) - np.log(D["F0"]), F_copy=c1["F"])


def load(check: bool = True) -> dict:
    """Кадр прохода над W9: F0 := W9-U1n, FR — S-RCK (справочно), входы delta, k1, маска HR = маска W9. Кэш процесса."""
    if "D" not in _C:
        if not WKD.OUT.exists():
            raise SystemExit("нет склада %s (W3-K) — отказ" % WKD.OUT)
        D = WK.load(check=check, st=WKD.load(WKD.OUT))
        D = dict(D, F0=load_w9(D, check), FR=D["F0"], mask_hr=D["masks"]["main"].copy())
        _C["D"] = dict(D, **inputs(D))
    return _C["D"]


def syn_frame() -> dict:
    """Кадр HR с полем rv = NaN и колонкой rv кадра x = NaN (реальная RV t⁺ не участвует и не попадает в сборку)."""
    D = load()
    nan = np.full(len(D["F0"]), np.nan)
    return KS.with_rv(dict(D, x=D["x"].assign(rv=nan)), nan)


def _applied(hT: np.ndarray, hR: np.ndarray, okR: np.ndarray) -> tuple:
    """Применённый множитель -> (ln A длины len(okR), m, обрезанных строк). Одна функция и для выпуска на R, и для свойства mean_T A = 1 на T (урок D1, № 205)."""
    lnA = np.zeros(len(okR))
    lnA[okR], m, nclip = SM.final(hT, hR)
    return lnA, m, nclip


def _month(D: dict, v: dict, a: int, b: int, P: np.ndarray, U: np.ndarray) -> dict:
    mask, u = D["mask_hr"], D[v["inp"]]
    R = np.arange(a, b)
    okR = ~mask[R]
    T = P[~mask[P]]
    XT, XR = M.std(u[T][:, None], u[R[okR]][:, None])
    th = QM.fit_ln(XT, np.log(U[T]), LAM)
    hT, hR = XT @ th, XR @ th
    lnA, m, nclip = _applied(hT, hR, okR)
    lnT, _, ncT = _applied(hT, hT, np.ones(len(T), bool))      # тот же применённый множитель на парах T — показатели уровня из него
    lev = dict(m=m, dA_T=float(np.mean(np.exp(lnT)) - 1.0), nclip_T=ncT, mlnA_T=float(np.mean(lnT)), mlnA_R=float(np.mean(lnA[okR])) if okR.any() else np.nan,
               mA_R=float(np.mean(np.exp(lnA[okR]))) if okR.any() else np.nan)
    return dict(nT=len(T), p=th.copy(), k=-m, nclip=nclip, nzclip=int(np.sum(np.abs(XR[:, 1]) >= M.ZCLIP)), lnA=lnA, sha=WK._sha(T, XT, XR), lev=lev)


def walk(D: dict, var: str, pool=None) -> list:
    """[(a, b, res)] по месяцам; pool(a) -> индексы пар пула (по умолчанию `r_loss.pool_of("CK")`); пара с t⁺ > D — отказ."""
    v = spec(var)
    x, U = D["x"], D["rv"] / D["F0"]
    pool = pool or (lambda a: RL.pool_of("CK", None, x, a))
    pos, out = YA.month_starts(x["d"]), []
    for a, b in zip(pos, pos[1:] + [len(x)]):
        P = np.asarray(pool(a), int)
        if len(P) and D["tp"][P].max() > D["d"][a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nT=0, k=np.nan, p=np.full(NP, np.nan), nclip=0, nzclip=0, lnA=None, sha="", lev=None)
        if res["active"]:
            res.update(_month(D, v, a, b, P, U))
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    """F = W9·exp(ln A) на обученных строках вне маски, иначе W9 копией (ветка); колонки как у `wbd_walk.assemble` + вход u и F_W9."""
    v = spec(var)
    x, n, mk = D["x"], parts[-1][1], D["mask_hr"]
    lnA, done = np.zeros(n), np.zeros(n, bool)
    cols = {k: np.full(n, np.nan) for k in ["n_pool", "n_train", "k", "nclip", "nzclip"] + ["p%d" % i for i in range(NP)]}
    act, ref = np.zeros(n, bool), np.empty(n, "datetime64[ns]")
    for a, b, r in parts:
        act[a:b], ref[a:b] = r["active"], D["d"][a]
        for k, key in (("n_pool", "n"), ("n_train", "nT"), ("k", "k"), ("nclip", "nclip"), ("nzclip", "nzclip")):
            cols[k][a:b] = r[key]
        for i in range(NP):
            cols["p%d" % i][a:b] = r["p"][i]
        if r["lnA"] is not None:
            lnA[a:b], done[a:b] = r["lnA"], ~mk[a:b]
    F0 = D["F0"][:n]
    F = np.where(done, F0 * np.exp(lnA), F0)
    df = pd.DataFrame({"d": x["d"].iloc[:n].to_numpy(), "t_plus": x["t_plus"].iloc[:n].to_numpy(), "rv": x["rv"].iloc[:n].to_numpy(), "F": F,
                       "lnA": np.where(done, lnA, 0.0), "active": act, "masked": mk[:n], "refit": ref})
    for k, c in cols.items():
        df[k] = c
    df["u"] = D[v["inp"]][:n]
    df["F_W9"] = F0
    return df


def run(var: str) -> pd.DataFrame:
    REG.require("HR", spec(var)["id"])       # реестр до прогона — до чтения данных
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    D = load()
    parts = walk(D, var)
    bad = SW._prop_bad(D, parts)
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


def _diag(parts: list) -> str:
    b1 = np.array([r["p"][1] for _, _, r in parts if r["active"]])
    return "b̂₁ ∈ [%.4f; %.4f]" % (b1.min(), b1.max()) if len(b1) else "нет активных месяцев"


def check() -> list:
    """Только чтение. Ряды записаны — свойство на реальном пути и сверка с повторным walk побитно; нет — свойство на синтетике над W9 (seeds разработки), реальная RV не используется."""
    from models_v2.s18 import whr_syn as SY
    bad = []
    saved = {v: OUT / (VARS[v]["id"] + ".parquet") for v in VARS}
    if not all(f.exists() for f in saved.values()):
        D = syn_frame()
        print("check: ряды W15-HR не записаны (до регистрации) — свойство уровня на синтетике над W9, seeds %d, %d; реальная RV не используется" % (SY.PRE_NULL, SY.PRE_EFF))
        for name, Ds in (("нуль %d" % SY.PRE_NULL, KS.with_rv(D, SY.null(D, SY.PRE_NULL))), ("эффект %d" % SY.PRE_EFF, KS.with_rv(D, SY.eff(D, SY.PRE_EFF)))):
            for v in VARS:
                parts = walk(Ds, v)
                bad += ["[%s] %s %s" % (name, v, b) for b in SW._prop_bad(Ds, parts)]
                print("check [%s] %s; %s" % (name, SW._summary(VARS[v]["id"], SW.levels(Ds, parts)), _diag(parts)))
        return bad
    D = load()
    for v, f in saved.items():
        parts = walk(D, v)
        bad += ["%s %s" % (v, b) for b in SW._prop_bad(D, parts)]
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
