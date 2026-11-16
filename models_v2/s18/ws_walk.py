"""W8-S, помесячный проход (карточка `docs/otchety/harj_struct/W8/S/CARD.md`, разд. 2–6): слой над S-RCK, ln F = ln F⁰ + ln A(x), уровень поправки закреплён: mean_T A = 1.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Те же даты, вход, пул (`r_loss.pool_of("CK")`, t⁺ ≤ D), T (пул без маски), включение 630 (`r_walk.MIN_POOL`), стандартизация z̃ (`wk_model.std`), матрица X = [1, z̃, z̃²/sd_T]
(`wp_walk.design(·, "scale")`), штрафы λ_L = 0,25, λ_Q = 0,5 (`wq_model`), что у W6-Q. До включения и в строках маски F = F⁰ копией (`wk_walk.assemble`).
Отличие от W6-Q — только уровень: вместо k_T = ln mean_T(U·e^{−h}) (оценка по U) — m_T = ln mean_T e^{h_T} (только состояния x пула), `ws_model.final`.
Ряды (`VARS`, регистрируются):
- ws1n — W8-S1n: θ̂ ровно W6-Q1 (тот же вызов `wq_model.fit_point` на тех же T, X, λ — побитно), новая нормировка; контроль чистого уровня.
- ws1c — W8-S1c: форма Q1 переобучена под ограничением (`ws_model.fit_c`, старты: наклоны W6-Q1 месяца, затем 0); те же признаки, окна, штрафы.
- ws2n — W8-S2n: b̂ ровно W6-Q2 (гребень МНК ln U), новая нормировка; переобучение Q2 под ограничением тождественно нормировке (`DIFF.md` разд. 3) — один ряд.
- ws1ne — W8-S1ne: как W8-S1n, x — состояние сессии на 252 сессии склада раньше, без переноса (маска K1e, как W6-Q1e).
Поле `k` ряда — аддитивный уровень −m_T (ln A = k + clip(h)); `p0…p6` — θ (у S1c p0 = 0: свободный член при ограничении не определён).
Публичное API: `VARS`, `OUT`; `spec(var)`; `walk(D, var, pool=None) -> list`; `assemble(D, var, parts)`; `levels(D, parts)` — диагностика уровня по месяцам;
`run(var)` — только после регистрации (`w1_reg.require("S", id)`), отказ при существующем выходе; `check()` — только чтение (разд. 2 карточки: свойство на каждом активном месяце).
Запуск: python3 -W ignore -m models_v2.s18.ws_walk --run ws1n|ws1c|ws2n|ws1ne | --check"""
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
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wp_walk as W  # noqa: E402
from models_v2.s18 import wq_model as QM  # noqa: E402
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import ws_syn as SS  # noqa: E402

OUT = WKD.ROOT / "data/regen/harj_struct/W8/S"
NP = WK.NP
TOL_PROP = 1e-12
VARS = {
    "ws1n": dict(id="W8-S1n", z="main", fit="point", shape="keep"),
    "ws1c": dict(id="W8-S1c", z="main", fit="point", shape="refit"),
    "ws2n": dict(id="W8-S2n", z="main", fit="ln", shape="keep"),
    "ws1ne": dict(id="W8-S1ne", z="shift", fit="point", shape="keep"),
}
ZKEY = {"main": "wk1a", "shift": "wk1e"}       # ряд K с той же маской — для `wk_walk.assemble`


def spec(var: str) -> dict:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    return VARS[var]


def _theta(v: dict, QT: np.ndarray, UT: np.ndarray) -> tuple:
    lam = QM.lam_vec(QM.LAM_L, QM.LAM_Q, QT.shape[1])
    th = QM.fit_point(QT, UT, lam) if v["fit"] == "point" else QM.fit_ln(QT, np.log(UT), lam)
    if v["shape"] == "keep":
        return th, None
    b, info = SM.fit_c(QT[:, 1:], UT, lam[1:], starts=(th[1:], np.zeros(QT.shape[1] - 1)))
    return np.r_[0.0, b], info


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
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nT=0, k=np.nan, p=np.full(NP, np.nan), nclip=0, nzclip=0, lnA=None, sha="", lev=None, fit=None)
        if res["active"]:
            T = P[~mask[P]]
            XT, XR = M.std(Z[T], Z[R[okR]])
            QT, QR = W.design(XT, XR, "scale")
            th, info = _theta(v, QT, U[T])
            hT, hR = QT @ th, QR @ th
            lnA = np.zeros(len(R))
            lnA[okR], m, nclip = SM.final(hT, hR)
            dA, ncT = SM.prop(hT)
            res.update(nT=len(T), k=-m, p=np.pad(th, (0, NP - len(th)), constant_values=np.nan), nclip=nclip, nzclip=int(np.sum(np.abs(XR[:, 1:]) >= M.ZCLIP)), lnA=lnA,
                       sha=WK._sha(T, XT, XR), fit=info,
                       lev=dict(m=m, dA_T=dA, nclip_T=ncT, mlnA_T=float(np.mean(SM.final(hT, hT)[0])), mlnA_R=float(np.mean(lnA[okR])) if okR.any() else np.nan,
                                mA_R=float(np.mean(np.exp(lnA[okR]))) if okR.any() else np.nan))
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    return WK.assemble(D, ZKEY[spec(var)["z"]], parts)


def levels(D: dict, parts: list) -> pd.DataFrame:
    """Диагностика уровня по активным месяцам: m_T, mean_T A − 1 (свойство), обрезанных строк T, mean_T ln A (= −J_T), mean_R ln A, mean_R A (месяц прогноза — не обязан быть 0 / 1)."""
    rows = [dict(refit=pd.Timestamp(D["d"][a]).date(), n_train=r["nT"], **r["lev"]) for a, _, r in parts if r["active"]]
    return pd.DataFrame(rows)


def run(var: str) -> pd.DataFrame:
    REG.require("S", spec(var)["id"])
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    if not WKD.OUT.exists():
        raise SystemExit("нет склада %s (W3-K) — отказ" % WKD.OUT)
    D = WK.load(st=WKD.load(WKD.OUT))
    parts = walk(D, var)
    bad = _prop_bad(D, parts)
    if bad:
        raise SystemExit("свойство уровня нарушено: %s — запись отказана" % "; ".join(bad[:5]))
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
    print("%s: записан %s; активных месяцев %d, строк маски %d, строк с обрезкой формы %d" % (VARS[var]["id"], f.name, int(df.groupby("refit")["active"].first().sum()),
                                                                                          int(df["masked"].sum()), int(df.groupby("refit")["nclip"].first().sum())))
    return df


def _prop_bad(D: dict, parts: list) -> list:
    L = levels(D, parts)
    bad = ["%s: |mean_T A − 1| = %.1e > %.0e" % (r.refit, abs(r.dA_T), TOL_PROP) for r in L.itertuples() if not abs(r.dA_T) <= TOL_PROP]
    return bad + ["%s: обрезано строк T %d ≠ 0" % (r.refit, r.nclip_T) for r in L.itertuples() if r.nclip_T != 0]


def _summary(name: str, L: pd.DataFrame) -> str:
    return ("%s: активных месяцев %d; max |mean_T A − 1| = %.1e; обрезанных строк T %d; mean_T ln A ∈ [%.4f; %.4f]; mean_R ln A ∈ [%.4f; %.4f]; mean_R A ∈ [%.4f; %.4f]"
            % (name, len(L), float(L["dA_T"].abs().max()), int(L["nclip_T"].sum()), L["mlnA_T"].min(), L["mlnA_T"].max(), L["mlnA_R"].min(), L["mlnA_R"].max(),
               L["mA_R"].min(), L["mA_R"].max()))


def check() -> list:
    """Только чтение. Записанные ряды есть — свойство на реальном пути и сверка с повторным walk побитно; нет — свойство на синтетике (seeds разработки), реальная RV не используется."""
    D, bad = WK.load(st=WKD.load(WKD.OUT)), []
    saved = {v: OUT / (VARS[v]["id"] + ".parquet") for v in VARS}
    if not all(f.exists() for f in saved.values()):
        print("check: ряды W8-S не записаны (до регистрации) — свойство уровня проверяется на синтетике seeds %d, %d; реальная RV не используется" % (SS.PRE_NULL, SS.PRE_RED))
        for name, Ds in (("нуль %d" % SS.PRE_NULL, KS.with_rv(D, KS.null(D, SS.PRE_NULL))), ("перераспределение %d" % SS.PRE_RED, KS.with_rv(D, SS.redist(D, SS.PRE_RED)))):
            for v in VARS:
                parts = walk(Ds, v)
                bad += ["[%s] %s %s" % (name, v, b) for b in _prop_bad(Ds, parts)]
                print("check [%s] " % name + _summary(VARS[v]["id"], levels(Ds, parts)))
        return bad
    for v, f in saved.items():
        parts = walk(D, v)
        bad += ["%s %s" % (v, b) for b in _prop_bad(D, parts)]
        print("check " + _summary(VARS[v]["id"], levels(D, parts)))
        again, old = assemble(D, v, parts), pd.read_parquet(f)
        same = list(old.columns) == list(again.columns) and all(old[c].to_numpy().tobytes() == again[c].to_numpy().tobytes() for c in again.columns)
        bad += [] if same else ["%s: записанный ряд ≠ повторный walk побитно" % VARS[v]["id"]]
        print("check: %s записанный = повторный walk побитно: %s" % (VARS[v]["id"], same))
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
