"""W10-Y, помесячный проход (карточка `docs/otchety/harj_struct/W10/Y/CARD.md`, разд. 2–6; отличие и доказательства — `W10/Y/DIFF.md`; Ж-289 п. 4): натуральный кубический сплайн вместо квадратов в поправке U1n.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Опора F_A — сохранённый W1-A1, кадр — `wu_walk.load` (F0 := F_A, FR — S-RCK справочно). То же, что у W9-U1n (`wx_walk`): склад K `wk-1`, z̃ (`wk_model.std`), пул T (`r_loss.pool_of("CK")`, t⁺ ≤ D, без маски),
маска, включение 630 (`r_walk.MIN_POOL`), гребень МНК ln U (`wq_model.fit_ln`), конечная функция `ws_model.final` (ln A = clip(h; min_T h, max_T h) − m_T, m_T = ln mean_T e^{h}; k_T не применяется).
Отличие — только матрица формы (`wy_model.design`): ncs — [1, z̃, N⊥] (натуральный сплайн, узлы — квантили 10/50/90 % z̃ по T, ортогонализация к [1, z̃_j] и единичная sd по T),
и штраф нелинейной части: λ_N месяца — равные edf с U1 на том же T (`wy_model.lam_n`, только X_T). До включения и в строках маски F = F_A копией (`wk_walk.assemble`).
Ряды (`VARS`, регистрируются): wy1 — W10-Y1 (main); wy1l — W10-Y1l (abl/retrain: [1, z̃], тот же оператор); wy1e — W10-Y1e (ctrl: x — состояние сессии на 252 сессии склада раньше, без переноса, маска K1e).
Варианты только для проверок (`CHK`, не записываются): y1q — квадратичная форма U1 с λ_Q = 0,5 (= W9-U1n, `wx_walk.walk(wx1n)` побитно); y1f — сплайн с λ_N = 0,5; y1big — сплайн с λ_N = 1e12 (→ Y1l).
Публичное API: `VARS`, `CHK`, `OUT`, `PRE_NULL`, `PRE_P1`; `spec(var)`; `reg_spec(var)`; `month(D, var, a, b, P, ksrc=None) -> dict` (матрицы и штраф месяца без цели);
`walk(D, var, pool=None, ksrc=None, fit=None) -> list`; `assemble(D, var, parts) -> DataFrame`; `edf_bad(parts) -> list`; `syn_frame() -> dict`;
`run(var)` — только после регистрации (`w1_reg.require("Y", id)` первой строкой), отказ при существующем выходе; `check()` — только чтение.
Хуки проверок (только `wy_chk`): ksrc(a, T, Rok) -> строки, по z̃ которых считаются узлы (по умолчанию T); fit(QT, e, lam) -> θ (по умолчанию `wq_model.fit_ln`).
Запуск: python3 -W ignore -m models_v2.s18.wy_walk --run wy1|wy1l|wy1e | --check"""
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
from models_v2.s18 import wq_model as QM  # noqa: E402
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import ws_syn as SS  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402
from models_v2.s18 import wu_walk as UW  # noqa: E402
from models_v2.s18 import wy_model as YM  # noqa: E402

OUT = WKD.ROOT / "data/regen/harj_struct/W10/Y"
NP = WK.NP
PRE_NULL, PRE_P1 = 71010, 71011          # seeds разработки (`W10/Y/SEEDS.md`) — `--check` до записи рядов
VARS = {
    "wy1": dict(id="W10-Y1", z="main", form="ncs", lam_n="edf"),
    "wy1l": dict(id="W10-Y1l", z="main", form="lin", lam_n=None),
    "wy1e": dict(id="W10-Y1e", z="shift", form="ncs", lam_n="edf"),
}
CHK = {
    "y1q": dict(z="main", form="quad", lam_n=None),
    "y1f": dict(z="main", form="ncs", lam_n=0.5),
    "y1big": dict(z="main", form="ncs", lam_n=1e12),
}
ZKEY = {"main": "wk1a", "shift": "wk1e"}       # ряд K с той же маской — для `wk_walk.assemble`
EXTRA = ["lam_N", "edf", "edf_U", "edf_flag", "ndeg"] + ["xi_%d_%d" % (j, k) for j in (1, 2, 3) for k in (1, 2, 3)] + ["sN_%d" % j for j in (1, 2, 3)]


def spec(var: str) -> dict:
    v = VARS.get(var) or CHK.get(var)
    if v is None:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS) + sorted(CHK)))
    return v


def reg_spec(var: str) -> dict:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s (варианты проверок не записываются)" % (var, sorted(VARS)))
    return VARS[var]


def month(D: dict, var: str, a: int, b: int, P: np.ndarray, ksrc=None) -> dict:
    """Матрицы и штраф месяца — только по состоянию z и датам (цель не читается): T, okR, XT, XR, QT, QR, lam, сведения базиса и edf."""
    v = spec(var)
    Z, mask = D["Z"][v["z"]], D["masks"][v["z"]]
    R = np.arange(a, b)
    okR = ~mask[R]
    T = P[~mask[P]]
    XT, XR = M.std(Z[T], Z[R[okR]])
    KZ = None
    if ksrc is not None and v["form"] == "ncs":
        KZ = M.std(Z[T], Z[np.asarray(ksrc(a, T, R[okR]), int)])[1][:, 1:]
    QT, QR, info = YM.design(XT, XR, v["form"], KZ)
    out = dict(T=T, okR=okR, XT=XT, XR=XR, QT=QT, QR=QR, info=info, lam_n=np.nan, edf=np.nan, edf_U=np.nan, flag=0)
    if v["form"] != "ncs":
        out["lam"] = YM.lam(v["form"])
        return out
    if v["lam_n"] == "edf":
        ln, ey, eu, fl = YM.lam_n(QT, YM.design(XT, XR, "quad")[0])
        out.update(lam_n=ln, edf=ey, edf_U=eu, flag=fl)
    else:
        out["lam_n"] = float(v["lam_n"])
    out["lam"] = YM.lam("ncs", out["lam_n"])
    return out


def walk(D: dict, var: str, pool=None, ksrc=None, fit=None) -> list:
    """[(a, b, res)] по месяцам, как `wx_walk.walk`. pool(a) -> индексы пар пула (по умолчанию `r_loss.pool_of("CK")`); пара с t⁺ > D — отказ."""
    v = spec(var)
    x, U = D["x"], D["rv"] / D["F0"]
    pool = pool or (lambda a: RL.pool_of("CK", None, x, a))
    fit = fit or QM.fit_ln
    pos, out = YA.month_starts(x["d"]), []
    for a, b in zip(pos, pos[1:] + [len(x)]):
        P = np.asarray(pool(a), int)
        if len(P) and D["tp"][P].max() > D["d"][a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nT=0, k=np.nan, p=np.full(NP, np.nan), nclip=0, nzclip=0, lnA=None, sha="", lev=None,
                   lam_n=np.nan, edf=np.nan, edf_U=np.nan, flag=0, xi=np.full((3, 3), np.nan), sN=np.full(3, np.nan), ndeg=0, sd_h=np.nan, sd_hN=np.nan)
        if res["active"]:
            m_ = month(D, var, a, b, P, ksrc)
            T, okR, XT, XR, QT, QR = (m_[k] for k in ("T", "okR", "XT", "XR", "QT", "QR"))
            th = np.asarray(fit(QT, np.log(U[T]), m_["lam"]), float)
            hT, hR = QT @ th, QR @ th
            lnA = np.zeros(b - a)
            lnA[okR], m, nclip = SM.final(hT, hR)
            dA, ncT = SM.prop(hT)
            hN = QT[:, 4:] @ th[4:] if QT.shape[1] > 4 else np.zeros(len(T))
            inf = m_["info"]
            res.update(nT=len(T), k=-m, p=np.pad(th, (0, NP - len(th)), constant_values=np.nan), nclip=nclip, nzclip=int(np.sum(np.abs(XR[:, 1:]) >= M.ZCLIP)), lnA=lnA,
                       sha=WK._sha(T, XT, XR), lam_n=m_["lam_n"], edf=m_["edf"], edf_U=m_["edf_U"], flag=m_["flag"],
                       xi=inf["xi"] if inf else res["xi"], sN=inf["s"] if inf else res["sN"], ndeg=int(inf["deg"].sum()) if inf else 0,
                       sd_h=float(np.std(hT)), sd_hN=float(np.std(hN)),
                       lev=dict(m=m, dA_T=dA, nclip_T=ncT, mlnA_T=float(np.mean(SM.final(hT, hT)[0])),
                                mlnA_R=float(np.mean(lnA[okR])) if okR.any() else np.nan, mA_R=float(np.mean(np.exp(lnA[okR]))) if okR.any() else np.nan))
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    """Сборка `wk_walk.assemble`: F = F_A·exp(ln A) на обученных строках, иначе F_A копией (ветка); колонки F_A — опора, EXTRA — λ_N, edf, узлы, масштабы месяца."""
    df = WK.assemble(D, ZKEY[spec(var)["z"]], parts)
    n = len(df)
    df["F_A"] = D["F0"][:n]
    cols = {c: np.full(n, np.nan) for c in EXTRA}
    for a, b, r in parts:
        if not r["active"]:
            continue
        cols["lam_N"][a:b], cols["edf"][a:b], cols["edf_U"][a:b], cols["edf_flag"][a:b], cols["ndeg"][a:b] = r["lam_n"], r["edf"], r["edf_U"], r["flag"], r["ndeg"]
        for j in range(3):
            cols["sN_%d" % (j + 1)][a:b] = r["sN"][j]
            for k in range(3):
                cols["xi_%d_%d" % (j + 1, k + 1)][a:b] = r["xi"][j, k]
    for c in EXTRA:
        df[c] = cols[c]
    return df


def edf_bad(parts: list, var: str) -> list:
    """Сплайн с правилом edf: на каждом активном месяце флаг 0 и |edf_Y − edf_U| ≤ TOL_EDF."""
    if spec(var).get("lam_n") != "edf":
        return []
    return ["%d: edf_flag %d или |edf_Y − edf_U| = %.1e" % (a, r["flag"], abs(r["edf"] - r["edf_U"])) for a, _, r in parts
            if r["active"] and not (r["flag"] == 0 and abs(r["edf"] - r["edf_U"]) <= YM.TOL_EDF)]


def _lnA(parts: list, n: int) -> np.ndarray:
    out = np.zeros(n)
    for a, b, r in parts:
        if r["lnA"] is not None:
            out[a:b] = r["lnA"]
    return out


def run(var: str) -> pd.DataFrame:
    REG.require("Y", reg_spec(var)["id"])       # сторож «реестр до прогона» — до любого чтения данных; варианты проверок — отказ в reg_spec
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    D = UW.load()
    parts = walk(D, var)
    bad = SW._prop_bad(D, parts) + edf_bad(parts, var)
    if bad:
        raise SystemExit("свойство уровня или равенство edf нарушены: %s — запись отказана" % "; ".join(bad[:5]))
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


def syn_frame() -> dict:
    """Реальные календарь, F_A, S-RCK и состояние; поле rv — NaN (реальная RV t⁺ не участвует)."""
    D = UW.load()
    return KS.with_rv(D, np.full(len(D["F0"]), np.nan))


def _summ(name: str, parts: list) -> str:
    act = [r for _, _, r in parts if r["active"]]
    ln = np.array([r["lam_n"] for r in act], float)
    tail = "" if not np.isfinite(ln).any() else "; λ_N [%.4g; %.4g; %.4g]; edf флагов %d" % (np.nanmin(ln), np.nanmedian(ln), np.nanmax(ln), sum(r["flag"] for r in act))
    return name + tail


def check() -> list:
    """Только чтение. Ряды записаны — свойство и равные edf на реальном пути и сверка с повторным walk побитно; не записаны — свойство и равные edf на синтетике над F_A
    (seeds разработки PRE_NULL, PRE_P1), реальная RV не используется."""
    bad = []
    saved = {v: OUT / (VARS[v]["id"] + ".parquet") for v in VARS}
    if not all(f.exists() for f in saved.values()):
        D = syn_frame()
        print("check: ряды W10-Y не записаны (до регистрации) — свойство уровня и равные edf проверяются на синтетике над F_A, seeds %d, %d; реальная RV не используется" % (PRE_NULL, PRE_P1))
        for name, Ds in (("нуль %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("П1 %d" % PRE_P1, KS.with_rv(D, SS.redist(D, PRE_P1)))):
            for v in VARS:
                parts = walk(Ds, v)
                b1, b2 = SW._prop_bad(Ds, parts), edf_bad(parts, v)
                bad += ["[%s] %s %s" % (name, v, b) for b in b1 + b2]
                print("check [%s] %s" % (name, _summ(SW._summary(VARS[v]["id"], SW.levels(Ds, parts)), parts)))
        return bad
    D = UW.load()
    for v, f in saved.items():
        parts = walk(D, v)
        bad += ["%s %s" % (v, b) for b in SW._prop_bad(D, parts) + edf_bad(parts, v)]
        print("check " + _summ(SW._summary(VARS[v]["id"], SW.levels(D, parts)), parts))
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
