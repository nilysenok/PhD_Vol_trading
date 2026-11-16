"""W9-X, помесячный проход (карточка `docs/otchety/harj_struct/W9/X/CARD.md`, разд. 2–5; отличие и доказательство — `W9/X/DIFF.md`; Ж-287 п. 3): точный оператор нормировки S над поправкой U1.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Опора F_A — сохранённый W1-A1 (`wu_walk.A_PATH`, sha `wu_walk.A_SHA`), кадр — `wu_walk.load` (F0 := F_A, FR — S-RCK справочно). Параметры b̂ месяца — **побитно W8-U1** (гребень МНК ln(RV/F_A) класса W6-Q2):
в синтетике — из `wu_walk.walk(D, "wu1")` того же мира; на реальных датах — из сохранённого ряда `W8/U/W8-U1.parquet` (колонки p0…p6), со сверкой `src_bad` без реальной RV.
Тот же X = [1, z̃₁..₃, z̃₁²/s₁..z̃₃²/s₃] (`wk_model.std`, `wp_walk.design(·, "scale")`), тот же пул T (`r_loss.pool_of("CK")`, t⁺ ≤ D, без маски), та же маска, включение 630 (`r_walk.MIN_POOL`).
Конечная функция — `ws_model.final` импортом, без правки: ln F = ln F_A + clip(h; min_T h, max_T h) − m_T, h = X b̂, m_T = ln mean_T e^{h}. k_T не применяется (хранится справочно в колонке `k_U`).
До включения и в строках маски F = F_A копией (`wk_walk.assemble`, ветка). Нормируется только множитель A = F/F_A; m_T считается по состояниям x пула, RV в него не входит.
Ряды (`VARS`, регистрируются): wx1n — W9-U1n (main; b̂ = W8-U1); wx1ne — W9-U1ne (ctrl; b̂ = W8-U1e, x — состояние сессии на 252 сессии склада раньше, без переноса, маска K1e).
Поле `k` ряда — аддитивный уровень −m_T (ln A = k + clip(h)); `p0…p6` — b̂ (= W8-U1 / W8-U1e); `k_U` — k_T исходного ряда U (только для сверки «разность — постоянная месяца»).
Публичное API: `VARS`, `OUT`, `SRC`, `PRE_NULL`, `PRE_RED`; `spec(var)`; `params_saved(D, var) -> list`; `src_bad(D, var, src) -> list`; `walk(D, var, pool=None, src=None) -> list`;
`assemble(D, var, parts) -> DataFrame`; `const_bad(parts, ref_lnA) -> list`; `run(var)` — только после регистрации (`w1_reg.require("X", id)`), отказ при существующем выходе;
`check()` — только чтение (свойство mean_T A = 1 на каждом активном месяце; до записи — синтетика seeds разработки, реальная RV не используется).
Запуск: python3 -W ignore -m models_v2.s18.wx_walk --run wx1n|wx1ne | --check"""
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
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import ws_syn as SS  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402
from models_v2.s18 import wu_walk as UW  # noqa: E402

OUT = WKD.ROOT / "data/regen/harj_struct/W9/X"
NP = WK.NP
TOL_PROP, TOL_CONST = 1e-12, 1e-12
PRE_NULL, PRE_RED = 69300, 69301          # seeds разработки (`W9/X/SEEDS.md`) — `--check` до записи рядов
VARS = {
    "wx1n": dict(id="W9-U1n", src="wu1", z="main"),
    "wx1ne": dict(id="W9-U1ne", src="wu1e", z="shift"),
}
SRC = {      # сохранённые ряды U — источник b̂ на реальных датах (sha — как в шапках таблиц W8, `W8/W8_MAIN.csv`)
    "wu1": (UW.OUT / "W8-U1.parquet", "2a37fcb4e6af0bc1c0292cfc78fa6f65949a9deeb8e72750d2ffb83726e2497b"),
    "wu1e": (UW.OUT / "W8-U1e.parquet", "bceb61a9b10c6176d05e515d0382be04366b1a62da252b537a9c14fc4fad1add"),
}
PC = ["p%d" % i for i in range(7)]
ZKEY = {"main": "wk1a", "shift": "wk1e"}       # ряд K с той же маской — для `wk_walk.assemble`


def spec(var: str) -> dict:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    return VARS[var]


def _bounds(D: dict) -> list:
    pos = YA.month_starts(D["x"]["d"])
    return list(zip(pos, pos[1:] + [len(D["x"])]))


def params_saved(D: dict, var: str) -> list:
    """[(a, b, res)] параметров U по сохранённому ряду W8-U1 / W8-U1e: active, n_pool, n_train, k, nclip, p0…p6, lnA. Колонки rv и F не читаются. Отказ при чужом sha, датах, маске
    или параметрах, не постоянных внутри месяца."""
    f, sha = SRC[spec(var)["src"]]
    if WFD.sha_file(f) != sha:
        raise SystemExit("%s: sha256 ≠ зафиксированному — отказ" % f.name)
    s = pd.read_parquet(f, columns=["d", "t_plus", "refit", "active", "masked", "n_pool", "n_train", "k", "nclip"] + PC + ["lnA"])
    if len(s) != len(D["d"]) or not (np.array_equal(s["d"].to_numpy("datetime64[ns]"), D["d"]) and np.array_equal(s["t_plus"].to_numpy("datetime64[ns]"), D["tp"])):
        raise SystemExit("%s: d, t_plus ≠ кадру побитно — отказ" % f.name)
    if not np.array_equal(s["masked"].to_numpy(bool), D["masks"][spec(var)["z"]]):
        raise SystemExit("%s: маска ≠ маске прохода — отказ" % f.name)
    out = []
    for a, b in _bounds(D):
        blk = s.iloc[a:b]
        num = blk[["n_pool", "n_train", "k", "nclip"] + PC].to_numpy(float)
        const = bool((blk["refit"].to_numpy("datetime64[ns]") == D["d"][a]).all() and blk["active"].nunique() == 1 and
                     all(np.array_equal(num[i], num[0], equal_nan=True) for i in range(len(num))))
        if not const:
            raise SystemExit("%s: месяц %s — refit, active или параметры не постоянны внутри месяца — отказ" % (f.name, pd.Timestamp(D["d"][a]).date()))
        act = bool(blk["active"].iloc[0])
        p = np.full(NP, np.nan)
        p[:7] = num[0, 4:]
        out.append((a, b, dict(active=act, n=int(num[0, 0]), nT=int(num[0, 1]) if act else 0, k=float(num[0, 2]), p=p, nclip=int(num[0, 3]) if act else 0,
                               lnA=blk["lnA"].to_numpy(float) if act else None, sha="")))
    return out


def _month(D: dict, v: dict, a: int, b: int, P: np.ndarray, th: np.ndarray) -> tuple:
    Z, mask = D["Z"][v["z"]], D["masks"][v["z"]]
    R = np.arange(a, b)
    okR = ~mask[R]
    T = P[~mask[P]]
    XT, XR = M.std(Z[T], Z[R[okR]])
    QT, QR = W.design(XT, XR, "scale")
    return T, okR, XT, XR, QT @ th, QR @ th


def src_bad(D: dict, var: str, src: list, pool=None) -> list:
    """Сверка источника параметров без реальной RV: пул, T и активность = проходу; k + clip(X_R b̂; min_T X b̂, max_T X b̂) = сохранённый ln A ряда U побитно (тот же `wk_model.calibrate` по операциям);
    в строках маски и вне активных месяцев ln A = 0. Новый ряд здесь не считается (m_T не вычисляется)."""
    v, bad = spec(var), []
    pool = pool or (lambda a: RL.pool_of("CK", None, D["x"], a))
    if [(a, b) for a, b, _ in src] != _bounds(D):
        return ["границы месяцев источника ≠ проходу"]
    for a, b, s in src:
        P = np.asarray(pool(a), int)
        if bool(s["active"]) != (len(P) >= RW.MIN_POOL) or s["n"] != len(P):
            bad.append("%s: active / n_pool источника ≠ пулу" % pd.Timestamp(D["d"][a]).date())
            continue
        if not s["active"]:
            if s["lnA"] is not None and np.any(s["lnA"] != 0):
                bad.append("%s: неактивный месяц с ln A ≠ 0" % pd.Timestamp(D["d"][a]).date())
            continue
        th = np.asarray(s["p"][:7], float)
        T, okR, _, _, hT, hR = _month(D, v, a, b, P, th)
        hc = np.clip(hR, float(hT.min()), float(hT.max()))
        rec = np.zeros(b - a)
        rec[okR] = s["k"] + hc
        ok = s["nT"] == len(T) and np.isfinite(th).all() and int(np.sum(hc != hR)) == s["nclip"] and rec.tobytes() == np.asarray(s["lnA"], float).tobytes()
        bad += [] if ok else ["%s: n_train, nclip или k + clip(X b̂) ≠ сохранённому ln A побитно" % pd.Timestamp(D["d"][a]).date()]
    return bad


def walk(D: dict, var: str, pool=None, src=None) -> list:
    """[(a, b, res)] по месяцам. src — параметры U по месяцам (по умолчанию `wu_walk.walk(D, spec(var)["src"], pool)` — b̂ W8-U1 / W8-U1e этого мира); pool(a) -> индексы пар пула
    (по умолчанию `r_loss.pool_of("CK")`); пара с t⁺ > D — отказ; пул, T или активность ≠ источнику — отказ."""
    v = spec(var)
    pool = pool or (lambda a: RL.pool_of("CK", None, D["x"], a))
    src = UW.walk(D, v["src"], pool) if src is None else src
    if [(a, b) for a, b, _ in src] != _bounds(D):
        raise SystemExit("границы месяцев источника параметров ≠ проходу — отказ")
    out = []
    for a, b, s in src:
        P = np.asarray(pool(a), int)
        if len(P) and D["tp"][P].max() > D["d"][a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nT=0, k=np.nan, p=np.full(NP, np.nan), nclip=0, nzclip=0, lnA=None, sha="", lev=None, kU=np.nan)
        if bool(s["active"]) != res["active"] or s["n"] != len(P):
            raise SystemExit("%s: активность или пул источника параметров ≠ проходу — отказ" % pd.Timestamp(D["d"][a]).date())
        if res["active"]:
            th = np.asarray(s["p"][:7], float)
            if not np.isfinite(th).all():
                raise SystemExit("%s: b̂ источника не конечны — отказ" % pd.Timestamp(D["d"][a]).date())
            T, okR, XT, XR, hT, hR = _month(D, v, a, b, P, th)
            sha = WK._sha(T, XT, XR)
            if s["nT"] != len(T) or (s["sha"] and s["sha"] != sha):
                raise SystemExit("%s: T, X_T или X_R ≠ источнику параметров — отказ" % pd.Timestamp(D["d"][a]).date())
            lnA = np.zeros(b - a)
            lnA[okR], m, nclip = SM.final(hT, hR)
            dA, ncT = SM.prop(hT)
            res.update(nT=len(T), k=-m, p=np.pad(th, (0, NP - len(th)), constant_values=np.nan), nclip=nclip, nzclip=int(np.sum(np.abs(XR[:, 1:]) >= M.ZCLIP)), lnA=lnA, sha=sha,
                       kU=float(s["k"]), lev=dict(m=m, dA_T=dA, nclip_T=ncT, mlnA_T=float(np.mean(SM.final(hT, hT)[0])),
                                                  mlnA_R=float(np.mean(lnA[okR])) if okR.any() else np.nan, mA_R=float(np.mean(np.exp(lnA[okR]))) if okR.any() else np.nan))
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    """Сборка `wk_walk.assemble`: F = F_A·exp(ln A) на обученных строках, иначе F_A копией (ветка); колонки F_A — опора, k_U — k_T ряда U месяца (справочно)."""
    df = WK.assemble(D, ZKEY[spec(var)["z"]], parts)
    df["F_A"] = D["F0"][: len(df)]
    ku = np.full(len(df), np.nan)
    for a, b, r in parts:
        ku[a:b] = r["kU"]
    df["k_U"] = ku
    return df


def const_bad(parts: list, ref_lnA: np.ndarray, mask: np.ndarray) -> list:
    """ln A(W9) − ln A(U) внутри каждого активного месяца на строках вне маски постоянна (разброс ≤ 1e-12) и равна −(k_T + m_T) (≤ 1e-12): отличие от U — только уровень."""
    bad = []
    for a, b, r in parts:
        if not r["active"]:
            continue
        ok = ~mask[a:b]
        if not ok.any():
            continue
        dlt = r["lnA"][ok] - ref_lnA[a:b][ok]
        if not (float(np.ptp(dlt)) <= TOL_CONST and abs(float(dlt.mean()) - (r["k"] - r["kU"])) <= TOL_CONST):
            bad.append("месяц %d: ln A − ln A_U не постоянна (разброс %.1e) или ≠ −(k_T + m_T)" % (a, float(np.ptp(dlt))))
    return bad


def _lnA(parts: list, n: int) -> np.ndarray:
    out = np.zeros(n)
    for a, b, r in parts:
        if r["lnA"] is not None:
            out[a:b] = r["lnA"]
    return out


def run(var: str) -> pd.DataFrame:
    REG.require("X", spec(var)["id"])       # сторож «реестр до прогона» — до любого чтения данных; неизвестный вариант — отказ в spec
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    v = VARS[var]
    D = UW.load()
    src = params_saved(D, var)
    bad = src_bad(D, var, src)
    if bad:
        raise SystemExit("источник b̂ (сохранённый %s) не сверяется: %s — запись отказана" % (SRC[v["src"]][0].name, "; ".join(bad[:5])))
    fit = UW.walk(D, v["src"])        # повтор прохода U на реальных данных (после регистрации): b̂, n, T, k = сохранённым побитно
    same = all(r["p"][:7].tobytes() == s["p"][:7].tobytes() and r["n"] == s["n"] and r["nT"] == s["nT"] and np.float64(r["k"]).tobytes() == np.float64(s["k"]).tobytes()
               for (_, _, r), (_, _, s) in zip(fit, src) if s["active"])
    if not same:
        raise SystemExit("повторный wu_walk.walk(%s) ≠ сохранённым p0…p6, n, k побитно — запись отказана" % v["src"])
    parts = walk(D, var, src=src)
    bad = SW._prop_bad(D, parts) + const_bad(parts, _lnA(src, len(D["d"])), D["masks"][v["z"]])
    if bad:
        raise SystemExit("свойство уровня или «разность с U — постоянная месяца» нарушены: %s — запись отказана" % "; ".join(bad[:5]))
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


def _syn_frame() -> dict:
    """Реальные календарь, F_A, S-RCK и состояние; поле rv — NaN (реальная RV t⁺ не участвует)."""
    D = UW.load()
    return KS.with_rv(D, np.full(len(D["F0"]), np.nan))


def check() -> list:
    """Только чтение. Ряды записаны — свойство на реальном пути (b̂ из сохранённого W8-U1 / W8-U1e) и сверка с повторным walk побитно; не записаны — свойство и «разность с U1 —
    постоянная месяца» на синтетике над F_A (seeds разработки PRE_NULL, PRE_RED), реальная RV не используется."""
    bad = []
    saved = {v: OUT / (VARS[v]["id"] + ".parquet") for v in VARS}
    if not all(f.exists() for f in saved.values()):
        D = _syn_frame()
        print("check: ряды W9-X не записаны (до регистрации) — свойство уровня проверяется на синтетике над F_A, seeds %d, %d; реальная RV не используется" % (PRE_NULL, PRE_RED))
        for name, Ds in (("нуль %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("перераспределение %d" % PRE_RED, KS.with_rv(D, SS.redist(D, PRE_RED)))):
            for v in VARS:
                srcp = UW.walk(Ds, VARS[v]["src"])
                parts = walk(Ds, v, src=srcp)
                b1 = SW._prop_bad(Ds, parts)
                b2 = const_bad(parts, _lnA(srcp, len(Ds["d"])), Ds["masks"][VARS[v]["z"]])
                bad += ["[%s] %s %s" % (name, v, b) for b in b1 + b2]
                print("check [%s] %s; ln A − ln A_U постоянна в месяце: %s" % (name, SW._summary(VARS[v]["id"], SW.levels(Ds, parts)), not b2))
        return bad
    D = UW.load()
    for v, f in saved.items():
        parts = walk(D, v, src=params_saved(D, v))
        bad += ["%s %s" % (v, b) for b in SW._prop_bad(D, parts)]
        print("check " + SW._summary(VARS[v]["id"], SW.levels(D, parts)))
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
