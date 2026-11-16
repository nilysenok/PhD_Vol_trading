"""W5-P, допуск до расчёта (карточка `docs/otchety/harj_struct/W5/P/CARD.md`, разд. 9; гейты `W5/P/GATES.md`). Только чтение: ничего не пишет (sha архивов, реестра, файла ключей, склада K, рядов K и списка выходов P до и после — в `main`).
До регистрации на реальной RV t⁺ D_M не считаются потери, QLIKE и подгонки: на реальной цели — только вложение без подгонки (пустой пул); всё остальное — на синтетической RV = F⁰·exp(ε) (`wp_syn`, `wk_syn`) с реальными календарём, F⁰ и состоянием.
Допуски объявлены в `GATES.md` до первого запуска.
- `--inputs` (B1): sha256 rck, списков t⁺ и пар; 2198 пар; склад K — тот же файл `W3/K/store/wk_store.npz`, версия `wk-1`.
- `--nest` (B2–B4): пустой пул → все ряды VARS = S-RCK побитно; P1 без квадратичных столбцов = `wk_walk.walk(·, "wk1a")` побитно (ln A, параметры, k, sha T/XT/XR), два мира; z̃²·0 — ≤ 1e-12; dist2 с Xs = Xb = [1, z̃] = `wk_walk.walk(·, "wk1")` побитно; нетавтологичность — P1 ≠ K1a на квадратичном мире.
- `--ident` (B5): P2 при σ const и линейном μ: b = (XᵀX/n + 2λσ̂²J)⁻¹Xᵀε/n, σ̂² = mean r² (≤ 1e-6); ln A = калибровка формы Xb (σ̂²/2 поглощена k_T, ≤ 1e-12).
- `--known` (B6): полная выборка, 5 повторов seed 20…24: P1 (QLIKE уровня) и P2 (правдоподобие, h = Xb + σ̂²/2) восстанавливают G квадратичного мира (≤ 0,03); в линейном мире |γ̂ квадратичных| ≤ 0,03.
- `--pit` (B7): квадратичный мир seed 1; порча RV пар t⁺ > d*, F⁰ и z строк d > d* не меняет прогнозы d ≤ d* побитно (все ряды VARS; три d*); порча пары t⁺ = D меняет P1; «закрыто + 1» отказан сторожем; квадрат — от обрезанного z̃ (|z̃| ≤ 4, z̃² ≤ 16), построитель T и R один (по строкам).
- `--syn` (B8): нуль seed 10…14 — средняя цена P1, P2 к F⁰ на активных датах ≤ 0,50 %; квадратичный мир seed 0 — P1, P2 лучше F⁰ и лучше K1a; F > 0 и конечен; мир масштаба K — описание.
- `--shift` (B9): источник P1e — ровно 252 сессии склада раньше, без переноса; маска P1e = маска K1e.
- `--pen` (B10): (а) z̃² − mean_T — ln A P1 и P2 ≤ 1e-6; (б) z̃²/sd_T — max |Δ ln A| на активных датах, правило: ≤ 1e-3 в обоих мирах у P1 и P2 → дополнительного ряда нет; sd_T(z̃²) по реальным входам (без целей) — описание.
- `--act`: 75 активных месяцев с 2020-08-03 (как K). `--scan` (B12): `w1_guard.team_scan("P")`. `--time` (B13). `--all` (B14): всё, кроме `--time`; rc 0 только если всё прошло.
Запуск: python3 -W ignore -m models_v2.s18.wp_chk --all"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_w3_core as XC  # noqa: E402
from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wp_model as PM  # noqa: E402
from models_v2.s18 import wp_syn as S  # noqa: E402
from models_v2.s18 import wp_walk as W  # noqa: E402

ROOT = WKD.ROOT
H = ROOT / "data/regen/harj_struct"
ARCH = [WFD.RCK, H / "RD/rcd.parquet", H / "W1/A/W1-A1.parquet", ROOT / XC.SRC["k1_a"], ROOT / XC.SRC["k1_n"], WKD.OUT]
ACT0, N_ACT = np.datetime64("2020-08-03"), 75
NULL_MAX, NULL_SEEDS, KNOWN_SEEDS = 0.50, (10, 11, 12, 13, 14), (20, 21, 22, 23, 24)
TOL_NEST0, TOL_IDENT_A, TOL_IDENT_B, TOL_KNOWN, TOL_CENTER, PEN_RULE = 1e-12, 1e-6, 1e-12, 0.03, 1e-6, 1e-3
_C = {}


def _D() -> dict:
    if "D" not in _C:
        _C["D"] = WK.load(st=WKD.load(WKD.OUT))
    return _C["D"]


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def _files(d) -> list:
    return sorted(p for p in d.rglob("*") if p.is_file()) if d.exists() else []


def snapshot() -> dict:
    fs = ARCH + [REG.CKPT, REG.TRIALS] + _files(WK.OUT) + _files(W.OUT)
    s = {str(p): _sha(p) for p in fs}
    s["W5/P существует"] = str(W.OUT.exists())
    return s


def _act(df: pd.DataFrame) -> np.ndarray:
    return (df["active"] & ~df["masked"]).to_numpy()


def _run(D: dict, var: str, pool=None) -> pd.DataFrame:
    return W.assemble(D, var, W.walk(D, var, pool))


def _lnA(parts: list, n: int) -> np.ndarray:
    out = np.zeros(n)
    for a, b, r in parts:
        if r["lnA"] is not None:
            out[a:b] = r["lnA"]
    return out


def _worlds(D) -> dict:
    return {"квадратичный seed 0": KS.with_rv(D, S.quadw(D, 0)), "масштаб K seed 0": KS.with_rv(D, KS.scale(D, 0))}


def k_inputs() -> list:
    bad = []
    if WFD.sha_file(WFD.RCK) != WFD.RCK_SHA:
        bad.append("sha256 rck ≠ зафиксированному")
    x = pd.read_parquet(WFD.RCK, columns=["d", "t_plus"])
    if WFD.sha_dates(x) != (WFD.SHA_T, WFD.SHA_DT):
        bad.append("sha списков дат ≠ пакету")
    D = _D()
    st = WKD.load(WKD.OUT)
    if len(D["tp"]) != WFD.N_D or not (np.diff(D["tp"]) > np.timedelta64(0)).all():
        bad.append("не 2198 пар или t⁺ не возрастает")
    if st["meta"]["v"] != WKD.VERSION or st["path"] != str(WKD.OUT):
        bad.append("склад не W3/K/store/wk_store.npz версии wk-1")
    print("inputs: rck %s… t⁺ %s… пары %s…, n = %d; склад %s (v %s, sha %s…); архивы: %s" % (WFD.RCK_SHA[:12], WFD.SHA_T[:12], WFD.SHA_DT[:12], len(D["tp"]), st["path"],
                                                                                    st["meta"]["v"], _sha(WKD.OUT)[:12], {p.name: _sha(p)[:12] for p in ARCH}))
    return bad


def _same_parts(pa: list, pb: list) -> tuple:
    """(побитно ln A, p, k, sha во всех месяцах; max |Δ ln A|)."""
    same, worst = True, 0.0
    for (a, b, r), (a2, b2, r2) in zip(pa, pb):
        same &= (a, b, r["active"]) == (a2, b2, r2["active"])
        if r["lnA"] is None or r2["lnA"] is None:
            same &= r["lnA"] is None and r2["lnA"] is None
            continue
        same &= r["lnA"].tobytes() == r2["lnA"].tobytes() and r["sha"] == r2["sha"] and np.float64(r["k"]).tobytes() == np.float64(r2["k"]).tobytes()
        same &= np.nan_to_num(r["p"], nan=-9e9).tobytes() == np.nan_to_num(r2["p"], nan=-9e9).tobytes()
        worst = max(worst, float(np.max(np.abs(r["lnA"] - r2["lnA"]))) if len(r["lnA"]) else 0.0)
    return same and len(pa) == len(pb), worst


def k_nest() -> list:
    D, bad = _D(), []
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv", "F"])
    for v in W.VARS:
        df = _run(D, v, pool=lambda a: np.array([], int))
        same = all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")) and df["F"].to_numpy().tobytes() == ref["F"].to_numpy().tobytes()
        bad += [] if same else ["%s: пустой пул — F ≠ S-RCK побитно" % v]
    print("nest: пустой пул (реальные входы, без подгонки) → F = S-RCK побитно у %d рядов: %s" % (len(W.VARS), not bad))
    for name, Ds in _worlds(D).items():
        ka, k1 = WK.walk(Ds, "wk1a"), WK.walk(Ds, "wk1")
        s_lin, w_lin = _same_parts(W.walk(Ds, "lin"), ka)
        _, w_zero = _same_parts(W.walk(Ds, "zero"), ka)
        s_k1, w_k1 = _same_parts(W.walk(Ds, "k1"), k1)
        fa = WK.assemble(Ds, "wk1a", ka)["F"].to_numpy()
        fl = _run(Ds, "lin")["F"].to_numpy()
        print("nest [%s]: P1 без z̃² = W3-K1a побитно (ln A, p, k, sha T/XT/XR; F сборки): %s / %s, max |Δ ln A| %.1e; z̃²·0 к K1a max |Δ ln A| %.2e (≤ %.0e); dist2 Xs = Xb = [1, z̃] = W3-K1 побитно: %s, max |Δ ln A| %.1e"
              % (name, s_lin, fa.tobytes() == fl.tobytes(), w_lin, w_zero, TOL_NEST0, s_k1, w_k1))
        bad += [] if s_lin and fa.tobytes() == fl.tobytes() else ["[%s] P1 без z̃² ≠ K1a побитно" % name]
        bad += [] if w_zero <= TOL_NEST0 else ["[%s] z̃²·0: max |Δ ln A| %.2e > %.0e" % (name, w_zero, TOL_NEST0)]
        bad += [] if s_k1 else ["[%s] dist2 (Xs = Xb) ≠ K1 побитно" % name]
    Dq = KS.with_rv(D, S.quadw(D, 0))
    diff = float(np.max(np.abs(np.log(_run(Dq, "wp1")["F"].to_numpy() / WK.assemble(Dq, "wk1a", WK.walk(Dq, "wk1a"))["F"].to_numpy()))))
    print("nest: нетавтологичность — на квадратичном мире max |ln F(P1)/F(K1a)| = %.3f (> 0,01)" % diff)
    return bad + ([] if diff > 0.01 else ["P1 ≈ K1a на квадратичном мире — вложение слепо"])


def _month_X(D: dict, var: str, a: int, b: int) -> tuple:
    v = W.spec(var)
    Z, mask = D["Z"][v["z"]], D["masks"][v["z"]]
    P = RL.pool_of("CK", None, D["x"], a)
    T = P[~mask[P]]
    R = np.arange(a, b)
    okR = ~mask[R]
    XT, XR = M.std(Z[T], Z[R[okR]])
    return T, XT, XR, okR


def k_ident() -> list:
    D, bad = _D(), []
    Ds = KS.with_rv(D, S.quadw(D, 0))
    U = Ds["rv"] / Ds["F0"]
    e = np.log(U)
    wa, wr, wb = 0.0, 0.0, 0.0
    for a, b, r in W.walk(Ds, "lin2"):
        if not r["active"]:
            continue
        T, XT, XR, okR = _month_X(Ds, "lin2", a, b)
        bb, s0 = r["p"][:4], r["p"][4]
        s2 = np.exp(2.0 * s0)
        J = np.eye(4)
        J[0, 0] = 0.0
        n = len(T)
        bcf = np.linalg.solve(XT.T @ XT / n + 2.0 * PM.LAM * s2 * J, XT.T @ e[T] / n)
        res = e[T] - XT @ bb
        wa = max(wa, float(np.max(np.abs(bb - bcf))))
        wr = max(wr, abs(float(np.mean(res * res)) / s2 - 1.0))
        ln_loc, _, _ = M.calibrate(XT @ bb, U[T], XR @ bb)
        wb = max(wb, float(np.max(np.abs(r["lnA"][okR] - ln_loc))) if okR.any() else 0.0)
    print("ident: P2 при σ const и линейном μ — max |b − b_гребня(2λσ̂²)| %.2e, max |σ̂²/mean r² − 1| %.2e (≤ %.0e); ln A − калибровка формы Xb: max %.2e (≤ %.0e)"
          % (wa, wr, TOL_IDENT_A, wb, TOL_IDENT_B))
    bad += [] if max(wa, wr) <= TOL_IDENT_A else ["P2: b или σ̂² ≠ решению гребня"]
    return bad + ([] if wb <= TOL_IDENT_B else ["P2: σ̂²/2 не поглощена k_T"])


def k_known() -> list:
    D, bad = _D(), []
    ok = ~D["mask"]
    X = S.xq(D)[ok]
    g1, g2, gl = [], [], []
    for sd in KNOWN_SEEDS:
        Uq = (S.quadw(D, sd) / D["F0"])[ok]
        g1.append(M.fit_point(X, Uq))
        b, s = PM.fit_dist2(X, X[:, :1], np.log(Uq))
        g2.append(b + np.r_[0.5 * np.exp(2.0 * s[0]), np.zeros(6)])
        gl.append(M.fit_point(X, (S.linw(D, sd) / D["F0"])[ok]))
    m1, m2, ml = (np.mean(g, axis=0) for g in (g1, g2, gl))
    e1, e2, el = float(np.max(np.abs(m1 - S.G_Q))), float(np.max(np.abs(m2 - S.G_Q))), float(np.max(np.abs(ml[4:])))
    print("known: квадратичный мир (полная выборка, среднее seed 20…24): G %s; P1 γ̂ %s (max |Δ| %.4f); P2 h-коэффициенты %s (max |Δ| %.4f); линейный мир — квадратичные γ̂ %s (max %.4f); допуск %.2f"
          % (np.round(S.G_Q, 3).tolist(), np.round(m1, 4).tolist(), e1, np.round(m2, 4).tolist(), e2, np.round(ml[4:], 4).tolist(), el, TOL_KNOWN))
    bad += [] if e1 <= TOL_KNOWN else ["P1 не восстанавливает G"]
    bad += [] if e2 <= TOL_KNOWN else ["P2 не восстанавливает G"]
    return bad + ([] if el <= TOL_KNOWN else ["линейный мир: квадратичные γ̂ ≠ 0"])


def _cuts(D) -> list:
    pos = YA.month_starts(D["x"]["d"])
    act = [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    return [act[10] + 5, act[40] + 3, act[70] + 9]


def k_pit() -> list:
    D, bad = _D(), []
    Ds = KS.with_rv(D, S.quadw(D, 1))
    base = {v: _run(Ds, v)["F"].to_numpy() for v in W.VARS}
    rng = np.random.default_rng(7)
    for i in _cuts(D):
        ds = D["d"][i]
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        fut_t, fut_d = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][fut_t] *= np.exp(rng.normal(0, 1.5, fut_t.sum()))
        C["F0"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        for z in C["Z"].values():
            z[fut_d] += rng.normal(0, 2.0, z[fut_d].shape)
        for v in W.VARS:
            f = _run(C, v)["F"].to_numpy()
            if f[: i + 1].tobytes() != base[v][: i + 1].tobytes():
                bad.append("%s: порча после %s меняет прогноз ≤ d*" % (v, pd.Timestamp(ds).date()))
        a = max(p for p in YA.month_starts(D["x"]["d"]) if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j = int(P[np.argmax(D["tp"][P])])
        C2 = dict(Ds, rv=Ds["rv"].copy())
        C2["rv"][j] *= 50.0
        f2 = _run(C2, "wp1")["F"].to_numpy()
        blind = f2[a: i + 1].tobytes() == base["wp1"][a: i + 1].tobytes()
        print("pit: d* = %s — все ряды VARS ≤ d* побитно: %s; порча пары t⁺ = %s (в пуле месяца) меняет W5-P1: %s"
              % (pd.Timestamp(ds).date(), not any(str(pd.Timestamp(ds).date()) in b for b in bad), pd.Timestamp(D["tp"][j]).date(), not blind))
        bad += ["проверка PIT слепа при d* = %s" % pd.Timestamp(ds).date()] if blind else []
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731  «закрыто + 1»: пара дня D
    try:
        _run(Ds, "wp1", pool=mut)
        bad.append("мутант «закрыто + 1» не отказан")
        caught = False
    except SystemExit:
        caught = True
    sq, rows = True, True
    for a, b, r in W.walk(Ds, "wp1"):
        if not r["active"]:
            continue
        T, XT, XR, okR = _month_X(Ds, "wp1", a, b)
        QT, QR = W.design(XT, XR, "on")
        sq &= bool(np.abs(XT[:, 1:]).max() <= M.ZCLIP and QT[:, 4:].max() <= M.ZCLIP ** 2 and np.array_equal(QT[:, 4:], XT[:, 1:] ** 2) and np.array_equal(QR[:, 4:], XR[:, 1:] ** 2))
        if len(XR) > 1:
            rows &= bool(np.array_equal(W.design(XT, XR[:1], "on")[1], QR[:1]))
    print("pit: мутант пула «закрыто + 1» отказан сторожем прохода: %s; квадрат — от обрезанного z̃ (|z̃| ≤ 4, z̃² ≤ 16, z̃² = z̃·z̃ у T и R): %s; построитель по строкам (строка R не зависит от других строк R): %s"
          % (caught, sq, rows))
    return bad + ([] if sq else ["квадрат не от обрезанного z̃"]) + ([] if rows else ["построитель R зависит от других строк"])


def k_syn() -> list:
    D, bad = _D(), []
    names = list(W.VARS) + ["K1a"]
    cost = {v: [] for v in names}
    for sd in NULL_SEEDS:
        Ds = KS.with_rv(D, KS.null(D, sd))
        for v in names:
            df = WK.assemble(Ds, "wk1a", WK.walk(Ds, "wk1a")) if v == "K1a" else _run(Ds, v)
            a, F = _act(df), df["F"].to_numpy()
            bad += [] if (np.isfinite(F).all() and (F > 0).all()) else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]
            cost[v].append(100.0 * (KS.qlike(Ds["rv"][a], F[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1.0))
    mc = {v: float(np.mean(c)) for v, c in cost.items()}
    print("syn: нуль, цена к F⁰ на активных датах, %% (среднее 5 повторов; по повторам): %s" % {v: (round(mc[v], 3), [round(x, 3) for x in c]) for v, c in cost.items()})
    for v in ("wp1", "wp2"):
        bad += [] if mc[v] <= NULL_MAX else ["нуль: цена %s %.3f %% > %.2f %%" % (v, mc[v], NULL_MAX)]
    for name, Ds, orc in (("квадратичный seed 0", KS.with_rv(D, S.quadw(D, 0)), S.oracle(D, S.G_Q)),
                          ("масштаб K seed 0", KS.with_rv(D, KS.scale(D, 0)), D["F0"] * np.exp((KS.scale_sigma(D) ** 2 - KS.SIG_S ** 2) / 2.0))):
        q = {}
        for v in list(W.VARS) + ["K1a", "K1"]:
            df = WK.assemble(Ds, {"K1a": "wk1a", "K1": "wk1"}[v], WK.walk(Ds, {"K1a": "wk1a", "K1": "wk1"}[v])) if v in ("K1a", "K1") else _run(Ds, v)
            a, F = _act(df), df["F"].to_numpy()
            bad += [] if (np.isfinite(F).all() and (F > 0).all()) else ["%s: F не конечен или ≤ 0 (%s)" % (v, name)]
            q[v] = KS.qlike(Ds["rv"][a], F[a])
        q0, qo = KS.qlike(Ds["rv"][a], Ds["F0"][a]), KS.qlike(Ds["rv"][a], orc[a])
        print("syn [%s], QLIKE на активных датах: F⁰ %.5f, оракул %.5f (%+.3f %%); %s; к F⁰, %%: %s"
              % (name, q0, qo, 100 * (qo / q0 - 1), {v: round(x, 5) for v, x in q.items()}, {v: round(100 * (x / q0 - 1), 3) for v, x in q.items()}))
        if name.startswith("квадратичный"):
            for v in ("wp1", "wp2"):
                bad += [] if q[v] < q0 and q[v] < q["K1a"] else ["квадратичный мир: %s не лучше F⁰ или K1a" % v]
    return bad


def k_shift() -> list:
    D, bad = _D(), []
    src, pos, sdt = D["src"], D["pos"], D["sdates"]
    exact = bool((src == pos - WK.SHIFT).all() and (src >= 0).all() and (src < pos).all())
    lag = np.searchsorted(sdt, D["d"]) - src
    Dn = KS.with_rv(D, KS.null(D, 2))
    df = _run(Dn, "wp1e")
    same_mask = bool((df["masked"].to_numpy() == D["masks"]["shift"]).all())
    v = W.spec("wp1e")
    print("shift: источник P1e = позиция − 252 сессии склада, без переноса: %s; лаг в сессиях min/max %d/%d; вход z P1e = Z[\"shift\"] (как K1e): %s; маска P1e = маска K1e (%d строк): %s"
          % (exact, lag.min(), lag.max(), v["z"] == WK.VARS["wk1e"]["z"], int(D["masks"]["shift"].sum()), same_mask))
    bad += [] if exact and lag.min() == lag.max() == WK.SHIFT else ["сдвиг не ровно 252 сессии или с переносом"]
    return bad + ([] if same_mask and v["z"] == WK.VARS["wk1e"]["z"] else ["маска или вход P1e ≠ K1e"])


def k_pen() -> list:
    D, bad = _D(), []
    sds = []
    for a, b, r in W.walk(KS.with_rv(D, KS.null(D, 3)), "wp1"):
        if r["active"]:
            _, XT, _, _ = _month_X(D, "wp1", a, b)
            sds.append(np.std(XT[:, 1:] ** 2, axis=0, ddof=1))
    sds = np.array(sds)
    print("pen: sd_T(z̃²) по реальным входам (без целей), 75 месяцев, по z1, z2, z3: медиана %s, min %s, max %s (у линейных z̃ sd_T = 1)"
          % (np.round(np.median(sds, 0), 3).tolist(), np.round(sds.min(0), 3).tolist(), np.round(sds.max(0), 3).tolist()))
    worst = {}
    for name, Ds in _worlds(D).items():
        n = len(Ds["F0"])
        act = _act(_run(Ds, "wp1"))
        for base, c, s in (("wp1", "c1", "wp1s"), ("wp2", "c2", "s2")):
            l0 = _lnA(W.walk(Ds, base), n)
            dc = float(np.max(np.abs(_lnA(W.walk(Ds, c), n) - l0)[act]))
            ds_ = np.abs(_lnA(W.walk(Ds, s), n) - l0)[act]
            dsc, msc = float(np.max(ds_)), float(np.mean(ds_))
            worst[(name, base)] = dsc
            print("pen [%s] %s: (а) центрирование z̃² max |Δ ln A| %.2e (≤ %.0e); (б) z̃²/sd_T max |Δ ln A| %.2e, среднее %.2e (правило ≤ %.0e)" % (name, W.VARS[base]["id"], dc, TOL_CENTER, dsc, msc, PEN_RULE))
            bad += [] if dc <= TOL_CENTER else ["[%s] %s: центрирование меняет ln A > %.0e" % (name, base, TOL_CENTER)]
    need = max(worst.values()) > PEN_RULE
    print("pen: решение по правилу (объявлено до счёта): %s; ряд W5-P1s в VARS: %s" % ("нужен объявленный ряд P1s (z̃²/sd_T)" if need else "масштаб штрафа на z̃² несуществен — дополнительного ряда нет",
                                                                                   "wp1s" in W.VARS))
    return bad + ([] if need == ("wp1s" in W.VARS) else ["состав рядов не соответствует правилу B10 (б)"])


def k_act() -> list:
    D = _D()
    pos = YA.month_starts(D["x"]["d"])
    act = [D["d"][a] for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    print("act: активных месяцев %d, первый %s (ожидается %d, %s)" % (len(act), act[0], N_ACT, ACT0))
    return [] if (len(act), act[0]) == (N_ACT, ACT0) else ["включение ≠ 75 месяцев с 2020-08-03"]


def k_scan() -> list:
    b = GU.team_scan("P")
    print("scan: w1_guard.team_scan(P): %s" % (b or "пусто"))
    return b


def k_time() -> list:
    D = _D()
    Ds = KS.with_rv(D, KS.null(D, 3))
    out = []
    for v in W.VARS:
        t0 = time.process_time()
        W.walk(Ds, v)
        out.append((v, time.process_time() - t0))
    print("time: CPU-секунд на проход ряда (75 активных месяцев, 1 поток): %s" % {v: round(t, 2) for v, t in out})
    return []


CHECKS = dict(inputs=k_inputs, nest=k_nest, ident=k_ident, known=k_known, pit=k_pit, syn=k_syn, shift=k_shift, pen=k_pen, act=k_act, scan=k_scan, time=k_time)


def main(argv) -> int:
    names = [k for k in CHECKS if k != "time"] if "--all" in argv else [a[2:] for a in argv if a[2:] in CHECKS]
    if not names:
        print(__doc__)
        return 2
    before, bad = snapshot(), {}
    for k in names:
        b = CHECKS[k]()
        bad[k] = b
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)))
    after = snapshot()
    ro = after == before
    print("только чтение (sha архивов, реестра, ключей, склада K, рядов K и выходов W5/P до и после равны; W5/P создан: %s): %s%s"
          % (after["W5/P существует"], ro, "" if ro else "; изменились: %s" % sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))))
    allok = ro and after["W5/P существует"] == "False" and not any(bad.values())
    if "--all" in argv:
        print("all: %s" % ("ok" if allok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
