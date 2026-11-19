"""W15-LB, проверки до фиксации на рабочем пути (карточка `docs/otchety/harj_struct/W15/LB/CARD.md`, разд. 2–7, 10; тождества — `W15/LB/DIFF.md` разд. 6; гейты `W15/LB/GATES.md` G5).
Только синтетика над W9: кадр `wlb_walk.syn_frame` (реальные d, t⁺, W9, z; rv = NaN). Реальная RV t⁺ не используется ни в одной подгонке и ни в одном выходе.
- inputs — sha W9-U1n, rck, склад K; 2198 дат; маска LB 1 строка (2022-04-29); 75 активных месяцев с 2020-08-03; K = 3 блока при включении; rv кадра = NaN.
- known — известный ответ на игрушке (две группы, λ = 0, остатки в выборке): exp(a_g)·J_g = mean_g(Y/W9) ≤ 1e-10; J по `fit_point` = групповое среднее e^{r}.
- nest — пустой пул → F = W9 побитно (5 рядов); RV ≡ W9 → F = W9 побитно (LB1, LB0, LBc, LBd); наклоны J → 0 (λ 1e300) → LB1 = LB0 (≤ 1e-12 по ln F);
  тождества месяца (`wlb_walk.idents`) на нуле и хвосте.
- oos — остатки центра вне обучения (№ 99): сдвиг e одной пары блока V_k меняет её остаток ровно на Δ и не меняет прочие остатки V_k и более ранних блоков;
  мутант «блок в обучении центра» (T_k ∪ V_k) обязан нарушать.
- pit — порча будущего (RV t⁺ > d*, W9 и z дней > d*) не меняет F ≤ d* побитно (5 рядов, 3 даты); порча пары пула и пары Ω меняет LB1 (проверка не слепа);
  мутант пула «закрыто + 1» отказан; мутант стандартизации z по всем строкам ловится той же порчей будущего.
- reg — черновик `REG.json` разбирается регистратором волн (`w1_reg_w2.rows_roles`), роли = `ROLES`, card_sha256 = sha CARD.md.
- scan — `w1_guard.team_scan("LB")` пуст.
API: `CHECKS`, `run_pre(names=None) -> dict`, `snapshot()`, `sha(p)`, `closure()`, `frame()`, `connected()`."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import w1_guard as GU
from models_v2.s18 import w1_reg as REG
from models_v2.s18 import w1_reg_w2 as RW2
from models_v2.s18 import wf_data as WFD
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wk_model as M
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wlb_data as LD
from models_v2.s18 import wlb_syn as SY
from models_v2.s18 import wlb_walk as WW
from models_v2.s18 import wq_model as QM

ROOT = WKD.ROOT
OUTD = ROOT / "docs/otchety/harj_struct/W15/LB"
ROLES = {"W15-LB1": "main", "W15-LB0": "abl", "W15-LBc": "ctrl", "W15-LBn": "ctrl", "W15-LBd": "ctrl"}
SKIP = ("ADMIT.json", "ADMIT.lock", "FREEZE.json")
TOL, TOL_KNOWN = 1e-12, 1e-10
_C = {}


def sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def frame() -> dict:
    if "D" not in _C:
        _C["D"] = WW.syn_frame()
    return _C["D"]


def snapshot(outd: Path = OUTD, skip=SKIP) -> dict:
    """sha реестра, ключей, rck, склада K, W9, документов W9/X и LB (кроме ADMIT.*, FREEZE.json); наличие выходов LB."""
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK, WKD.OUT, LD.W9_PATH]
    fs += [p for p in sorted((ROOT / "docs/otchety/harj_struct/W9/X").glob("*")) if p.is_file()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): sha(p) for p in fs}
    out["выходы W15/LB существуют"] = str(WW.OUT.exists())
    return out


def closure() -> dict:
    """sha256 замыкания импортов из `models_v2/**` (sys.modules) и входов: rck, склад K, W9-U1n."""
    base = ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, ROOT): sha(f) for f in fs}
    out.update({os.path.relpath(p, ROOT): sha(p) for p in (WFD.RCK, WKD.OUT, LD.W9_PATH)})
    return out


def F(D: dict, var: str, pool=None) -> np.ndarray:
    return WW.assemble(D, var, WW.walk(D, var, pool))["F"].to_numpy()


def worlds() -> tuple:
    D = frame()
    return (("нуль %d" % SY.PRE_NULL, KS.with_rv(D, SY.null(D, SY.PRE_NULL))), ("хвост %d" % SY.PRE_EFF, KS.with_rv(D, SY.eff(D, SY.PRE_EFF))))


def _act(D: dict) -> list:
    pos = YA.month_starts(D["x"]["d"])
    return [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]


def k_inputs() -> list:
    D, bad = frame(), []
    got = {"W9-U1n": (sha(LD.W9_PATH), LD.W9_SHA), "rck": (sha(WFD.RCK), WFD.RCK_SHA), "склад K": (sha(WKD.OUT), LD.WKD_SHA)}
    for k, (g, s) in got.items():
        bad += [] if g == s else ["sha %s ≠ зафиксированному" % k]
    act = _act(D)
    first = pd.Timestamp(D["d"][act[0]]).date() if act else None
    P = RL.pool_of("CK", None, D["x"], act[0])
    K0 = len(WW.blocks(P[~D["mask_lb"][P]]))
    nm, rvnan = int(D["mask_lb"].sum()), bool(np.isnan(D["rv"]).all() and D["x"]["rv"].isna().all())
    print("inputs: sha %s; дат %d; маска LB %d строк; активных месяцев %d с %s; блоков при включении %d; состояние z — столбцы %s склада K; rv кадра = NaN: %s"
          % ({k: g == s for k, (g, s) in got.items()}, len(D["d"]), nm, len(act), first, K0, WW.ZCOL, rvnan))
    ok = len(D["d"]) == WFD.N_D and nm == 1 and len(act) == 75 and str(first) == "2020-08-03" and K0 == 3 and rvnan
    return bad + ([] if ok else ["даты, маска, активные месяцы, блоки или rv кадра ≠ ожидаемым"])


def k_known() -> list:
    """Игрушка: z ∈ {0, 1} (две группы), X = [1, z], λ = 0, остатки в выборке: центр = групповое среднее e, J = групповое среднее e^{r}, exp(a)·J = групповое среднее U."""
    rng = np.random.default_rng(SY.PRE_PIT)
    n = 400
    z = (np.arange(n) % 2).astype(float)
    e = np.where(z > 0, 0.3, -0.2) + rng.standard_normal(n) * np.where(z > 0, 0.8, 0.3) + 1.5 * (rng.random(n) < 0.1)
    X = np.column_stack([np.ones(n), z])
    lam0 = np.zeros(2)
    a = X @ QM.fit_ln(X, e, lam0)
    r = e - a
    lnJ = X @ QM.fit_point(X, np.exp(r), lam0)
    err = 0.0
    for g in (0.0, 1.0):
        s = z == g
        err = max(err, abs(float(np.exp(a[s][0] + lnJ[s][0])) / float(np.mean(np.exp(e[s]))) - 1.0), abs(float(np.exp(lnJ[s][0])) / float(np.mean(np.exp(r[s]))) - 1.0))
    print("known: игрушка из 2 групп — max |exp(a)·J / mean(Y/W9) − 1|, |J / mean e^{r} − 1| = %.1e (≤ %.0e; Ньютон `fit_point` до max |∇| ≤ 1e-12)" % (err, TOL_KNOWN))
    return [] if err <= TOL_KNOWN else ["известный ответ exp(a)·J = E[Y/W9 | z] нарушен: %.1e" % err]


def k_nest() -> list:
    D, bad = frame(), []
    empty = lambda a: np.array([], int)  # noqa: E731
    _, Dn = worlds()[0]
    for v in WW.VARS:
        bad += [] if F(Dn, v, empty).tobytes() == D["F0"].tobytes() else ["%s: пустой пул — F ≠ W9" % v]
    D1 = KS.with_rv(D, D["F0"].copy())
    one = {v: F(D1, v).tobytes() == D["F0"].tobytes() for v in ("lb1", "lb0", "lbc", "lbd")}
    bad += ["%s: RV ≡ W9 — F ≠ W9" % v for v, ok in one.items() if not ok]
    old = WW.LAM
    WW.LAM = np.r_[0.0, np.full(len(old) - 1, 1e300)]      # наклоны → 0 у центра (общий у LB1 и LB0) и у J: J(z) → J₀
    try:
        f0, f1 = F(Dn, "lb0"), F(Dn, "lb1")
    finally:
        WW.LAM = old
    big = float(np.max(np.abs(np.log(f1 / f0))))
    bad += [] if big <= TOL else ["λ_J → ∞: LB1 ≠ LB0 (%.1e)" % big]
    print("nest: пустой пул → F = W9 побитно (5 рядов): %s; RV ≡ W9 → F = W9 побитно: %s; λ → ∞ → |ln F_LB1 − ln F_LB0| max %.1e (≤ %.0e)"
          % (not any("пустой" in b for b in bad), one, big, TOL))
    for name, Ds in worlds():
        s = WW.idents(Ds)
        ok = s["d0c"] <= TOL and s["d10"] <= TOL and s["center_same"] == 0.0 and not s["bad"]
        bad += [] if ok else ["[%s] тождества месяца нарушены: %s" % (name, {k: s[k] for k in ("d0c", "d10", "center_same", "cal")})]
        print("nest [%s]: ln F_LB0 − ln F_LBc − ln J₀ %.1e; ln F_LB1 − ln F_LB0 − ln(J/J₀) %.1e; центр общий: %s; калибровка LB1 %.1e, LBd %.1e"
              % (name, s["d0c"], s["d10"], s["center_same"] == 0.0, s["cal"]["lb1"], s["cal"]["lbd"]))
    return bad


def _oos_prop(D: dict, a: int, blocks) -> tuple:
    """Сдвиг e пары j из середины предпоследнего блока: (Δ остатка j − 0,7; max |Δ| прочих остатков блока и более ранних)."""
    P = RL.pool_of("CK", None, D["x"], a)
    T = P[~D["mask_lb"][P]]
    Z = D["Z"]["main"][:, WW.ZCOL]
    e = np.log(D["rv"] / D["F0"])
    old = WW.blocks
    WW.blocks = blocks
    try:
        r, Om, K = WW.oos(e, Z, T)
        bl = blocks(T)
        Vk = bl[-2][1]
        j = int(Vk[len(Vk) // 2])
        e2 = e.copy()
        e2[j] += 0.7
        r2, _, _ = WW.oos(e2, Z, T)
    finally:
        WW.blocks = old
    upto = np.flatnonzero(np.isin(Om, np.concatenate([v for _, v in bl[:-1]])))
    jj = int(np.flatnonzero(Om == j)[0])
    others = upto[upto != jj]
    return float(r2[jj] - r[jj] - 0.7), float(np.max(np.abs(r2[others] - r[others]))), K


def k_oos() -> list:
    _, De = worlds()[1]
    act = _act(De)
    bad, rows = [], []
    for a in (act[0], act[40], act[-1]):
        dj, do, K = _oos_prop(De, a, WW.blocks)
        rows.append((pd.Timestamp(De["d"][a]).date(), K, dj, do))
        bad += [] if abs(dj) <= TOL and do == 0.0 else ["%s: остатки не вне выборки (Δ_j − 0,7 = %.1e, прочие %.1e)" % (rows[-1][0], dj, do)]

    orig = WW.blocks
    leak = lambda T: [(np.concatenate([Tk, Vk]), Vk) for Tk, Vk in orig(T)]  # noqa: E731  (мутант № 99: блок оценки в обучении центра)
    dj, do, _ = _oos_prop(De, act[40], leak)
    caught = abs(dj) > 1e-6 or do > 1e-9
    print("oos: свойство вне выборки на 3 месяцах (дата, K, Δ_j − 0,7, max |Δ| прочих): %s; мутант «блок в обучении центра» нарушает: %s (Δ_j − 0,7 = %.3f, прочие %.1e)"
          % (rows, caught, dj, do))
    return bad + ([] if caught else ["проверка вне выборки слепа к мутанту № 99"])


def _corrupt(Ds: dict, i: int, rng) -> dict:
    ds = Ds["d"][i]
    C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
    ft, fd = Ds["tp"] > ds, Ds["d"] > ds
    C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
    C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
    for z in C["Z"].values():
        z[fd] += rng.normal(0, 2.0, z[fd].shape)
    return C


def k_pit() -> list:
    D, bad = frame(), []
    Ds = KS.with_rv(D, SY.eff(D, SY.PRE_PIT))
    vs = list(WW.VARS)
    base = {v: F(Ds, v) for v in vs}
    rng = np.random.default_rng(SY.PRE_PIT)
    pos, act = YA.month_starts(D["x"]["d"]), _act(D)
    pts = (act[10] + 5, act[40] + 3, act[70] + 9)
    for i in pts:
        C = _corrupt(Ds, i, rng)
        same = {v: F(C, v)[: i + 1].tobytes() == base[v][: i + 1].tobytes() for v in vs}
        bad += ["%s: порча после %s меняет F ≤ d*" % (v, pd.Timestamp(D["d"][i]).date()) for v, ok in same.items() if not ok]
        a = max(p for p in pos if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j_last, j_first = int(P[-1]), int(P[len(P) // 3])
        seen = {}
        for what, j in (("RV последней пары пула (Ω)", j_last), ("RV ранней пары пула (обучение центра)", j_first)):
            C2 = dict(Ds, rv=Ds["rv"].copy())
            C2["rv"][j] *= 50.0
            seen[what] = F(C2, "lb1")[a: i + 1].tobytes() != base["lb1"][a: i + 1].tobytes()
        print("pit: d* = %s — 5 рядов ≤ d* побитно при порче будущих RV, W9, z: %s; порча меняет LB1 месяца (ожидается True): %s"
              % (pd.Timestamp(D["d"][i]).date(), all(same.values()), seen))
        bad += ["проверка PIT слепа: «%s» не меняет LB1" % k for k, v in seen.items() if not v]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731
    for v in vs:
        try:
            F(Ds, v, mut)
            bad.append("%s: мутант «закрыто + 1» не отказан" % v)
        except SystemExit:
            pass
    print("pit: мутант пула «закрыто + 1» отказан сторожем у 5 рядов: %s" % (not any("закрыто" in b for b in bad)))
    old = WW.M.std

    def mut_std(Dx: dict) -> np.ndarray:       # мутант № 173: μ, sd стандартизации z по всем строкам кадра (включая будущие)
        Zx = Dx["Z"]["main"][:, WW.ZCOL]
        Zx = Zx[np.isfinite(Zx).all(1)]
        mu, sd = Zx.mean(0), Zx.std(0, ddof=1)
        f = lambda Z: np.hstack([np.ones((len(np.atleast_2d(Z)), 1)), np.clip((np.atleast_2d(Z) - mu) / sd, -M.ZCLIP, M.ZCLIP)])  # noqa: E731
        WW.M.std = lambda ZT, ZR: (f(ZT), f(ZR))
        try:
            return F(Dx, "lb1")
        finally:
            WW.M.std = old
    i = pts[1]
    C = _corrupt(Ds, i, np.random.default_rng(SY.PRE_PIT + 1))
    caught = mut_std(C)[: i + 1].tobytes() != mut_std(Ds)[: i + 1].tobytes()
    print("pit: мутант «стандартизация z по всем строкам» ловится порчей будущего (тот же мутант на чистом и испорченном кадре): %s" % caught)
    return bad + ([] if caught else ["проверка PIT слепа к стандартизации по всей выборке"])


def k_reg() -> list:
    p = OUTD / "REG.json"
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return ["REG.json не читается: %s" % e]
    got = [(x.get("id"), x.get("role", "main")) for x in r.get("rows", [])]
    want = [(WW.VARS[k]["id"], ROLES[WW.VARS[k]["id"]]) for k in WW.VARS]
    card = r.get("card_sha256") == sha(OUTD / "CARD.md")
    try:
        RW2.rows_roles(r, sha(p), "LB")
        parse = ""
    except SystemExit as e:
        parse = str(e)
    ok = r.get("team") == "LB" and got == want and card and not parse
    print("reg: команда %s; (id, роль) = %s; card_sha256 = sha CARD.md: %s; разбор регистратора волн: %s" % (r.get("team"), got, card, parse or "ok"))
    return [] if ok else ["REG.json: роли %s ≠ %s, card_sha256 ≠ CARD.md или отказ разбора (%s)" % (got, want, parse)]


def connected() -> bool:
    return "W15" in GU.WAVE_TEAMS and "LB" in tuple(GU.WAVE_TEAMS["W15"])


def k_scan() -> list:
    if not connected():
        return ["W15/LB нет в таблице волн — скан и допуск отложены (раздел I, инженер)"]
    b = GU.team_scan("LB")
    print("scan: w1_guard.team_scan(LB): %s" % (b or "пусто"))
    return b


CHECKS = dict(inputs=k_inputs, known=k_known, nest=k_nest, oos=k_oos, pit=k_pit, reg=k_reg, scan=k_scan)


def run_pre(names=None) -> dict:
    out = {}
    for k in names or CHECKS:
        b = CHECKS[k]()
        out[k] = b
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)), flush=True)
    return out


if __name__ == "__main__":       # запуск проверок — `wlb_chk --pre`; прямой запуск модуля — отказ с rc 2, а не молчаливый rc 0 (№ 187)
    print(__doc__)
    sys.exit(2)
