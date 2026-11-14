"""S-AC, лист AC-OR (Ж-271 п. 4; `S_AC_SPEC.md` разд. 5.3–5.6): оракул лучшей календарной памяти θ_T^or и предпроверка доступного преимущества.
Статус: DEVELOPMENT. Только настроечный набор [20261114, 271, 1, r], r = 0…15; проверочный не вызывается. Мера — `ac_world.e_of` (r − ln r − 1; отступление AC-CORE от `r_loss.ell`, расхождение 1e-17).
Правило (разд. 5.4, DECL.md п. 4): θ_A — L-BFGS-B по потере замороженного уровня А; Нелдер — Мид по ē_Б из θ_A (шаг 0,1, maxfev 120); θ_T^or — минимум ē_Б из {θ_A, θ_NM, θ*, 0};
локальная проверка ±0,05 (снижение ≤ 1 % ḡ_full, иначе второй НМ maxfev 240 из лучшей соседней точки; снова нет — «не сошёлся»). Предпроверка: ḡ_full > 0 и нижняя 90 % (t = 1,753) > 0.
Публичное API: `theta_or(task)` (= `one`), `precheck(g)`, `orchestrate(runner)`, `write()`; CLI: `--write | --check | --check-pre` (проверки только читают; разбор — `ac_or_chk`)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
from models_v2.s18 import amd_guard as G

G.install()     # первой строкой входа, до любого чтения parquet

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from models_v2.s18 import ac_world as AC
from models_v2.s18 import al_world as AL
from models_v2.s18 import cm_model as CM

ROOT, N, OR_DIR = AC.ROOT, AC.N, AC.TUNE_DIR
NREP, STEP, LOC, DROP, NM1, NM2, T95 = 16, 0.1, 0.05, 0.01, 120, 240, 1.753
ROLES, LADDER = ("mem", "int", "rob"), {"mem": (0.25, 0.5, 0.75), "int": (1.5, 2.0)}
BASE = {r: AC.SCEN[r] for r in ROLES}
GAM = {"mem": 0.9, "int": 0.5, "rob": 0.5}


def defs(role: str, k=None) -> tuple:
    """(имя, θ*, шум) сценария роли; замена (разд. 5.3): θ_c1 = θ_p1 = k; S-rob′ идёт за S-int′."""
    if k is None:
        return (role, tuple(BASE[role][0]), BASE[role][1])
    return ("%s_k%g" % (role, k), (GAM[role], GAM[role], 0.0, 0.0, float(k), float(k)), BASE[role][1])


def precheck(g) -> dict:
    g = np.asarray(g, float)
    m, sd = float(g.mean()), float(g.std(ddof=1))
    lo = m - T95 * sd / float(np.sqrt(len(g)))
    return dict(mean=m, sd=sd, lo=lo, ok=bool(m > 0 and lo > 0))


def _clip(x) -> np.ndarray:
    return np.array([min(max(float(v), lo), hi) for v, (lo, hi) in zip(x, CM.bounds("CK"))])


def _c_of(th) -> np.ndarray:
    return AL.window()[0]["C"].to_numpy(float) * np.exp(AL.lnM("AMT", th))


def e_b(W: list, th) -> list:
    """e уровня Б: слои над cfg8·𝓜_AMT(θ) по Y повтора против F* повтора (g_full,r = e(F_or,AMT,r), т. к. e(F_or,AM) = 0)."""
    c = _c_of(th)
    return [AC.e_of(w["F"], AC.layers_of(w["Y"], c)["F"].to_numpy(float)) for w in W]


def _fixed(g: dict, name: str, r: int) -> bool:
    z = AC.z_of("tune", r, AC.SCEN[name][1])
    return bool((g["Y"] == g["F"] * z).all() and (AC.layers_of(g["Y"], AC.c_star(name))["F"].to_numpy(float) == g["F"]).all())


def world(name: str, r: int) -> dict:
    """Повтор настроечного набора: кэш `AC/tune/<scen>_r<r>.npz` (ключ — хвост «сценарий|сид|r»; побитная неподвижная точка проверяется всегда) либо генерация."""
    f = OR_DIR / ("%s_r%d.npz" % (name, r))
    if f.exists():
        d = np.load(f, allow_pickle=False)
        if str(d["key"]).split("|", 1)[1] == "%s|%s|%s" % (name, AC.SEEDS["tune"], r):
            g = dict(F=d["F"], Y=d["Y"], z=d["z"], pi=d["pi"], beta=d["beta"], refit=d["refit"], iters=int(d["iters"]))
            if _fixed(g, name, r):
                return g
    g = AC.world_rep(name, "tune", r)
    if not _fixed(g, name, r):
        raise SystemExit("ac_or: мир %s r=%d не неподвижная точка рабочих слоёв" % (name, r))
    return g


def theta_a(W: list, th_star) -> np.ndarray:
    """θ_A = argmin среднего по повторам ℓ(F*, F_A,AMT(θ)) (замороженные π*, β*); L-BFGS-B, границы CM, старты — 5 стартов CM, θ*, 0."""
    V = AL.world()["cs"]["AMT"].view(np.arange(N))
    lnb, lnc8, m = (torch.as_tensor(a) for a in (AC._lnb(), np.log(AL.window()[0]["C"].to_numpy(float)), AL.world()["act"]))
    fr = [(torch.as_tensor(lv.pi), torch.as_tensor(lv.bg), torch.as_tensor(np.log(w["F"]))) for w in W for lv in (AC.level_frozen(w),)]

    def fun(x):
        v = torch.as_tensor(x).clone().requires_grad_(True)
        lnc = lnc8 + torch.log(CM.forward(v, V, "CK")["M"])
        tot = 0.0
        for pi, bg, lfs in fr:
            u = lfs - ((1 - pi) * lnb + pi * lnc + bg)
            tot = tot + (torch.exp(u) - u - 1)[m].mean()
        tot = tot / len(fr)
        tot.backward()
        return float(tot), v.grad.numpy().astype(float)
    starts = [CM._x0("CK", sd) for sd in CM.SEEDS] + [np.asarray(th_star, float), np.zeros(6)]
    runs = [minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=CM.bounds("CK"), options=dict(maxiter=500, ftol=1e-12)) for x0 in starts]
    return runs[int(np.argmin([q.fun for q in runs]))].x


def nelder(W: list, x0, maxfev: int) -> tuple:
    """Нелдер — Мид по ē_Б: начальный шаг 0,1 по координате (внутрь границ), xatol 1e-3, fatol 1e-7; точки вне границ обрезаются."""
    x0, n = np.asarray(x0, float), [0]
    rows = [x0] + [(_clip(x0 + STEP * np.eye(6)[i]) if _clip(x0 + STEP * np.eye(6)[i])[i] != x0[i] else _clip(x0 - STEP * np.eye(6)[i])) for i in range(6)]

    def obj(x):
        n[0] += 1
        return float(np.mean(e_b(W, _clip(x))))
    r = minimize(obj, x0, method="Nelder-Mead", options=dict(maxfev=maxfev, xatol=1e-3, fatol=1e-7, initial_simplex=np.vstack(rows)))
    return _clip(r.x), n[0]


def _check_min(W: list, cand: dict, eb: dict) -> tuple:
    """Выбор θ_T^or и локальная проверка ±0,05 (порядок значений: координата, знак + затем −)."""
    sel = min(eb, key=lambda k: float(np.mean(eb[k])))
    loc = [float(np.mean(e_b(W, _clip(cand[sel] + s * LOC * np.eye(6)[i])))) for i in range(6) for s in (1.0, -1.0)]
    return sel, loc, max(0.0, float(np.mean(eb[sel])) - min(loc))


def _src_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def _okey(name: str, th, kind: str) -> str:
    return "%s|%s|%s|%s|%s" % (_src_sha(), name, list(map(float, th)), kind, AC.SEEDS["tune"])


def theta_or(task: tuple) -> dict:
    """Один сценарий: θ_A, θ_NM, θ_T^or, g_full,r; результат сохраняется `AC/tune/or_<name>.npz` (повторный запуск с тем же кодом читает его)."""
    name, th, kind = task
    AC.SCEN[name] = (tuple(th), kind)
    f, key = OR_DIR / ("or_%s.npz" % name), _okey(name, th, kind)
    if f.exists() and str(np.load(f, allow_pickle=False)["key"]) == key:
        return load_or(name)
    t0, W = time.time(), [world(name, r) for r in range(NREP)]
    ta = theta_a(W, th)
    ea = [AC.e_of(w["F"], AC.f_a(w, _c_of(ta))) for w in W]
    tnm, n1 = nelder(W, ta, NM1)
    cand = {"theta_A": ta, "theta_NM": tnm, "theta_star": np.asarray(th, float), "zero": np.zeros(6)}
    eb, n2 = {k: e_b(W, v) for k, v in cand.items()}, 0
    sel, loc, drop = _check_min(W, cand, eb)
    if drop > DROP * float(np.mean(eb[sel])):
        i = int(np.argmin(loc))
        pt = _clip(cand[sel] + (1.0 if i % 2 == 0 else -1.0) * LOC * np.eye(6)[i // 2])
        cand["theta_NM2"], n2 = nelder(W, pt, NM2)
        eb["theta_NM2"] = e_b(W, cand["theta_NM2"])
        sel, loc, drop = _check_min(W, cand, eb)
    g = np.asarray(eb[sel])
    o = dict(name=name, key=key, noise=kind, th_star=np.asarray(th, float), cand_names=np.array(list(cand)), cand_th=np.vstack(list(cand.values())),
             eb=np.array([eb[k] for k in cand]), sel=sel, theta_or=cand[sel], g=g, loc=np.array(loc), drop=drop, converged=bool(drop <= DROP * g.mean()),
             nfev=np.array([n1, n2]), ea_A=np.array(ea), bad_calls=len([c for c in AC.CALLS if c[0] != "tune"]), leaked=len(G.leaked()), wall=time.time() - t0)
    OR_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(f, **o)
    return load_or(name)


def load_or(name: str) -> dict:
    d = np.load(OR_DIR / ("or_%s.npz" % name), allow_pickle=False)
    o = {k: d[k] for k in d.files}
    for k in ("name", "key", "noise", "sel"):
        o[k] = str(o[k])
    o["converged"], o["cand_names"] = bool(o["converged"]), [str(s) for s in o["cand_names"]]
    return o


def good(o: dict) -> bool:
    return bool(o["converged"] and precheck(o["g"])["ok"])


def orchestrate(runner) -> dict:
    """Разд. 5.3: все три сценария; провал положительного → наименьшее k из лестницы с пройденной предпроверкой; S-rob′ — вслед за S-int′.
    runner(list[(имя, θ*, шум)]) -> {имя: результат}. Итог: res (все посчитанные), att (попытки по ролям), fin (роль → имя итогового), verdict."""
    res = dict(runner([defs(r) for r in ROLES]))
    att, fin, ks = {r: [r] for r in ROLES}, {}, {}
    for role in ("mem", "int"):
        for k in (None,) + LADDER[role]:
            d = defs(role, k)
            if k is not None:
                res.update(runner([d]))
                att[role].append(d[0])
            if good(res[d[0]]):
                fin[role], ks[role] = d[0], k
                break
    if "int" in fin:
        d = defs("rob", ks["int"])
        if ks["int"] is not None:
            res.update(runner([d]))
            att["rob"].append(d[0])
        fin["rob"], ks["rob"] = d[0], ks["int"]
    return dict(res=res, att=att, fin=fin, ks=ks, verdict="годен" if "mem" in fin and "int" in fin else "AC-DEC-0п")


def main(argv=None) -> int:
    from models_v2.s18 import ac_or_chk as K, ac_or_x as X
    a = list(sys.argv[1:] if argv is None else argv)
    return (X.main if a in (["--weak"], ["--check-iso"]) else K.main)(a)


if __name__ == "__main__":
    raise SystemExit(main())
