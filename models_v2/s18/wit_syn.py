"""W14-IT, синтетические миры допуска (карточка `docs/otchety/harj_struct/IT/CARD.md` разд. 6, 8; seeds — `IT/SEEDS.md`). Статус: DEVELOPMENT.
Генератор, миры, контроль, оракулы, меры — `wgt_syn` без правки (`make`, `ctrl`, `pi_star`, `_e`, `_q`, `PURE`, `SWITCH`); отличие — проход `wit_core.pass_`.
API:
- `repeat(inp, k, world, seed, step="it")`: как `wgt_syn.repeat`; step="gt" — проверочная ветка (ключ прогноза "gt", все поля побитно = `wgt_syn.repeat`, гейт P10); step="it" — ключ "it".
  `ITSolverError` не обрывает допуск: повтор помечается `finite = False`, `error = {d, j, msg}` (провал A-F с датой), e/q/c по IT — NaN.
  Дополнительные поля IT: `mult` (среднее |u* − u_q|/|u_GT − u_q| по парам с u_GT ≠ u_q), `it_med`, `it_max` (итерации решателя), `n_qpi` (пар с q ≠ π_j).
- `summarize(reps, key)`: обёртка над `wgt_syn.summarize` — "it" ↔ "gt" переименовывается без пересчёта; выход `share_it`."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import wgt_core as K
from models_v2.s18 import wgt_syn as S
from models_v2.s18 import wit_core as T

make, ctrl, pi_star, PURE, SWITCH = S.make, S.ctrl, S.pi_star, S.PURE, S.SWITCH


def repeat(inp: dict, k: int, world: str, seed: int, step: str = "it") -> dict:
    m = make(world, inp, k, seed)
    Y, Bt, Ct, Fs, s = m["Y"], m["Bt"], m["Ct"], m["Fstar"], inp["s"]
    c = ctrl(Y, Bt, Ct, s, inp["d"], inp["tp"], inp["gap"])
    iss = lambda pi: K.issue(Bt, Ct, pi, c["kappa"], c["on"])[1]
    ps = pi_star(world, s)
    V = {"half": iss(np.full(len(Y), 0.5)), "or": iss(ps), "ctrl": c["F"]}
    V.update({"p%d%d" % ab: iss(np.where(np.asarray(s) == 0, float(ab[0]), float(ab[1]))) for ab in PURE})
    key = step
    out = dict(seed=seed, world=world, k=k, finite=True, pi_lo=1.0, pi_hi=0.0, big=0.0)
    try:
        o = T.pass_(Y, Bt, Ct, s, inp["d"], inp["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"], step)
    except T.ITSolverError as ex:
        out.update(finite=False, error=dict(d=str(ex.d)[:10], j=ex.j, msg=str(ex)))
        o = None
    if o is not None:
        V[key] = o["F"]
        ok = bool(np.isfinite(o["F"]).all() and (o["F"] > 0).all() and np.isfinite(o["pi0"]).all() and np.isfinite(o["pi1"]).all())
        lo, hi = float(min(o["pi0"].min(), o["pi1"].min())), float(max(o["pi0"].max(), o["pi1"].max()))
        out.update(finite=ok and lo >= 0.005 - 1e-12 and hi <= 0.995 + 1e-12, pi_lo=lo, pi_hi=hi, big=float(o["nbig"].sum() / len(Y)), n_diff=int((o["pi"] != c["pi"]).sum()),
                   dpi=float(np.mean(np.abs(o["pi"] - ps))), dpi_ctrl=float(np.mean(np.abs(c["pi"] - ps))))
        if step == "it":
            pr = o["n_it"] >= 0
            den = np.abs(o["u_gt"] - o["u_q"])
            nz = pr & (den > 0)
            out.update(finite=bool(out["finite"] and np.isfinite(o["u_star"][pr]).all()), mult=float(np.mean(np.abs(o["u_star"] - o["u_q"])[nz] / den[nz])) if nz.any() else float("nan"),
                       it_med=float(np.median(o["n_it"][pr])), it_max=int(o["n_it"].max()), n_qpi=int((~o["q_eq_pi"][pr]).sum()))
    nan = float("nan")
    if world == "c":
        out["eh"] = {n: (S._e(Fs[:SWITCH], F[:SWITCH]), S._e(Fs[SWITCH:], F[SWITCH:])) for n, F in V.items()}
        if o is None:
            out["eh"][key] = (nan, nan)
    out["e"] = {n: S._e(Fs, F) for n, F in V.items()}
    out["q"] = {n: S._q(Y, F) for n, F in V.items()}
    if o is None:
        out["e"][key], out["q"][key] = nan, nan
    out["q_or"] = float(np.mean(S.qlike(m["Z"], np.ones(len(Y)))))
    out["c"] = 100.0 * (out["q"][key] / out["q"]["ctrl"] - 1.0)
    return out


def summarize(reps: list, key: str = "e") -> dict:
    ren = lambda r: {n: ({"gt" if a == "it" else a: b for a, b in r[n].items()} if n in ("e", "q") else r[n]) for n in r}
    out = S.summarize([ren(r) for r in reps], key)
    out["mean"] = {("it" if a == "gt" else a): b for a, b in out["mean"].items()}
    if "share_gt" in out:
        out["share_it"] = out.pop("share_gt")
    return out
