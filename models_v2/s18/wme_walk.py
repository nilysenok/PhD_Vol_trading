"""W12-ME, помесячный проход рядов W12-ME1 / W12-ME1a / W12-ME1u (карточка `docs/otchety/harj_struct/W12/ME/CARD.md` разд. 5–6). Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Протокол — как у S-RCK (`r_walk`): переоценка в первый торговый день месяца D (106 месяцев); пул P — закрытые пары t⁺ ≤ D по возрастанию t⁺ (сторож: пара t⁺ > D — отказ);
включение при |P| ≥ 630 (75 месяцев с 2020-08-03, 1549 дат), до него F = S-RCK копией; блоки V₃ = последние 126 пар P, V₂, V₁ — предыдущие по 126, T_b — пары P раньше V_b;
потеря обучения — обычная QLIKE итога F (выпущенные π, β S-RCK заморожены) + λ‖θ‖²; G_{λ,b} = mean_{V_b}[ℓ(Y, F(θ̂_{λ,b})) − ℓ(Y, F_RCK)];
ME1, ME1a — правило R: λ допускается при G < 0 в ≥ 2 из 3 блоков, ничья — больший λ, нет допущенных — θ = 0 (F = S-RCK); ME1u — λ* = argmin среднего G по блокам (ничья — больший λ), без варианта θ = 0;
финальная подгонка на P; прогноз месяца — геометрический ансамбль K = 3 стартов (`wme_model.fit`); стандартизация входов ME1u — по обучающим парам. Сбой оптимизации (нефинитный θ) — θ = 0 на месяц (флаг `fail`).
Сетка λ: ME1, ME1a — (1e-1, 1e-2, 1e-3) как у R; ME1u — (1e-3, 1e-4, 1e-5) (масштаб штрафа сети, CARD разд. 4.3); колонки w_l*, G_l*_b* — позиции сетки варианта.
Публичное API: `VARS` (вариант → id), `OUT`, `LAMS` (вариант → сетка), `VAL`, `NB`, `MIN_POOL`, `MIN_W`; `months(I)`; `pool(I, a)`; `blocks(P)`; `decide(G, var)`; `fit_month(I, Y, P, days, var, view=None)`; `walk(I, Y, var, positions=None)`;
`assemble(I, Y, var, parts) -> DataFrame` (d, t_plus, rv, F, F_rck, dlnF, dlnC, dh, active, theta0, refit, max_tplus_train, origin, lam, w_*, G_*, n_train, ens_sd, fail, параметры);
`run(var)` — только после регистрации (`w1_reg.require("ME", id)` первой строкой), отказ при существующем выходе; `check()` — только чтение.
Запуск: python3 -W ignore -m models_v2.s18.wme_walk --run me1|me1a|me1u | --check"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import hashlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wme_data as MD  # noqa: E402
from models_v2.s18 import wme_model as M  # noqa: E402

VARS = {"me1": ("W12-ME1", "ME1"), "me1a": ("W12-ME1a", "ME1a"), "me1u": ("W12-ME1u", "ME1u")}
OUT = MD.ROOT / "data/regen/harj_struct/W12/ME"        # = wme_data.OUT (литерал — для статического скана путей записи)
assert OUT == MD.OUT
VAL, NB, MIN_POOL, MIN_W = 126, 3, 630, 2
LAMS = {"ME1": (1e-1, 1e-2, 1e-3), "ME1a": (1e-1, 1e-2, 1e-3), "ME1u": (1e-3, 1e-4, 1e-5)}     # ME1u: масштаб ‖W‖² ≈ 8 при старте (CARD разд. 4.3)
LK = ("l1", "l2", "l3")         # позиции сетки варианта (значения — LAMS[var])
PRE_NULL = 74000          # seed разработки для `--check` до записи рядов (SEEDS.md)


def code_sha() -> str:
    h = hashlib.sha256()
    for n in ("wme_data", "wme_model", "wme_walk"):
        h.update((Path(__file__).parent / (n + ".py")).read_bytes())
    return h.hexdigest()


def months(I) -> list:
    pos = YA.month_starts(pd.DatetimeIndex(I.d))
    return list(zip(pos, pos[1:] + [len(I.d)]))


def pool(I, a: int) -> np.ndarray:
    D = I.d[a]
    P = YA.closed_pool(I.tp, I.d, D)
    P = P[np.argsort(I.tp[P], kind="stable")]
    if (I.tp[P] > D).any():
        raise SystemExit("пул месяца %s содержит пару с t⁺ > D — отказ" % str(D)[:10])
    return P


def blocks(P) -> list:
    P = np.asarray(P)
    return [(P[: len(P) - VAL * (NB - b)], P[len(P) - VAL * (NB - b): len(P) - VAL * (NB - b - 1)]) for b in range(NB)]


def decide(G: dict, var: str) -> tuple:
    """G: λ → [G по блокам]. -> (λ*, w); λ* = 0.0 — θ = 0 (только ME1, ME1a)."""
    lams = LAMS[var]
    w = {lam: int(sum(g < 0 for g in G[lam])) for lam in lams}
    if var == "ME1u":
        m = {lam: float(np.mean(G[lam])) for lam in lams}
        return min(lams, key=lambda lam: (m[lam], -lam)), w
    ok = [lam for lam in lams if w[lam] >= MIN_W]
    return (max(l for l in ok if w[l] == max(w[k] for k in ok)) if ok else 0.0), w


def _view(I, Y, sel, fitsel, var: str):
    return M.View(I, Y, sel, M.stats_of(I, fitsel) if var == "ME1u" else None)


def _ell(Y, lnF) -> float:
    return float(np.mean(Y * np.exp(-lnF) + lnF - np.log(Y) - 1.0))


def fit_month(I, Y, P, days, var: str, view=None) -> dict:
    """Месяц переоценки D = I.d[days[0]]: пул P (сторож t⁺ ≤ D — и здесь, не только в `pool`), выбор λ по блокам, финальный ансамбль. `view` — подмена построителя вида (только мутанты `wme_chk`)."""
    view = view or _view
    nan, P, days = float("nan"), np.asarray(P), np.asarray(days)
    if len(P) and (I.tp[P] > I.d[days[0]]).any():
        raise SystemExit("пул месяца %s содержит пару с t⁺ > D — отказ" % str(I.d[days[0]])[:10])
    out = dict(active=False, theta0=True, fail=False, lam=nan, w=(nan,) * 3, G=np.full((3, NB), nan), n_train=len(P), max_tp=I.tp[P].max() if len(P) else np.datetime64("NaT"),
               lnF=I.lnf_rck[days].copy(), dlnC=np.zeros(len(days)), dh=np.zeros(len(days)), ens_sd=np.zeros(len(days)), theta=M.zeros(var), thetas=[], fits=[])
    if len(P) < MIN_POOL:
        return out
    lams = LAMS[var]
    G = {lam: [] for lam in lams}
    for T, Vb in blocks(P):
        VT, VV = view(I, Y, T, T, var), view(I, Y, Vb, T, var)
        base = _ell(Y[Vb], I.lnf_rck[Vb])
        for lam in lams:
            G[lam].append(_ell(Y[Vb], M.predict(M.fit(VT, var, lam), VV, var)[0]) - base)
    lam, w = decide(G, var)
    out.update(active=True, lam=lam, w=tuple(w[k] for k in lams))
    for i, k in enumerate(lams):
        out["G"][i] = G[k]
    if lam == 0.0:
        return out
    fits = M.fit(view(I, Y, P, P, var), var, lam)
    if not all(f["ok"] for f in fits):
        out["fail"] = True
        return out
    VD = view(I, Y, days, P, var)
    lnF, sd = M.predict(fits, VD, var)
    out.update(theta0=False, lnF=lnF, ens_sd=sd, theta=np.mean([f["theta"] for f in fits], axis=0), thetas=[f["theta"] for f in fits], fits=[{k: f[k] for k in ("fun", "nit", "gnorm")} for f in fits],
               dlnC=np.mean([M.lnc_dev(torch.as_tensor(f["theta"]), VD, var).detach().numpy() for f in fits], axis=0),
               dh=np.mean([M.dh(torch.as_tensor(f["theta"]), VD, var).detach().numpy() for f in fits], axis=0))
    return out


def walk(I, Y, var: str, positions=None, verbose: bool = False) -> list:
    Y = np.asarray(Y, float)
    out = []
    for a, b in months(I):
        if positions is not None and a not in positions:
            continue
        t0 = time.time()
        r = fit_month(I, Y, pool(I, a), np.arange(a, b), var)
        if verbose:
            print("%s %s: пар %d, λ* %s, %.1f с" % (var, str(I.d[a])[:10], r["n_train"], r["lam"], time.time() - t0), flush=True)
        out.append((a, b, r))
    return out


def assemble(I, Y, var: str, parts: list) -> pd.DataFrame:
    n = len(I.d)
    c = dict(lnF=I.lnf_rck.copy(), dlnC=np.zeros(n), dh=np.zeros(n), ens_sd=np.zeros(n), active=np.zeros(n, bool), theta0=np.ones(n, bool), fail=np.zeros(n, bool),
             lam=np.full(n, np.nan), n_train=np.zeros(n, int), refit=np.full(n, np.datetime64("NaT"), "datetime64[ns]"), max_tp=np.full(n, np.datetime64("NaT"), "datetime64[ns]"))
    w, G, th = np.full((n, 3), np.nan), np.full((n, 9), np.nan), np.zeros((n, M.NP_U if var == "ME1u" else M.NP))
    for a, b, r in parts:
        c["lnF"][a:b], c["dlnC"][a:b], c["dh"][a:b], c["ens_sd"][a:b] = r["lnF"], r["dlnC"], r["dh"], r["ens_sd"]
        c["active"][a:b], c["theta0"][a:b], c["fail"][a:b], c["lam"][a:b], c["n_train"][a:b] = r["active"], r["theta0"], r["fail"], r["lam"], r["n_train"]
        c["refit"][a:b], c["max_tp"][a:b], w[a:b], G[a:b], th[a:b] = I.d[a], r["max_tp"], np.asarray(r["w"], float), r["G"].ravel(), r["theta"]
    F = np.where(c["theta0"], I.F0, np.exp(c["lnF"]))
    df = pd.DataFrame(dict(d=I.d, t_plus=I.tp, rv=np.asarray(Y, float), F=F, F_rck=I.F0, dlnF=np.log(F) - I.lnf_rck, dlnC=c["dlnC"], dh=c["dh"], ens_sd=c["ens_sd"],
                           active=c["active"], theta0=c["theta0"], fail=c["fail"], refit=c["refit"], max_tplus_train=c["max_tp"],
                           origin=pd.DatetimeIndex(I.d) + pd.Timedelta(hours=18, minutes=40), lam=c["lam"], n_train=c["n_train"]))
    for i, k in enumerate(LK):
        df["w_" + k] = w[:, i]
        for b in range(NB):
            df["G_%s_b%d" % (k, b + 1)] = G[:, i * NB + b]
    if var != "ME1u":
        df = pd.concat([df, pd.DataFrame(th, columns=M.names(var))], axis=1)
    else:
        df["theta_norm"] = np.sqrt((th ** 2).sum(1))
    df["code_sha256"] = code_sha()
    return df


def run(var: str) -> pd.DataFrame:
    REG.require("ME", VARS[var][0] if var in VARS else "?")     # реестр до прогона — до чтения данных
    vid, arch = VARS[var]
    f = OUT / (vid + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    I, Y = MD.load(), MD.target()
    df = assemble(I, Y, arch, walk(I, Y, arch, verbose=True))
    if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
        raise SystemExit("прогноз не конечен или ≤ 0 — запись отказана")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "_part").mkdir(exist_ok=True)
    tmp = OUT / "_part" / (vid + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)
    print("%s: записан %s; активных месяцев %d, месяцев θ = 0 при включении %d, сбоев %d" % (vid, f.name, int(df.groupby("refit")["active"].first().sum()),
                                                                                       int((df.groupby("refit")["active"].first() & df.groupby("refit")["theta0"].first()).sum()), int(df["fail"].sum())))
    return df


def check() -> list:
    """Только чтение. Ряды записаны — повторный проход побитно равен записанному; нет — нулевой мир (seed PRE_NULL, реальная RV не читается): θ = 0 ⇒ F = S-RCK, F конечен."""
    bad = []
    saved = {v: OUT / (VARS[v][0] + ".parquet") for v in VARS}
    if not all(p.exists() for p in saved.values()):
        from models_v2.s18 import wk_syn as KS
        I = MD.load()
        Y = KS.null({"F0": I.F0}, PRE_NULL)
        print("check: ряды W12-ME не записаны — нулевой мир seed %d; реальная RV не читается" % PRE_NULL)
        for v, (vid, arch) in VARS.items():
            df = assemble(I, Y, arch, walk(I, Y, arch))
            z = df["theta0"].to_numpy()
            ok = bool(np.isfinite(df["F"]).all() and (df["F"] > 0).all() and (df["F"].to_numpy()[z] == I.F0[z]).all())
            bad += [] if ok else ["%s: F не конечен или строки θ = 0 ≠ S-RCK" % vid]
            print("check %s: активных месяцев %d, θ = 0 при включении %d; ок %s" % (vid, int(df.groupby("refit")["active"].first().sum()), int((df.groupby("refit")["active"].first() & df.groupby("refit")["theta0"].first()).sum()), ok))
        return bad
    I, Y = MD.load(), MD.target()

    def same_col(a: pd.Series, b: pd.Series) -> bool:
        """Числовые, логические и датовые колонки — побитно (dtype и байты); object/строковые (`code_sha256`) — поэлементным равенством значений: байты object-массива — указатели."""
        x, y = a.to_numpy(), b.to_numpy()
        if x.dtype.kind in "biufcmM" or y.dtype.kind in "biufcmM":
            return x.dtype == y.dtype and x.tobytes() == y.tobytes()
        return len(x) == len(y) and all(type(p) is type(q) and p == q for p, q in zip(x, y))
    for v, f in saved.items():
        again, old = assemble(I, Y, VARS[v][1], walk(I, Y, VARS[v][1])), pd.read_parquet(f)
        same = list(old.columns) == list(again.columns) and all(same_col(old[k], again[k]) for k in again.columns)
        bad += [] if same else ["%s: записанный ряд ≠ повторный проход побитно" % VARS[v][0]]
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
