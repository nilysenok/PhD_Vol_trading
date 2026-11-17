"""W11-Z, проверки тестировщика: общее. `a_*(zw)` берут модуль `zw` (честный `wz_walk` или мутантная копия в tmp_path) и падают AssertionError / SystemExit.
Только синтетика: реальные календарь, F_A (W1-A1), S-RCK, состояние K; поле rv заменено NaN (`wz_walk.syn_frame`), RV_syn = F_A·e^ε. QLIKE на реальной RV не считается.
Seeds тестировщика (объявлены в `W11/Z/GATES_TEST.md`; вне SEEDS.md, вне 59000…59999): 72900 нуль, 72901 перераспределение, 72902 PIT, 72903 масштаб,
72910…72919 малые нулевые прогоны, 72920…72922 миры условий, 72930…72934 замок и `run`.
Независимая запись месяца (`my_month`, `solve`): свой пул (t⁺ ≤ D), z̃, X, цель — QLIKE конечного нормированного прогноза по формуле блока, свой BFGS с разностным градиентом;
не использует `ws_model`, `wq_model`, `wk_model`, `wp_walk`, `r_loss`."""
from __future__ import annotations

import importlib.util

import numpy as np
from scipy.optimize import minimize

from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import ws_syn as SS
from models_v2.s18 import wz_walk as ZW

CAUGHT = (AssertionError, SystemExit)
ROOT = WKD.ROOT
SEEDS = dict(null=72900, red=72901, scale=72903)
SEED_PIT = 72902
GEN = dict(null=KS.null, red=SS.redist, scale=KS.scale)
LAM1 = np.r_[np.full(3, 0.25), np.full(3, 0.5)]
_C: dict = {}


def D0() -> dict:
    if "D" not in _C:
        _C["D"] = ZW.syn_frame()
    return _C["D"]


def world(kind: str) -> dict:
    if kind not in _C:
        _C[kind] = KS.with_rv(D0(), GEN[kind](D0(), SEEDS[kind]))
    return _C[kind]


def mutant(tmp_path, mod: str, pairs, tag: str = "m"):
    """Копия `models_v2/s18/<mod>.py` с заменами (old, new); отсутствие old — ошибка теста (RuntimeError), не «поймано»."""
    src = (ROOT / "models_v2/s18" / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in src:
            raise RuntimeError("якорь мутанта не найден: %r" % old)
        src = src.replace(old, new)
    f = tmp_path / (mod + "_" + tag + ".py")
    f.write_text(src, encoding="utf-8")
    sp = importlib.util.spec_from_file_location("mut_%s_%s_%d" % (mod, tag, len(_C)), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def build_zw(tmp_path, zpairs=(), spairs=(), mpairs=()):
    """Мутантная копия `wz_walk`; `spairs` — копия `ws_walk` (подключается как `zw.SW`), `mpairs` — копия `ws_model` (как `SW.SM`)."""
    zw = mutant(tmp_path, "wz_walk", list(zpairs), "z")
    if spairs or mpairs:
        sw = mutant(tmp_path, "ws_walk", list(spairs), "s")
        if mpairs:
            sw.SM = mutant(tmp_path, "ws_model", list(mpairs), "m")
        zw.SW = sw
    return zw


def months(d) -> list:
    ym = d.astype("datetime64[M]")
    st = [0] + [i for i in range(1, len(d)) if ym[i] != ym[i - 1]]
    return list(zip(st, st[1:] + [len(d)]))


def lme(h):
    c = float(np.max(h))
    return c + float(np.log(np.mean(np.exp(h - c))))


def my_month(Ds, key, a, b):
    """Пул t⁺ ≤ D; маска — `masks[key]`; T — пул без маски (≥ 630 пар в пуле), R — строки месяца вне маски; z̃ = clip((z − μ_T)/sd_T, ±4) (ddof 1); X₁ = [z̃, z̃²/s], s = sd_T(z̃²) (ddof 1)."""
    P = np.flatnonzero(Ds["tp"] <= Ds["d"][a])
    if len(P) < 630:
        return None
    Z, mk = Ds["Z"][key], Ds["masks"][key]
    T = P[~mk[P]]
    R = np.arange(a, b)[~mk[a:b]]
    mu, sd = Z[T].mean(0), Z[T].std(0, ddof=1)
    zt, zr = np.clip((Z[T] - mu) / sd, -4.0, 4.0), np.clip((Z[R] - mu) / sd, -4.0, 4.0)
    s = (zt ** 2).std(0, ddof=1)
    return dict(T=T, R=R, X1T=np.hstack([zt, zt ** 2 / s]), X1R=np.hstack([zr, zr ** 2 / s]), n_pool=len(P))


def my_J(b, X1, U, lam1=LAM1):
    """mean_T QLIKE(RV, F_θ) + Σ λ β² − mean ln U − 1 слагаемое сокращено: r = RV/F_θ = U e^{−l}, QLIKE = r − ln r − 1 (блок Ж-290: цель на конечном нормированном прогнозе)."""
    h = X1 @ b
    r = U * np.exp(-(h - lme(h)))
    return float(np.mean(r - np.log(r) - 1.0) + lam1 @ (b * b))


def my_q1(X1, U, lam1=LAM1):
    """Q1: argmin mean[U e^{−θ₀−X₁θ} + θ₀ + X₁θ] + Σ λ θ² (θ₀ без штрафа), свой BFGS."""
    X = np.hstack([np.ones((len(U), 1)), X1])
    f = lambda t: float(np.mean(U * np.exp(-(X @ t)) + X @ t) + np.r_[0.0, lam1] @ (t * t))  # noqa: E731
    t0 = np.r_[np.log(np.mean(U)), np.zeros(X1.shape[1])]
    t = minimize(f, t0, method="BFGS", options=dict(gtol=1e-10)).x
    return minimize(f, t, method="BFGS", options=dict(gtol=1e-10)).x[1:]


def _bfgs(X1, U, b0):
    f = lambda b: my_J(b, X1, U)  # noqa: E731
    b = minimize(f, b0, method="BFGS", options=dict(gtol=1e-10)).x
    return minimize(f, b, method="BFGS", options=dict(gtol=1e-10)).x


def solve(m, Ds):
    """Старты — Q1 над F_A (того же месяца), 0; выбор — минимум цели, ничья (≤ 1e-10 при разностном градиенте) — первый старт; затем ln A_R по формуле."""
    T, U = m["T"], Ds["rv"][m["T"]] / Ds["F0"][m["T"]]
    with np.errstate(all="ignore"):
        q1 = my_q1(m["X1T"], U)
        sols = [_bfgs(m["X1T"], U, b0) for b0 in (q1, np.zeros(6))]
    Js = [my_J(b, m["X1T"], U) for b in sols]
    best = 0 if Js[0] <= Js[1] + 1e-10 else 1
    b = sols[best]
    hT, hR = m["X1T"] @ b, m["X1R"] @ b
    return dict(m, U=U, q1=q1, beta=b, J=Js[best], Js=Js, best=best, hT=hT, lnAR=np.clip(hR, hT.min(), hT.max()) - lme(hT), nclip=int(np.sum((hR < hT.min()) | (hR > hT.max()))))


def ref(kind: str, key: str = "main") -> dict:
    k = ("ref", kind, key)
    if k not in _C:
        Ds = world(kind)
        _C[k] = {a: solve(m, Ds) for a, b in months(Ds["d"]) if (m := my_month(Ds, key, a, b)) is not None}
    return _C[k]


def run_df(zw, Ds, v, **kw):
    return zw.assemble(Ds, v, zw.walk(Ds, v, **kw))


def _expect_refuse(fn, what):
    try:
        fn()
    except SystemExit:
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError("%s: не отказ, а %r" % (what, e))
    raise AssertionError("%s: не отказано" % what)
