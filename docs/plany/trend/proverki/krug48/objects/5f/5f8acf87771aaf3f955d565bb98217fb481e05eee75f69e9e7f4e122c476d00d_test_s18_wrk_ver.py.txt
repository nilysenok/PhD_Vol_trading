"""W12-RK, проверки тестировщика: общее (помощники; тестов здесь нет). Автор кода — не я; `models_v2/s18/wrk_*.py` не меняются.
Seeds тестировщика (аудит-диапазон RK 82500…82999; объявлены в `docs/otchety/harj_struct/W12/RK/GATES_TEST.md`; 79000…79999 не трогаются):
82500 мир pos (PIT, восстановление), 82501 pos (диагностика, φ-аффинность), 82502 null, 82503 simple, 82504 stress, 82510…82519 малые прогоны допуска,
82520…82529 замок и `run`, 82530…82539 случайные точки фильтра (joint), 82540 оракул.
Только синтетика: реальные пары (d, t⁺) и F_A (W1-A1), колонка rv rck не читается (`wrk_walk.syn_frame`); меры, φ, RV — генератор `wrk_syn`. Реальной RV новых рядов нет.
Независимые реализации (не импортируют `wrk_model`): `joint` — совместное гауссовское распределение (m⁻, P⁻, правдоподобие мер без рекурсии фильтра); `my_filter` — матричный фильтр;
`my_sigma` — элементы Σ_i по формулам; `recon` — восстановление F месяца из сохранённых параметров (p0…p17) и входных рядов (φ̃, фильтр, h, k_T)."""
from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd

from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wrk_model as KM
from models_v2.s18 import wrk_syn as KS
from models_v2.s18 import wrk_walk as WW

CAUGHT = (AssertionError, SystemExit)
ROOT = WKD.ROOT
S = dict(pos=82500, pos2=82501, null=82502, simple=82503, stress=82504, oracle=82540)
_C: dict = {}


def F0() -> dict:
    if "F" not in _C:
        _C["F"] = WW.syn_frame()
    return _C["F"]


def world(name: str, seed: int) -> dict:
    k = (name, seed)
    if k not in _C:
        _C[k] = KS.gen(F0(), name, seed)
    return _C[k]


def act_months() -> list:
    """Месяцы переоценки с пулом ≥ 630 (по реальному календарю пар; без rv)."""
    if "act" not in _C:
        F = F0()
        _C["act"] = [(a, b) for a, b in WW.months(F) if len(RL.pool_of("CK", None, F["x"], a)) >= RW.MIN_POOL]
    return _C["act"]


def sel(*idx) -> list:
    return [act_months()[i] for i in idx]


def restrict(mp, mod, months: list):
    """Проход только по заданным месяцам (ускорение); остальные строки — F_A копией."""
    mp.setattr(mod, "months", lambda D: list(months))


def mutant(tmp_path, mod: str, pairs, tag: str = "m"):
    """Копия `models_v2/s18/<mod>.py` с заменами (old, new); отсутствие old — ошибка теста (RuntimeError), не «поймано»."""
    src = (ROOT / "models_v2/s18" / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in src:
            raise RuntimeError("якорь мутанта не найден: %r" % old)
        src = src.replace(old, new)
    f = tmp_path / (mod + "_" + tag + ".py")
    f.write_text(src, encoding="utf-8")
    _C["n"] = _C.get("n", 0) + 1
    sp = importlib.util.spec_from_file_location("mutk_%s_%s_%d" % (mod, tag, _C["n"]), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def expect_refuse(fn, what: str):
    try:
        fn()
    except SystemExit:
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError("%s: не отказ, а %r" % (what, e))
    raise AssertionError("%s: не отказано" % what)


# ---------- независимые реализации ----------

def my_econ(th, k: int) -> dict:
    th = np.asarray(th, float)
    if k == 2:
        return dict(c=th[0], al=th[1], ga=th[2], q=float(np.exp(th[3])), a2=th[4], b2=th[5])
    return dict(c=th[0], al=th[1], ga=0.0, q=float(np.exp(th[2])), a2=0.0, b2=1.0)


def my_sigma(psi, ph, k: int) -> tuple:
    """(Σ11, Σ12, Σ22) по строкам: Σ = L Lᵀ, L = [[e^a, 0], [b, e^c]], a = l11 + w1ᵀφ̃, b = l21 + w2ᵀφ̃, c = l22 + w3ᵀφ̃."""
    psi, ph = np.asarray(psi, float), np.asarray(ph, float)
    if k == 1:
        s = np.exp(2 * (psi[0] + ph @ psi[1:3]))
        return s, np.zeros_like(s), np.zeros_like(s)
    W = psi[3:9].reshape(3, 2)
    a, b, c = psi[0] + ph @ W[0], psi[1] + ph @ W[1], psi[2] + ph @ W[2]
    return np.exp(2 * a), np.exp(a) * b, b * b + np.exp(2 * c)


def my_filter(k: int, f, y1, y2, brk, e: dict, Sg: tuple) -> tuple:
    """Матричный фильтр: S = P⁻HHᵀ + R, K = S⁻¹HP⁻ (solve); априор после разрыва и на первой строке N(c, q)."""
    n = len(f)
    mp, Pp = np.empty(n), np.empty(n)
    m = P = s = 0.0
    H = np.array([1.0, e["b2"]])[:k]
    for i in range(n):
        if i == 0 or brk[i]:
            m0, P0 = e["c"], e["q"]
        else:
            m0, P0 = e["c"] + e["al"] * m + e["ga"] * s, e["al"] ** 2 * P + e["q"]
        mp[i], Pp[i] = m0, P0
        R = np.array([[Sg[0][i], Sg[1][i]], [Sg[1][i], Sg[2][i]]])[:k, :k]
        v = np.array([y1[i], y2[i]])[:k] - np.array([0.0, e["a2"]])[:k] - H * (f[i] + m0)
        g = np.linalg.solve(P0 * np.outer(H, H) + R, H * P0)
        m, P = m0 + g @ v, P0 - P0 * float(H @ g)
        s = y1[i] - f[i]
    return mp, Pp


def joint(k: int, f, y1, y2, brk, e: dict, Sg: tuple, nlik: int) -> tuple:
    """Без рекурсии фильтра: u и меры — линейные функции независимых шумов (η_i, ε_i); m⁻_i, P⁻_i — условное гауссовское распределение u_i при мерах строк < i,
    nll — −ln плотности мер строк < nlik. Переход u_i = c + α u_{i−1} + γ(u_{i−1} + ε1_{i−1}) + η_i; после разрыва u_i = c + η_i."""
    n = len(f)
    G, mu, nz = np.zeros((n, 3 * n)), np.zeros(n), 3 * n
    Cz = np.zeros((nz, nz))
    for i in range(n):
        Cz[i, i] = e["q"]
        Cz[n + 2 * i: n + 2 * i + 2, n + 2 * i: n + 2 * i + 2] = [[Sg[0][i], Sg[1][i]], [Sg[1][i], Sg[2][i]]]
        G[i, i] = 1.0
        if i == 0 or brk[i]:
            mu[i] = e["c"]
        else:
            mu[i] = e["c"] + (e["al"] + e["ga"]) * mu[i - 1]
            G[i] += (e["al"] + e["ga"]) * G[i - 1]
            G[i, n + 2 * (i - 1)] += e["ga"]
    rows, my, yo = [], [], []
    for i in range(n):
        r1 = G[i].copy()
        r1[n + 2 * i] += 1.0
        rows.append(r1), my.append(f[i] + mu[i]), yo.append(y1[i])
        if k == 2:
            r2 = e["b2"] * G[i]
            r2 = r2.copy()
            r2[n + 2 * i + 1] += 1.0
            rows.append(r2), my.append(e["a2"] + e["b2"] * (f[i] + mu[i])), yo.append(y2[i])
    C, my, yo = np.array(rows), np.array(my), np.array(yo)
    Cy = C @ Cz @ C.T
    mp, Pp = np.empty(n), np.empty(n)
    for i in range(n):
        r = k * i
        cross = G[i] @ Cz @ C[:r].T
        if r:
            sol = np.linalg.solve(Cy[:r, :r], np.c_[yo[:r] - my[:r], cross.T])
            mp[i], Pp[i] = mu[i] + cross @ sol[:, 0], G[i] @ Cz @ G[i] - cross @ sol[:, 1:].ravel()
        else:
            mp[i], Pp[i] = mu[i], G[i] @ Cz @ G[i]
    r = k * nlik
    d = yo[:r] - my[:r]
    nll = 0.5 * (np.linalg.slogdet(Cy[:r, :r])[1] + d @ np.linalg.solve(Cy[:r, :r], d) + r * np.log(2 * np.pi)) if r else 0.0
    return mp, Pp, float(nll)


def my_gains(k: int, f, y1, y2, brk, e: dict, Sg: tuple) -> tuple:
    """(вес ошибки меры RV, доля общего сдвига мер h = (1, b₂)) по строкам: K = S⁻¹HP⁻, g1 = K[0], g_общ = hᵀK."""
    mp, Pp = my_filter(k, f, y1, y2, brk, e, Sg)
    H = np.array([1.0, e["b2"]])[:k]
    g1, gc = np.empty(len(f)), np.empty(len(f))
    for i in range(len(f)):
        R = np.array([[Sg[0][i], Sg[1][i]], [Sg[1][i], Sg[2][i]]])[:k, :k]
        g = np.linalg.solve(Pp[i] * np.outer(H, H) + R, H * Pp[i])
        g1[i], gc[i] = g[0], H @ g
    return mp, Pp, g1, gc


def recon_cols(Ds: dict, df: pd.DataFrame, var: str) -> dict:
    """{a: (m⁻, P⁻, w_rv, k_common)} месяца, независимо; сверка диагностических колонок `assemble`."""
    k = WW.VARS[var]["k"]
    act = df["active"].to_numpy()
    out = {}
    for ref in pd.unique(df["refit"][act]):
        idx = np.flatnonzero((df["refit"] == ref).to_numpy() & act)
        a, b = int(idx[0]), int(idx[-1]) + 1
        nP = int(df["n_pool"].iloc[a])
        p = df[["p%d" % i for i in range(18)]].iloc[a].to_numpy(float)
        ph = Ds["phi"][:b]
        T = ph[:nP]
        pt = np.clip((ph - T.mean(0)) / T.std(0, ddof=1), -4.0, 4.0)
        r = my_gains(k, Ds["f"][:b], Ds["y1"][:b], Ds["y2"][:b], Ds["brk"][:b], my_econ(p[:9] if k == 2 else p[:4], k), my_sigma(p[9:18] if k == 2 else p[9:12], pt, k))
        out[a] = tuple(x[a:b] for x in r)
    return out


def recon(Ds: dict, df: pd.DataFrame, var: str) -> dict:
    """{a: (a, b, F месяца)} — F, восстановленное независимо из сохранённых p0…p17, n_pool и входных рядов (без wrk_model, без оптимизации)."""
    k, point = WW.VARS[var]["k"], WW.VARS[var]["point"]
    act = df["active"].to_numpy()
    out = {}
    for ref in pd.unique(df["refit"][act]):
        idx = np.flatnonzero((df["refit"] == ref).to_numpy() & act)
        a, b = int(idx[0]), int(idx[-1]) + 1
        nP = int(df["n_pool"].iloc[a])
        p = df[["p%d" % i for i in range(18)]].iloc[a].to_numpy(float)
        e = my_econ(p[:9] if k == 2 else p[:4], k)
        psi = p[9:18] if k == 2 else p[9:12]
        ph = Ds["phi"][:b]
        T = ph[:nP]
        pt = np.clip((ph - T.mean(0)) / T.std(0, ddof=1), -4.0, 4.0)
        mp, Pp = my_filter(k, Ds["f"][:b], Ds["y1"][:b], Ds["y2"][:b], Ds["brk"][:b], e, my_sigma(psi, pt, k))
        h = Ds["f"][:b] + mp + (0.0 if point else 0.5 * Pp)
        kT = float(np.log(np.mean(Ds["rv"][:nP] * np.exp(-h[:nP]))))
        out[a] = (a, b, np.exp(h[a:b] + kT))
    return out


def corrupt(Ds: dict, ds, rng) -> dict:
    """Порча будущего относительно d*: меры, φ, RV дней t⁺ > d* и F_A дней d > d*."""
    C = dict(Ds, y1=Ds["y1"].copy(), y2=Ds["y2"].copy(), rv=Ds["rv"].copy(), phi=Ds["phi"].copy(), f=Ds["f"].copy(), FA=Ds["FA"].copy())
    ft, fd = Ds["tp"] > ds, Ds["d"] > ds
    C["y1"][ft] += rng.normal(0, 1.5, ft.sum())
    C["rv"][ft] = np.exp(C["y1"][ft])
    C["y2"][ft] += rng.normal(0, 1.5, ft.sum())
    C["phi"][ft] += rng.normal(0, 3.0, (ft.sum(), 2))
    C["f"][fd] += rng.normal(0, 1.0, fd.sum())
    C["FA"][fd] = np.exp(C["f"][fd])
    return C


def run_F(WWm, D: dict, vs) -> dict:
    return {v: WWm.assemble(D, v, p)["F"].to_numpy() for v, p in WWm.walk(D, tuple(vs)).items()}


def pit_check(WWm, Ds: dict, months: list, mp, vs=("rk1",), seed: int = 82500, points=None) -> None:
    """Боевой `walk` на копии модуля `WWm`: порча будущего (d* = середина месяца и день переоценки D) не меняет ни одну строку ≤ d* (AssertionError иначе);
    мера пары пула с t⁺ = D меняет прогноз (проверка не слепа)."""
    restrict(mp, WWm, months)
    base = run_F(WWm, Ds, vs)
    rng = np.random.default_rng(seed)
    pts = points or [months[0][0] + 5, months[-1][0]]
    for i in pts:
        ds = Ds["d"][i]
        got = run_F(WWm, corrupt(Ds, ds, rng), vs)
        for v in vs:
            assert got[v][: i + 1].tobytes() == base[v][: i + 1].tobytes(), "порча будущего (d* = %s) меняет прогноз %s ≤ d*" % (pd.Timestamp(ds).date(), v)
    a = months[-1][0]
    C2 = dict(Ds, y1=Ds["y1"].copy(), rv=Ds["rv"].copy())
    C2["y1"][a - 1] += 1.0
    C2["rv"][a - 1] = np.exp(C2["y1"][a - 1])
    seen = run_F(WWm, C2, vs[:1])[vs[0]][a: a + 5].tobytes() != base[vs[0]][a: a + 5].tobytes()
    assert seen, "PIT-проверка слепа: мера пары пула (t⁺ = D) не меняет прогноз"
