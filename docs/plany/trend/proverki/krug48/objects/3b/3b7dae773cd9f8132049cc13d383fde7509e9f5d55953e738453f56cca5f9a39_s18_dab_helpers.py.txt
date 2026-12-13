"""AB, тестировщик Т-А1: общие помощники для `tests/test_s18_dab_core*.py` (тестов в этом файле нет).
- `Ref` — НЕЗАВИСИМАЯ реализация модели AB (z̃, Q, θ(a), обрезка, m_T, ветки, пары пула по своим месяцам, цель, ω): чистый numpy по входным массивам, `dab_core` не вызывается.
- `toy(seed)` — короткий ряд (172 строки, 8 месяцев; маски W и DR внутри активных месяцев; экстремальные состояния), `toy_months(mod, T)`, `toy_Y(T, seed, star)`.
- `real()`, `real_world()`, `archive()` — реальные состояния и архивные ряды (колонки только F, F_A, src; колонка rv не читается), синтетический Y.
- `mutant(pairs, tag)` — копия `dab_core.py` в scratchpad с заменами (число вхождений якоря ≠ 1 — RuntimeError: ошибка теста, не «поймано»); в `sys.modules` не попадает.
- `check_caught(scen, pairs, tag)` — сценарий проходит на честном модуле и падает (AssertionError / SystemExit) на мутанте.
- `guard` — сторож боевых артефактов (№ 204 г): снимок sha до и после модуля тестов.
Seeds тестов: 49900…49999 (`SEEDS.md`)."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from models_v2.s18 import dab_core as C  # noqa: E402
from models_v2.s18 import drg_rule as DR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S18, REG = ROOT / "models_v2/s18", ROOT / "data/regen/harj_struct"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/ta1/mut")
CAUGHT = (AssertionError, SystemExit)
LAM, ZC = 0.25, 4.0
SLOW = os.environ.get("DAB_SLOW") == "1"
_N, _REAL = [0], {}


def sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ("каталог:%s" % sorted(x.name for x in p.rglob("*")) if p.exists() else "нет")


def guard_snapshot() -> dict:
    ab = ROOT / "docs/otchety/harj_struct/DRE/AB"
    ps = [ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", REG / "R/rck.parquet", REG / "DRE/AB",
          ab / "ADMIT.json", ab / "FREEZE.json", ab / "AB_SERIES.json", ab / "ADMIT.lock"]
    return {str(p): sha(p) for p in ps}


def _guard_gen():
    before = guard_snapshot()
    yield
    assert guard_snapshot() == before, "тесты изменили боевые CHECKPOINT / ALL_TRIALS / rck / выходы AB / ADMIT / FREEZE"


guard = pytest.fixture(scope="module", autouse=True)(_guard_gen)


def read_cols(path, cols) -> pd.DataFrame:
    if "rv" in cols:
        raise AssertionError("колонка rv реальных рядов не читается")
    return pd.read_parquet(path, columns=list(cols))


def archive() -> dict:
    if "arch" not in _REAL:
        rg, w9, de = (read_cols(REG / p, c) for p, c in (("DRE/RG/RG-e.parquet", ["F", "src"]), ("W9/X/W9-U1n.parquet", ["F", "F_A"]), ("W15/DR/W15-DRe.parquet", ["F"])))
        _REAL["arch"] = dict(top=(rg["src"] == "DRe").to_numpy(), RG=rg["F"].to_numpy(float), W9=w9["F"].to_numpy(float), FA=w9["F_A"].to_numpy(float), DRe=de["F"].to_numpy(float))
    return _REAL["arch"]


def mutant(pairs, tag: str = "m", mod: str = "dab_core"):
    SCR.mkdir(parents=True, exist_ok=True)
    src = (S18 / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if src.count(old) != 1:
            raise RuntimeError("якорь мутанта: %d вхождений: %r" % (src.count(old), old))
        src = src.replace(old, new)
    _N[0] += 1
    f = SCR / ("%s_%s_%d.py" % (mod, tag, _N[0]))
    f.write_text(src, encoding="utf-8")
    sp = importlib.util.spec_from_file_location("ta1_%s_%d" % (tag, _N[0]), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def check_caught(scen, pairs, tag: str) -> None:
    scen(C)
    m = mutant(pairs, tag)
    try:
        scen(m)
    except CAUGHT:
        return
    raise AssertionError("мутант %s не пойман" % tag)


@contextlib.contextmanager
def min_pool(mod, v: int = 20):
    old = mod.MIN_POOL
    mod.MIN_POOL = v
    try:
        yield
    finally:
        mod.MIN_POOL = old


def numgrad(f, x, h: float = 1e-6) -> np.ndarray:
    x, g = np.asarray(x, float), np.zeros(len(x))
    for i in range(len(x)):
        e = np.eye(len(x))[i] * h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


class Ref:
    """Независимая реализация: входные массивы (Dw, Dd, cf) и метка top; месяц m — cf["bounds"][m] (граница месяцев — данные, не модель)."""

    def __init__(s, Dw, Dd, cf, top):
        s.Zw, s.Ze = np.asarray(Dw["Z"]["main"], float), np.asarray(Dd["Z"]["er"], float)
        s.mw, s.md = np.asarray(Dw["masks"]["main"], bool), np.asarray(Dd["mask"], bool)
        s.FA, s.d, s.tp, s.cf, s.top, s.n = np.asarray(Dw["F0"], float), Dw["d"], Dw["tp"], cf, np.asarray(top, bool), len(Dw["d"])
        s.mon = np.zeros(s.n, int)
        for k, (a, b) in enumerate(cf["bounds"]):
            s.mon[a:b] = k
        s.actw = np.array([w is not None for w in cf["w"]])
        s.inf = s.actw[s.mon] & ~s.mw & ~s.md
        s._c = {}

    def pool(s, k):
        return np.flatnonzero(s.tp <= s.d[s.cf["bounds"][k][0]])

    @staticmethod
    def _z(Z, T, R):
        ZT, ZR, n = Z[T], Z[R], len(T)
        m = ZT.sum(0) / n
        sd = np.sqrt(((ZT - m) ** 2).sum(0) / (n - 1))
        ok = sd > 0
        f = lambda A: np.clip(np.where(ok, (A - m) / np.where(ok, sd, 1.0), 0.0), -ZC, ZC)  # noqa: E731
        return f(ZT), f(ZR)

    @staticmethod
    def Q(Z, T, R):
        zT, zR = Ref._z(Z, T, R)
        q = zT ** 2
        s = np.sqrt(((q - q.sum(0) / len(q)) ** 2).sum(0) / (len(q) - 1))
        s = np.where(s > 0, s, 1.0)
        one = lambda z: np.hstack([np.ones((len(z), 1)), z, z ** 2 / s])  # noqa: E731
        return one(zT), one(zR)

    @staticmethod
    def norm(hT, hR):
        c = hT.max()
        return np.clip(hR, hT.min(), hT.max()) - (c + np.log(np.mean(np.exp(hT - c))))

    def lnw(s, m, a, cols=(1, 4)):
        key = ("w", m, float(a), cols)
        if key not in s._c:
            a0, b0 = s.cf["bounds"][m]
            out, th = np.zeros(b0 - a0), s.cf["w"][m]
            if th is not None:
                P, R = s.pool(m), np.arange(a0, b0)
                ok = ~s.mw[R]
                QT, QR = s.Q(s.Zw, P[~s.mw[P]], R[ok])
                th = np.array(th, float)
                th[list(cols)] *= 1.0 + a
                out[ok] = s.norm(QT @ th, QR @ th)
            s._c[key] = out
        return s._c[key]

    def lnm(s, m, b):
        key = ("m", m, float(b))
        if key not in s._c:
            a0, b0 = s.cf["bounds"][m]
            out, th = np.zeros(b0 - a0), s.cf["d"][m]
            if th is not None:
                P, R = s.pool(m), np.arange(a0, b0)
                ok = ~s.md[R]
                zT, zR = s._z(s.Ze, P[~s.md[P]], R[ok])
                X = lambda z: np.hstack([np.ones((len(z), 1)), z])  # noqa: E731
                t = (1.0 + b) * np.asarray(th, float)
                out[ok] = s.norm(X(zT) @ t, X(zR) @ t)
            s._c[key] = out
        return s._c[key]

    def F(s, ab=None, cols=(1, 4)):
        """Ряд F по строкам: ab[m] = (a, b) только у месяцев с W; строки не информативные — при (0, 0); W = F_A на строках маски W, DRe = W на строках маски DR."""
        ab, out = ab or {}, s.FA.copy()
        Wt, Dt = s.FA.copy(), s.FA.copy()
        for m, (a0, b0) in enumerate(s.cf["bounds"]):
            if not s.actw[m]:
                continue
            a, b = ab.get(m, (0.0, 0.0))
            sl = slice(a0, b0)
            lw = np.where(s.inf[sl], s.lnw(m, a, cols), s.lnw(m, 0.0, cols))
            lm = np.where(s.inf[sl], s.lnm(m, b), s.lnm(m, 0.0))
            W = np.where(~s.mw[sl], s.FA[sl] * np.exp(lw), s.FA[sl])
            De = np.where(~s.md[sl], W * np.exp(lm), W)
            Wt[sl], Dt[sl], out[sl] = W, De, np.where(s.top[sl], De, W)
        return dict(W=Wt, DRe=Dt, F=out)

    def lnF(s, P, a, b, use_a=True, use_b=True):
        P = np.asarray(P, int)
        out = np.log(s.FA[P])
        for m in np.unique(s.mon[P]):
            i = np.flatnonzero(s.mon[P] == m)
            g, loc = P[i], P[i] - s.cf["bounds"][m][0]
            w0, m0 = s.lnw(m, 0.0)[loc], s.lnm(m, 0.0)[loc]
            lw = np.where(s.inf[g], s.lnw(m, a)[loc], w0) if use_a else w0
            lm = np.where(s.inf[g], s.lnm(m, b)[loc], m0) if use_b else m0
            out[i] += lw + s.top[g] * lm
        return out

    def omega(s, P, h: float = 1e-6):
        P = np.asarray(P, int)
        da = (s.lnF(P, h, 0.0) - s.lnF(P, -h, 0.0)) / (2 * h)
        db = (s.lnF(P, 0.0, h) - s.lnF(P, 0.0, -h)) / (2 * h)
        return float(np.sqrt(np.mean(da ** 2))), float(np.sqrt(np.mean(db ** 2))), float(np.sqrt(s.inf[P].sum() / len(P)))

    def f(s, kind, x, P, Y, om=None):
        x, P = np.asarray(x, float), np.asarray(P, int)
        om = s.omega(P) if om is None else om
        a, b = {"j": (x[0], x[-1]), "a": (x[0], 0.0), "b": (0.0, x[0]), "c": (0.0, 0.0)}[kind]
        lnF = s.lnF(P, a, b, kind in ("j", "a"), kind in ("j", "b"))
        if kind == "c":
            lnF = lnF + x[0] * s.inf[P]
        u = np.log(np.asarray(Y, float)[P]) - lnF
        w = np.array({"j": om[:2], "a": om[:1], "b": om[1:2], "c": om[2:]}[kind])
        return float(np.mean(np.exp(u) - u - 1.0) + LAM * np.sum((w * x) ** 2))


def noise_Y(F, seed: int, sigma: float = 0.5) -> np.ndarray:
    xi = np.random.default_rng(seed).standard_normal(len(F))
    return np.asarray(F, float) * np.exp(sigma * xi - sigma ** 2 / 2)


def toy(seed: int = 49901, p_top: float = 0.4) -> dict:
    """172 строки (янв–авг 2021, tp_i = d_{i+1}), месяцы 0–1 без W, 2 — W без AB (n_inf = 0), 3–7 — AB при MIN_POOL = 20; маски: W — строки 45, 70, 115 (z1 = NaN), DR — 80, 95, 135 (E/RV = NaN)."""
    rng, n = np.random.default_rng(seed), 172
    dd = pd.bdate_range("2021-01-04", periods=n + 1).to_numpy("datetime64[ns]")
    D, TP = dd[:n], dd[1:]
    key = pd.DatetimeIndex(D).year * 100 + pd.DatetimeIndex(D).month
    bounds, st = [], 0
    for i in range(1, n + 1):
        if i == n or key[i] != key[i - 1]:
            bounds.append((st, i))
            st = i
    Zm, Ze = rng.standard_normal((n, 3)), rng.standard_normal((n, 1))
    ex = rng.choice(n, 30, replace=False)
    Zm[ex] *= 3.0
    Ze[ex[:15]] *= 3.0
    mw, md = np.zeros(n, bool), np.zeros(n, bool)
    mw[[45, 70, 115]], md[[80, 95, 135]] = True, True
    Zm[mw, 0], Ze[md] = np.nan, np.nan
    w, dr = [], []
    for k in range(len(bounds)):
        if k < 2:
            w.append(None), dr.append(None)
            continue
        th = rng.normal(0.0, 0.15, 7)
        th[[1, 4]] = rng.choice([-1, 1], 2) * rng.uniform(0.2, 0.5, 2)
        w.append(th), dr.append(rng.normal(0.0, 0.3, 2))
    Dw = dict(x=pd.DataFrame({"d": D, "t_plus": TP}), d=D, tp=TP, F0=np.exp(0.3 * rng.standard_normal(n)), Z={"main": Zm}, masks={"main": mw})
    Dd = dict(Z={"er": Ze}, mask=md)
    return dict(Dw=Dw, Dd=Dd, cf=dict(w=w, d=dr, bounds=bounds), top=rng.random(n) < p_top, n=n)


def toy_months(mod, T: dict) -> list:
    with min_pool(mod, 20):
        return mod.months(T["Dw"], T["Dd"], T["cf"])


def toy_ref(T: dict) -> Ref:
    return Ref(T["Dw"], T["Dd"], T["cf"], T["top"])


def toy_Y(T: dict, seed: int, star=(0.75, 0.75), sigma: float = 0.5) -> np.ndarray:
    R = toy_ref(T)
    return noise_Y(R.F({m: star for m in range(len(T["cf"]["w"])) if R.actw[m]})["F"], seed, sigma)


def real() -> dict:
    if "real" not in _REAL:
        Dw, Dd = C.frames()
        cf = C.coefs(Dw, Dd)
        _REAL["real"] = dict(Dw=Dw, Dd=Dd, cf=cf, Ms=C.months(Dw, Dd, cf))
    return _REAL["real"]


def real_world(seed: int = 49910) -> dict:
    """Y — синтетика над нейтральным RG-e (метки архива только строят нейтральный F); top — метки RG по самому Y (`drg_rule.labels`); Ref над реальными состояниями."""
    if "world" not in _REAL:
        r, A = real(), archive()
        Y = noise_Y(Ref(r["Dw"], r["Dd"], r["cf"], A["top"]).F()["F"], seed)
        top = DR.labels(r["Dw"]["d"], r["Dw"]["tp"], Y)["top"]
        _REAL["world"] = dict(Y=Y, top=top, ref=Ref(r["Dw"], r["Dd"], r["cf"], top))
    return _REAL["world"]


def ab_months(Ms) -> list:
    return [m["k"] for m in Ms if m["act"]]


def close(a, b, rtol: float = 1e-12, atol: float = 1e-13) -> bool:
    return bool(np.allclose(a, b, rtol=rtol, atol=atol))


def grad_ok(g, fn, x, tol: float = 1e-6) -> bool:
    """Аналитический градиент g против центрального численного fn; при расхождении (излом) — g между односторонними численными производными."""
    x = np.asarray(x, float)
    if np.all(np.abs(g - numgrad(fn, x)) <= tol + tol * np.abs(g)):
        return True
    h = 1e-6
    for i in range(len(x)):
        e = np.eye(len(x))[i] * h
        lo, hi = sorted(((fn(x) - fn(x - e)) / h, (fn(x + e) - fn(x)) / h))
        if not (lo - 1e-5 <= g[i] <= hi + 1e-5):
            return False
    return True


def scen_known(mod, seed: int = 49901) -> None:
    """Известный ответ на игрушке: включение, пулы, ln_w, ln_m, path (неактивный месяц игнорирует ab), pair_terms, omega, objective — против `Ref`."""
    T = toy(seed)
    Ms, R, Y = toy_months(mod, T), toy_ref(T), toy_Y(T, 49903)
    assert [m["act"] for m in Ms] == [False] * 3 + [True] * 5, "включение AB"
    assert [m["n_inf"] for m in Ms][2:5] == [int(R.inf[R.pool(k)].sum()) for k in (2, 3, 4)], "n_inf"
    assert Ms[0]["W"] is None and not mod.ln_w(Ms[0], 0.3)[0].any() and not mod.ln_m(Ms[1], 0.3)[0].any(), "месяцы без W"
    for k in range(2, 8):
        assert np.array_equal(Ms[k]["P"], R.pool(k)), "пул t⁺ ≤ D, месяц %d" % k
        for a in (-1.0, -0.6, 0.0, 0.7):
            assert close(mod.ln_w(Ms[k], a)[0], R.lnw(k, a)), "ln_w k=%d a=%s" % (k, a)
        for b in (-1.0, -0.5, 0.0, 0.9):
            assert close(mod.ln_m(Ms[k], b)[0], R.lnm(k, b)), "ln_m k=%d b=%s" % (k, b)
    ab = {k: (0.4 - 0.1 * k, -0.3 + 0.1 * k) for k in range(3, 8)}
    P, Rf = mod.path(Ms, T["top"], {**ab, 2: (0.5, 0.5)}), R.F(ab)
    for key in ("W", "DRe", "F"):
        assert close(P[key], Rf[key]), "path %s" % key
    for k in (3, 5, 7):
        pk = Ms[k]["P"]
        for ua, ub in ((True, True), (True, False), (False, True)):
            assert close(mod.pair_terms(Ms, pk, 0.35, -0.45, T["top"], ua, ub)[0], R.lnF(pk, 0.35, -0.45, ua, ub), 1e-11), "pair_terms k=%d" % k
        om = R.omega(pk)
        assert close(mod.omega(Ms, pk, T["top"]), om, 1e-6, 0.0), "omega k=%d" % k
        pr = mod.problem(Ms, k, Y, T["top"])
        for kind, x in (("j", [0.35, -0.45]), ("a", [0.35]), ("b", [-0.45]), ("c", [0.2])):
            f = mod.objective(kind, x, pr)[0]
            assert abs(f - R.f(kind, x, pk, Y, om)) <= 1e-8 * (1 + abs(f)), "objective %s k=%d" % (kind, k)


def scen_grad(mod, n_pts: int = 10) -> None:
    """Аналитический градиент объекта против численного от независимой цели `Ref.f` (игрушка: экстремальные состояния дают все ветки обрезки), виды j, a, b, c."""
    T = toy()
    Ms, R, Y = toy_months(mod, T), toy_ref(T), toy_Y(T, 49904)
    rng = np.random.default_rng(49921)
    bnd = {"j": [(-1, 1), (-1, 1)], "a": [(-1, 1)], "b": [(-1, 1)], "c": [(-0.5, 0.5)]}
    for k in (3, 5, 7):
        pr, pk = mod.problem(Ms, k, Y, T["top"]), Ms[k]["P"]
        om = R.omega(pk)
        for kind, bd in bnd.items():
            for _ in range(n_pts):
                x = rng.uniform([lo for lo, _ in bd], [hi for _, hi in bd])
                assert grad_ok(mod.objective(kind, x, pr)[1], lambda v: R.f(kind, v, pk, Y, om), x), "градиент %s k=%d x=%s" % (kind, k, x)


def scen_hand(mod) -> None:
    """Известный ответ вручную: 3 строки T, 4 строки R; ветки обрезки (внутри, выше max, ниже min), a = −1, b = −1; числа — чистый math."""
    th = [0.1, 1.0, 0.3, -0.2, 0.25, 0.05, 0.0]
    row = lambda z: [1.0, z, 0.5 * z - 0.2, 1.0 - z, z * z, (0.5 * z - 0.2) ** 2, (1.0 - z) ** 2]  # noqa: E731
    g = lambda z: th[1] * z + th[4] * z * z  # noqa: E731
    zT, zR = [-1.0, 0.0, 1.0], [0.5, 3.0, -1.5, -0.5]
    mo = dict(a0=0, b0=4, W=dict(okR=np.ones(4, bool), QT=np.array([row(z) for z in zT]), QR=np.array([row(z) for z in zR]), th=np.array(th),
                                 gT=np.array([g(z) for z in zT]), gR=np.array([g(z) for z in zR])), D=None)

    def hand(a):
        t = list(th)
        t[1], t[4] = t[1] * (1 + a), t[4] * (1 + a)
        hT = [sum(q * c for q, c in zip(row(z), t)) for z in zT]
        hR = [sum(q * c for q, c in zip(row(z), t)) for z in zR]
        lo, hi, e = min(hT), max(hT), [math.exp(h) for h in hT]
        m, mix = math.log(sum(e) / 3), sum(w / sum(e) * g(z) for w, z in zip(e, zT))
        out = [min(max(h, lo), hi) - m for h in hR]
        der = [(g(zT[hT.index(hi)]) if h > hi else g(zT[hT.index(lo)]) if h < lo else g(z)) - mix for z, h in zip(zR, hR)]
        return out, der, [h > hi for h in hR], [h < lo for h in hR]

    for a in (-1.0, 0.0, 0.6, 1.0):
        out, der, up, dn = hand(a)
        if a in (0.6, 1.0):
            assert any(up) and any(dn) and not all(up) and not all(dn), "числа теста не покрывают ветки"
            assert close(der, [(hand(a + 1e-6)[0][i] - hand(a - 1e-6)[0][i]) / 2e-6 for i in range(4)], 1e-6, 1e-6), "ожидаемая производная вручную"
        v, d = mod.ln_w(mo, a)
        assert close(v, out) and close(d, der), "ln_w вручную a=%s" % a
    assert close(mod.ln_w(mo, -1.0)[0], hand(-1.0)[0]), "a = −1"
    eT, eR, thd = [-1.0, 0.0, 0.5, 1.0], [0.5, 2.0, -2.0, -0.3], [0.2, 1.0]
    kT, kR = [thd[0] + thd[1] * e for e in eT], [thd[0] + thd[1] * e for e in eR]
    md = dict(a0=0, b0=4, W=None, D=dict(okR=np.ones(4, bool), XT=np.array([[1.0, e] for e in eT]), XR=np.array([[1.0, e] for e in eR]), th=np.array(thd), kT=np.array(kT), kR=np.array(kR)))

    def handm(b):
        hT, hR = [(1 + b) * k for k in kT], [(1 + b) * k for k in kR]
        lo, hi, ex = min(hT), max(hT), [math.exp(h) for h in hT]
        m, mix = math.log(sum(ex) / 4), sum(w / sum(ex) * k for w, k in zip(ex, kT))
        return [min(max(h, lo), hi) - m for h in hR], [min(max(k, min(kT)), max(kT)) - mix for k in kR], [h > hi for h in hR], [h < lo for h in hR]

    for b in (-1.0, 0.0, 0.5):
        out, der, up, dn = handm(b)
        if b == 0.5:
            assert any(up) and any(dn), "числа DRe не покрывают ветки"
            assert close(der, [(handm(b + 1e-6)[0][i] - handm(b - 1e-6)[0][i]) / 2e-6 for i in range(4)], 1e-6, 1e-6), "ожидаемая производная DRe вручную"
        v, d = mod.ln_m(md, b)
        assert close(v, out) and close(d, der), "ln_m вручную b=%s" % b
    assert not np.any(mod.ln_m(md, -1.0)[0]), "b = −1: M ≡ 1 точно"
