"""W15-BR, тестировщик: общие помощники для `tests/test_s18_wbr_*.py` (тестов в этом файле нет).
- `mutant(tmp_path, mod, pairs)` — копия `models_v2/s18/<mod>.py` с заменами (old, new); отсутствие якоря — RuntimeError (ошибка теста, не «поймано»).
- Синтетический рынок M10 (`make_market`, 16 бумаг + SBER + IMOEX, 53 слота), `FakeSrc` (обрезка begin ≤ cut 18:40, как `Src.bars`) и независимые оракулы на чистом Python (`ora_*`): без кода пилота.
- Мир для прохода (`world`): реальные календарь, W9-U1n и S-RCK читаются (read-only), признаки склада — СИНТЕТИЧЕСКИЕ (seed 85800); реальная RV заменяется сразу (`KS.with_rv`).
Seeds тестов (85800…85899): 85800 мир признаков прохода; 85801 PIT; 85802 выброс; 85803 синтетический рынок; 85804 признаки (E, L); 85805 бары с дырами; 85806 донор/OLS;
85810…85814 нуль; 85820…85824 эффект; 85830… малые. Допуск 95800…95899 не вызывается; боевые FREEZE/ADMIT/CHECKPOINT/склад не создаются."""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
CAUGHT = (AssertionError, SystemExit)
BRD = ROOT / "docs/otchety/harj_struct/W15/BR"
_N = [0]


def mutant(tmp_path, mod: str, pairs=(), tag: str = "m"):
    """Копия модуля с заменами; грузится под уникальным именем. `ROOT` копии указывает на настоящий корень."""
    src = (S18 / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in src:
            raise RuntimeError("якорь мутанта не найден: %r" % old)
        src = src.replace(old, new)
    f = Path(tmp_path) / (mod + "_" + tag + ".py")
    f.write_text(src, encoding="utf-8")
    _N[0] += 1
    sp = importlib.util.spec_from_file_location("mut_%s_%s_%d" % (mod, tag, _N[0]), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    if hasattr(m, "ROOT"):
        m.ROOT = ROOT
    m.__file_copy__ = f
    return m


def guard_snapshot(paths=None) -> dict:
    """Сторож (№ 204 в, г): состояние боевых артефактов команды BR (существование и sha): FREEZE / ADMIT.*, выходы `data/regen/harj_struct/W15/BR` (содержимое каталога), склад,
    реестр и ключи. Сравнивается «до» и «после» тестов модуля, а не требует отсутствия — законная заморозка / допуск координатора не краснят сторож."""
    import hashlib

    from models_v2.s18 import w1_reg as REG
    ps = paths or [BRD / "FREEZE.json", BRD / "ADMIT.json", BRD / "ADMIT.lock", ROOT / "data/regen/harj_struct/W15/BR", REG.CKPT, REG.TRIALS]
    out = {}
    for p in ps:
        p = Path(p)
        out[str(p)] = "нет" if not p.exists() else (hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else sorted(str(x.relative_to(p)) for x in p.rglob("*")))
    return out


def _guard_gen():
    before = guard_snapshot()
    yield
    assert guard_snapshot() == before, "тесты изменили боевые FREEZE / ADMIT / реестр / выходы и склад BR"


try:
    import pytest as _pt
    guard = _pt.fixture(scope="module", autouse=True)(_guard_gen)
except ImportError:  # pragma: no cover
    guard = None


def expect_refuse(fn, what):
    try:
        fn()
    except SystemExit:
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError("%s: не отказ, а %r" % (what, e))
    raise AssertionError("%s: не отказано" % what)


# ---------------------------------------------------------------- синтетический рынок
def pap() -> tuple:
    from models_v2.s4.prov4 import PAPERS
    return tuple(PAPERS)


class FakeSrc:
    """Как `Src`: `bars(t, cut)` обрезает begin ≤ cut 18:40; `index_days(cut)` — дни IMOEX. Запросы пишутся в `calls`."""

    def __init__(self, bars: dict):
        self.b, self.calls = bars, []

    def bars(self, t, cut):
        self.calls.append((t, pd.Timestamp(cut)))
        b = self.b[t]
        return b[b["begin"] <= pd.Timestamp(cut) + pd.Timedelta(hours=18, minutes=40)].reset_index(drop=True)

    def index_days(self, cut):
        d = self.bars("IMOEX", cut)["begin"].dt.normalize()
        return set(d)


def make_market(n_days: int = 330, seed: int = 85803, tickers=None) -> dict:
    """{тикер: бары}: n_days сессий (2018-01-03…, без остановки 2022), 53 слота 10:00…18:40; общий фактор + идиосинкратика; open ≠ prev close."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-03", periods=n_days)
    tk = tuple(tickers or (pap() + ("SBER", "IMOEX")))
    common = rng.normal(0, 0.0015, (n_days, 53))
    out = {}
    for t in tk:
        r = common + rng.normal(0, 0.0015, (n_days, 53))
        lc = np.log(100.0) + np.cumsum(r.reshape(-1)).reshape(n_days, 53)
        prev = np.concatenate([[np.log(100.0)], lc.reshape(-1)[:-1]]).reshape(n_days, 53)
        lo = prev + rng.normal(0, 2e-4, (n_days, 53))
        hi, lw = np.maximum(lo, lc) + 5e-4, np.minimum(lo, lc) - 5e-4
        begin = (days.to_numpy("datetime64[ns]")[:, None] + (600 + 10 * np.arange(53))[None, :] * np.timedelta64(60, "s")).reshape(-1)
        out[t] = pd.DataFrame({"begin": pd.DatetimeIndex(begin), "open": np.exp(lo).reshape(-1), "high": np.exp(hi).reshape(-1),
                               "low": np.exp(lw).reshape(-1), "close": np.exp(lc).reshape(-1)})
    return out


def drop_slots(df: pd.DataFrame, day, slots) -> pd.DataFrame:
    """Убрать бары (day, slots) — дыры."""
    m = (df["begin"].dt.normalize() == pd.Timestamp(day)) & (((df["begin"].dt.hour * 60 + df["begin"].dt.minute - 600) // 10).isin(list(slots)))
    return df[~m].reset_index(drop=True)


def add_bar(df: pd.DataFrame, day, hh: int, mm: int, price: float) -> pd.DataFrame:
    t = pd.Timestamp(day) + pd.Timedelta(hours=hh, minutes=mm)
    return pd.concat([df, pd.DataFrame({"begin": [t], "open": [price], "high": [price], "low": [price], "close": [price]})], ignore_index=True).sort_values("begin").reset_index(drop=True)


def ora_el(df: pd.DataFrame, days) -> tuple:
    """(E, L) на чистом Python по барам одной бумаги: O — open первого присутствующего слота 0…2, C^E — close последнего из 15…17, C^D — close последнего из 50…52;
    e = ln C^E − ln O, l = ln C^D − ln C^E; нет бара в окне любого конца — NaN (без заполнения)."""
    mins = (df["begin"].dt.hour * 60 + df["begin"].dt.minute - 600).to_numpy()
    nd = df["begin"].dt.normalize().to_numpy("datetime64[ns]").astype("int64")
    slot_of = {}
    for i in range(len(df)):
        if 0 <= mins[i] <= 520 and mins[i] % 10 == 0:
            slot_of[(nd[i], int(mins[i] // 10))] = (math.log(float(df["open"].iloc[i])), math.log(float(df["close"].iloc[i])))
    E, L = [], []
    for d in days:
        d = int(pd.Timestamp(d).value)
        o = next((slot_of[(d, k)][0] for k in (0, 1, 2) if (d, k) in slot_of), None)
        cE = next((slot_of[(d, k)][1] for k in (17, 16, 15) if (d, k) in slot_of), None)
        cD = next((slot_of[(d, k)][1] for k in (52, 51, 50) if (d, k) in slot_of), None)
        E.append(cE - o if o is not None and cE is not None else math.nan)
        L.append(cD - cE if cD is not None and cE is not None else math.nan)
    return np.array(E), np.array(L)


# ---------------------------------------------------------------- оракулы признаков склада
def _sgn(x: float) -> int:
    return int(x > 0) - int(x < 0)


def ora_breadth(E: np.ndarray, F: np.ndarray) -> tuple:
    """(n, fE, fD, b, w) циклом по сессиям: присутствуют бумаги с конечными E и F; n < 8 — NaN; знак 0 — b / w не определены; e_i = 0 — не поддержка."""
    S_ = len(E)
    n, fE, fD, b, w = np.zeros(S_, int), *(np.full(S_, np.nan) for _ in range(4))
    for s in range(S_):
        idx = [i for i in range(E.shape[1]) if math.isfinite(E[s, i]) and math.isfinite(F[s, i])]
        n[s] = len(idx)
        if len(idx) < 8:
            continue
        fE[s] = sum(E[s, i] for i in idx) / len(idx)
        fD[s] = sum(F[s, i] for i in idx) / len(idx)
        S, SD = _sgn(fE[s]), _sgn(fD[s])
        if S != 0:
            b[s] = sum(1 for i in idx if _sgn(E[s, i]) == S and _sgn(F[s, i]) == S) / len(idx)
        if SD != 0:
            w[s] = sum(1 for i in idx if _sgn(F[s, i]) == SD) / len(idx)
    return n, fE, fD, b, w


def ora_amp(f: np.ndarray) -> np.ndarray:
    out = np.full(len(f), np.nan)
    for s in range(len(f)):
        past = [abs(x) for x in f[max(0, s - 250): s] if math.isfinite(x)]
        if len(past) >= 120 and math.isfinite(f[s]):
            out[s] = min(abs(f[s]) / float(np.median(past)), 6.0)
    return out


def ora_ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    out = np.full(len(y), np.nan)
    for s in range(len(y)):
        if not np.all(np.isfinite(X[s])):
            continue
        idx = [j for j in range(max(0, s - 250), s) if math.isfinite(y[j]) and np.all(np.isfinite(X[j]))]
        if len(idx) >= 120:
            beta = np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]
            out[s] = float(X[s] @ beta)
    return out


def ora_donors(fE: np.ndarray, aE: np.ndarray, days) -> np.ndarray:
    """s* ∈ [s − 250, s − 1], sign f_E тот же и ≠ 0, тот же терциль α_E (границы — квантили 1/3, 2/3 по конечным α_E прошлых 250); выбор default_rng([84899, ordinal]).integers."""
    out = np.full(len(fE), -1)
    for s in range(len(fE)):
        if not (math.isfinite(aE[s]) and _sgn(fE[s]) != 0):
            continue
        past = [j for j in range(max(0, s - 250), s) if math.isfinite(aE[j])]
        if len(past) < 120:
            continue
        q1, q2 = np.quantile([aE[j] for j in past], [1.0 / 3.0, 2.0 / 3.0])
        cls = lambda x: int(x >= q1) + int(x >= q2)  # noqa: E731
        c = [j for j in past if _sgn(fE[j]) == _sgn(fE[s]) and cls(aE[j]) == cls(aE[s])]
        if c:
            out[s] = c[int(np.random.default_rng([84899, pd.Timestamp(days[s]).toordinal()]).integers(len(c)))]
    return out


def ora_features(E: np.ndarray, L: np.ndarray, days) -> dict:
    n, fE, fD, b, w = ora_breadth(E, E + L)
    aE, aD = ora_amp(fE), ora_amp(fD)
    bh = ora_ols(b, np.column_stack([np.ones(len(b)), aE, w]))
    wh = ora_ols(w, np.column_stack([np.ones(len(w)), aD]))
    dn = ora_donors(fE, aE, days)
    Lp = np.where((dn >= 0)[:, None], L[np.maximum(dn, 0)], np.nan)
    n_p, _, _, bp, wp = ora_breadth(E, E + Lp)
    bph = ora_ols(bp, np.column_stack([np.ones(len(bp)), aE, wp]))
    return dict(n=n, fE=fE, fD=fD, b=b, w=w, aE=aE, aD=aD, bh=bh, wh=wh, xb=b - bh, xw=w - wh, dn=dn, n_p=n_p, bp=bp, wp=wp, bph=bph, xp=bp - bph)


def syn_EL(n: int = 520, seed: int = 85804) -> tuple:
    """(E, L, days): сессии × 16; общий фактор ранний и поздний + идиосинкратика; ~3 % NaN; три сессии с n < 8; пара сессий с E ≡ 0 (знак 0)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-03", periods=n)
    fe, fl = rng.normal(0, 0.004, n)[:, None], rng.normal(0, 0.004, n)[:, None]
    E = fe + rng.normal(0, 0.003, (n, 16))
    L = 0.5 * fe + fl + rng.normal(0, 0.003, (n, 16))
    E[rng.random((n, 16)) < 0.03] = np.nan
    L[rng.random((n, 16)) < 0.03] = np.nan
    E[300, 7:] = np.nan
    L[350, :9] = np.nan
    E[420] = 0.0
    return E, L, days


# ---------------------------------------------------------------- мир для прохода
_W: dict = {}


def syn_store(seed: int = 85800) -> dict:
    """Синтетический «склад»: даты = d из rck; xb, xp, xw — случайные, коррелированные (xp = 0,2·xb + шум); первые 40 дней и каждый 211-й — NaN во всех трёх (маска);
    строка 3000 — NaN только в xw (маска общая: строка без любого из трёх x)."""
    from models_v2.s18 import wf_data as WFD
    x = pd.read_parquet(WFD.RCK, columns=["d"])
    rng = np.random.default_rng(seed)
    n = len(x)
    xb = rng.normal(0.0, 0.15, n)
    xp = 0.2 * xb + rng.normal(0.0, 0.15, n)
    xw = rng.normal(0.0, 0.11, n)
    bad = np.zeros(n, bool)
    bad[:40] = True
    bad[np.arange(100, n, 211)] = True
    for k in (xb, xp, xw):
        k[bad] = np.nan
    xw[2000] = np.nan
    return dict(dates=pd.DatetimeIndex(x["d"]), xb=xb, xp=xp, xw=xw)


def world(BW) -> dict:
    """Кадр прохода на синтетическом складе (реальные d, t⁺, W9, S-RCK читаются; реальная RV заменена NaN). Кадр не мутируется."""
    from models_v2.s18 import wk_syn as KS
    if "D" not in _W:
        _W["D"] = BW.frame(syn_store(), check=False)
    D = _W["D"]
    return KS.with_rv(D, np.full(len(D["F0"]), np.nan))


def copy_world(D: dict, **over) -> dict:
    C = dict(D, rv=D["rv"].copy(), F0=D["F0"].copy(), FR=D["FR"].copy(), Z={k: z.copy() for k, z in D["Z"].items()})
    C.update(over)
    return C
