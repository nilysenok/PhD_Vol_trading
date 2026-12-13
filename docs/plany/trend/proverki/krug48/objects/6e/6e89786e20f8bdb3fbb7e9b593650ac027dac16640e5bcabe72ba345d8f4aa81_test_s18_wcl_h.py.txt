"""W12-CL, тестировщик: общие инварианты и загрузчик мутантов (файл без тестов; проверки — в соседних `test_s18_wcl_*.py`).
Инварианты `inv_*` бросают исключение при дефекте: честные тесты вызывают их на боевых модулях, мутант-тест — на копиях (мутанты лежат вне дерева: каталог `WCL_MUT_DIR`, по умолчанию tmp).
Seeds только объявленные CL (CARD разд. 7): 83010–83011 (RG), 83020 (HARQ-мир), 83040 (MC), 83050–83052 (PIT, ранние даты, время), 83060 (check)."""
import contextlib
import functools
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import wcl_model as RM
from models_v2.s18 import wcl_walk as RW

MUT_DIR = Path(os.environ["WCL_MUT_DIR"]) if os.environ.get("WCL_MUT_DIR") else None
LOG = os.environ.get("WCL_MUT_LOG")
IMP_M = "from models_v2.s18 import wcl_model as M  # noqa: E402"


def load_mut(tag: str, which: str, edits: list, tmp: Path, model=None):
    """Копия модуля с подложенной ошибкой: каждая правка обязана найтись в исходнике ровно в одном месте (иначе тест мутанта сам сломан)."""
    src = Path(RW.__file__ if which == "walk" else RM.__file__).read_text()
    for a, b in edits:
        assert src.count(a) == 1, "правка мутанта %s: %r найдено %d раз" % (tag, a, src.count(a))
        src = src.replace(a, b)
    if which == "walk" and model is not None:
        assert src.count(IMP_M) == 1
        src = src.replace(IMP_M, "import sys as _sy; M = _sy.modules[%r]" % model.__name__)
    d = Path(MUT_DIR or tmp)
    d.mkdir(parents=True, exist_ok=True)
    name = "wcl_mut_%s_%s" % (which, tag)
    f = d / (name + ".py")
    f.write_text(src)
    spec = importlib.util.spec_from_file_location(name, f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def log(line: str) -> None:
    if LOG:
        with open(LOG, "a") as fh:
            fh.write(line + "\n")


@functools.lru_cache(maxsize=None)
def _joint(seed: int, start: str = "2014-06-02"):
    return RM.joint(seed, start)


def joint(seed: int, start: str = "2014-06-02"):
    day, fr = _joint(seed, start)
    return {k: v.copy() for k, v in day.items()}, fr.copy()


@functools.lru_cache(maxsize=None)
def harq_world():
    fr, s = RM.calendar()
    rv, rq, j = RM.world_harq(np.random.default_rng(83020), len(s))
    return RM.table(s, rv, rq, j, np.zeros(len(s))), fr.assign(rv=1.0), s


@contextlib.contextmanager
def patched(mod, **kw):
    old = {k: getattr(mod, k) for k in kw}
    for k, v in kw.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(mod, k, v)


def months(W, fr):
    ms = W.month_starts(fr["d"]) + [len(fr)]
    return list(zip(ms[:-1], ms[1:]))


# ---------------------------------------------------------------- собственные записи (независимо от кода wcl_*)
def own_harq_month(day, fr, a, b):
    """Прогноз HARQ-J строк [a, b) по ТЗ CARD разд. 2/10(б): numpy, нормальные уравнения."""
    dates = day["date"]
    D = fr["d"].iloc[a]
    last = int((dates <= np.datetime64(D)).sum())
    lr, lq, lw, lm, lj = np.log(day["rv"]), 0.5 * np.log(day["rq"]), np.log(day["rvw"]), np.log(day["rvm"]), np.log1p(day["j"])
    fin = np.isfinite(np.column_stack([lr, lq, lw, lm, lj])).all(1)
    i = np.array([k for k in range(last - 1) if day["seg"][k] == day["seg"][k + 1] and fin[k]])
    mu, sd = lq[i].mean(), np.sqrt(((lq[i] - lq[i].mean()) ** 2).sum() / (len(i) - 1))

    def X(ix):
        q = (lq[ix] - mu) / sd
        return np.column_stack([np.ones(len(ix)), lr[ix], q * lr[ix], lw[ix], lm[ix], lj[ix]])
    Xi, y = X(i), lr[i + 1]
    beta = np.linalg.solve(Xi.T @ Xi, Xi.T @ y)
    e = y - Xi @ beta
    s2 = float(e @ e) / (len(i) - 6)
    pos = np.searchsorted(dates, fr["d"].to_numpy("datetime64[ns]")[a:b])
    return np.exp(X(pos) @ beta + 0.5 * s2), len(i)


def own_filter(lx, reset, th, h0):
    lh = np.empty(len(lx))
    for t in range(len(lx)):
        lh[t] = h0 if (t == 0 or reset[t]) else th[0] + th[1] * lh[t - 1] + th[2] * lx[t - 1]
    return lh


def own_nll(r, lx, reset, th, h0):
    lh = own_filter(lx, reset, th, h0)
    h = np.exp(lh)
    z = r / np.sqrt(h)
    su2 = np.exp(th[7])
    u = lx - th[3] - th[4] * lh - th[5] * z - th[6] * (z * z - 1)
    return 0.5 * np.mean(lh + r * r / h + th[7] + u * u / su2)


def own_ex(th, lh_next):
    """E[RV_{t+1}] — квадратурой по z ~ N(0,1) (независимо от замкнутой формулы)."""
    z = np.linspace(-14, 14, 560001)
    w = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    m = np.trapezoid(w * np.exp(th[5] * z + th[6] * (z * z - 1)), z)
    return np.exp(th[3] + th[4] * lh_next + 0.5 * np.exp(th[7])) * m


# ---------------------------------------------------------------- инварианты
def inv_ols(M):
    rng = np.random.default_rng(83010)
    X = np.column_stack([np.ones(500), rng.standard_normal((500, 5))])
    b = np.array([0.3, 0.5, -0.2, 0.1, 0.0, 0.7])
    b0, s0 = M.ols(X, X @ b)
    assert np.abs(b0 - b).max() < 1e-9 and s0 < 1e-18
    y = X @ b + 0.4 * rng.standard_normal(500)
    b1, s1 = M.ols(X, y)
    ref = np.linalg.solve(X.T @ X, X.T @ y)
    e = y - X @ ref
    assert np.abs(b1 - ref).max() < 1e-9 and abs(s1 - e @ e / 494) < 1e-12          # ddof = 6
    assert abs(M.harq_pred(X[:1], b, 0.2)[0] - np.exp(X[0] @ b + 0.1)) < 1e-12      # F = exp(f + s2/2)
    q, lr = rng.standard_normal(7), rng.standard_normal(7)
    ex = np.column_stack([np.ones(7), lr, q * lr, rng.standard_normal(7), rng.standard_normal(7), rng.standard_normal(7)])
    got = M.harq_x(lr, q, ex[:, 3], ex[:, 4], ex[:, 5])
    assert np.allclose(got, np.column_stack([np.ones(7), lr, q * lr, ex[:, 3], ex[:, 4], ex[:, 5]]), atol=0, rtol=0)


def inv_harq_month(W, M=RM):
    """Месячная переоценка HARQ-J на мире HARQ (seed 83020) = своя запись numpy (месяцы в середине и последний)."""
    day, fr, _ = harq_world()
    df = W.walk(day, fr, "harq")
    ms = months(W, fr)
    for k in (40, 71, 105):
        a, b = ms[k]
        f, n = own_harq_month(day, fr, a, b)
        assert df["n_pool"].iloc[a] == n and df["active"].iloc[a:b].all()
        assert np.allclose(df["F"].to_numpy()[a:b], f, rtol=1e-9, atol=0), "месяц %d: F ≠ своей записи" % k


def inv_rg_formula(M):
    for th, lh in ((M.TH.copy(), 0.7), (np.array([0, 0.5, 0.4, 0.1, 0.9, -0.3, 0.15, np.log(0.25)]), -0.4), (np.array([0, 0.5, 0.4, -0.2, 1.1, 0.2, -0.20, np.log(0.10)]), 1.3)):
        assert abs(float(M.rg_f_formula(th, lh)) / own_ex(th, lh) - 1) < 1e-6
    th = M.TH
    lh, lx = np.array([0.3, -0.2]), np.array([0.1, 0.9])
    assert np.allclose(M.rg_forecast(th, lh, lx), [own_ex(th, th[0] + th[1] * a + th[2] * c) for a, c in zip(lh, lx)], rtol=1e-6)


def inv_filt_nll(M):
    r, lx, lh = M.world_rg(np.random.default_rng(83011), 400)
    reset = np.zeros(400, bool)
    reset[[0, 150, 301]] = True
    th = M.TH + np.array([0.01, 0.02, -0.03, 0.02, 0.05, 0.01, -0.01, 0.1])
    assert np.array_equal(np.asarray(M.filt(lx, reset, th, 0.4)), own_filter(lx, reset, th, 0.4))
    assert abs(M.nll(r, lx, reset, th, 0.4) - own_nll(r, lx, reset, th, 0.4)) < 1e-12
    assert M.BND[-1][0] == np.log(1e-3) and M.BND[6] == (-0.45, 0.4) and M.BND[4] == (0.05, 3) and M.BND[1] == (-0.5, 0.995)
    s = M.starts(r, lx)
    assert len(s) == 2 and np.allclose(s[0][[1, 2, 4, 5, 6]], [0.55, 0.40, 1.0, -0.05, 0.07]) and np.allclose(s[1][[1, 2, 4, 5, 6]], [0.80, 0.17, 0.9, 0.0, 0.05])


def inv_rg_recovery(M, seed=83010, n=3200):
    r, lx, lh = M.world_rg(np.random.default_rng(seed), n)
    rs = np.zeros(n, bool)
    fit = M.fit_rg(r, lx, rs)
    th, T = fit["th"], M.TH
    assert fit["ok"] and abs(fit["h0"] - np.log(np.mean(np.exp(lx)))) < 1e-12
    assert max(abs(th[i] - T[i]) for i in (1, 2, 4, 5, 6)) < 0.12 and abs(np.exp(th[7]) - np.exp(T[7])) < 0.05
    assert abs(th[1] + th[4] * th[2] - (T[1] + T[4] * T[2])) < 0.05
    fh = M.rg_forecast(th, M.filt(lx, rs, th, fit["h0"]), lx)[200:]
    ft = M.rg_forecast(T, lh, lx)[200:]
    assert np.median(np.abs(np.log(fh / ft))) < 0.10


def inv_rg_month(W, M=RM):
    """Месяц RG через боевой `walk` = цепочка своих записей: пул ≤ D, фит, свой фильтр до d, квадратурный E[RV]."""
    day, fr = joint(83052)
    df = W.walk(day, fr, "rg")
    ms = months(W, fr)
    a, b = ms[60]
    D = fr["d"].iloc[a]
    last = int((day["date"] <= np.datetime64(D)).sum())
    seg = day["seg"]
    reset = np.r_[True, seg[1:] != seg[:-1]]
    lx, r = np.log(day["rv"]), day["roc"]
    fit = RM.fit_rg(r[:last], lx[:last], reset[:last])
    th = fit["th"]
    pos = np.searchsorted(day["date"], fr["d"].to_numpy("datetime64[ns]")[a:b])
    lh = own_filter(lx[:pos.max() + 1], reset[:pos.max() + 1], th, fit["h0"])
    want = np.array([own_ex(th, th[0] + th[1] * lh[p] + th[2] * lx[p]) for p in pos])
    assert df["n_pool"].iloc[a] == last and df["active"].iloc[a:b].all()
    assert np.allclose(df["F"].to_numpy()[a:b], want, rtol=1e-6), "RG месяц: F ≠ своей записи"


def corrupt(day, **kw):
    out = {k: v.copy() for k, v in day.items()}
    for k, (idx, val) in kw.items():
        out[k][idx] = val
    return out


def inv_pit(W, var):
    """Порча сессий > d* (RV, RQ, J, r) не меняет F строк d ≤ d* побитно (d* — середина месяца и D); порча сессии пула меняет прогноз; «закрыто + 1» отказан."""
    day, fr = joint(83050)
    base = W.walk(day, fr, var)
    ms = W.month_starts(fr["d"])
    for ds in (pd.Timestamp("2021-06-08"), pd.Timestamp(fr["d"].iloc[ms[72]])):
        m = np.flatnonzero(day["date"] > np.datetime64(ds))
        bad = corrupt(day, rv=(m, day["rv"][m] * 5), rq=(m, day["rq"][m] * 3), j=(m, 0.0), roc=(m, -2 * day["roc"][m]))
        alt = W.walk(bad, fr, var)
        mk = pd.DatetimeIndex(fr["d"]) <= ds
        assert base["F"].to_numpy()[mk].tobytes() == alt["F"].to_numpy()[mk].tobytes(), "будущее изменило прогноз d ≤ %s" % ds
        assert base["n_pool"].to_numpy()[mk].tobytes() == alt["n_pool"].to_numpy()[mk].tobytes()
    i = int(np.flatnonzero(day["date"] == np.datetime64("2019-05-15"))[0])
    alt = W.walk(corrupt(day, rv=(i, day["rv"][i] * 5), rq=(i, day["rq"][i] * 3), j=(i, 0.0), roc=(i, -2 * day["roc"][i])), fr, var)
    assert (alt["F"].to_numpy() != base["F"].to_numpy()).any(), "проверка слепа: порча сессии пула не меняет прогноз"


def inv_lead_guard(W, var):
    day, fr = joint(83050)
    try:
        W.walk(day, fr, var, lead=1)
    except SystemExit:
        return
    raise AssertionError("«закрыто + 1» не отказан")


def inv_fallback(W, var):
    """Нечисловой / ≤ 0 прогноз -> F = S-RCK строки, active False; ранние даты; граница N_MIN; экстремальные конечные без обрезки."""
    day, fr = joint(83052)
    base = W.walk(day, fr, var)
    act = base["active"].to_numpy()
    assert len(base) == 2198 and (~act).sum() == (21 if var == "harq" else 0) and act[-1] and act[2000:].all()    # HARQ: 21 строк без окна 22 дней после остановки 2022
    last = int(np.flatnonzero(day["date"] == np.datetime64(fr["d"].iloc[-1]))[0])
    with np.errstate(all="ignore"):
        for v in (0.0, np.nan, np.inf):                              # RV = 0 -> ln = −inf; nan; inf: в пуле нет (последняя строка > D)
            df = W.walk(corrupt(day, rv=(last, v)), fr, var)
            assert not df["active"].iloc[-1] and df["F"].iloc[-1] == df["F_fb"].iloc[-1], "прогноз %r не ушёл в fallback" % v
            assert (df["active"].to_numpy()[:-1] == act[:-1]).all() and df["F"].to_numpy()[:-1].tobytes() == base["F"].to_numpy()[:-1].tobytes()
    ex = W.walk(corrupt(day, rv=(last, day["rv"][last] * 1e8)), fr, var)             # огромный, но конечный: без обрезки и без fallback
    r = ex["F"].iloc[-1] / ex["F_fb"].iloc[-1]
    assert ex["active"].iloc[-1] and np.isfinite(ex["F"].iloc[-1]) and ex["F"].iloc[-1] > 10 * base["F"].iloc[-1]
    assert r > 10
    # ранние даты и граница N_MIN
    ms = months(W, fr)
    a, b = ms[30]
    assert act[a:b].all()
    n = int(base["n_pool"].iloc[a])
    lo = W.walk(day, fr, var, n_min=n + 1)
    hi = W.walk(day, fr, var, n_min=n)
    assert not lo["active"].iloc[a:b].any() and lo["F"].to_numpy()[a:b].tobytes() == lo["F_fb"].to_numpy()[a:b].tobytes()
    assert hi["active"].iloc[a:b].all()
    allfb = W.walk(day, fr, var, n_min=10 ** 7)
    assert not allfb["active"].any() and allfb["F"].to_numpy().tobytes() == allfb["F_fb"].to_numpy().tobytes() and (allfb["n_pool"] == 0).all()
    d2, f2 = joint(83051, "2017-06-01")
    e = W.walk(d2, f2, var)
    a2 = e["active"].to_numpy()
    assert 0 < int(np.argmax(a2)) and (~a2[:np.argmax(a2)]).all() and e["F"].to_numpy()[~a2].tobytes() == e["F_fb"].to_numpy()[~a2].tobytes()
    assert np.isfinite(e["F"]).all() and (e["F"] > 0).all()


def inv_refuse(W, tmp):
    """Отказы run до чтения данных и до любой записи (№ 174): реестр, повторная запись."""
    bomb = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("прочитаны данные до отказа"))   # noqa: E731
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "empty.csv").write_text("id\n")
    (tmp / "reg.csv").write_text("id\n%s\n" % W.VARS["harq"])
    out = tmp / "out_none"
    for var, trials in (("harq", tmp / "empty.csv"), ("rg", tmp / "empty.csv")):
        try:
            W.run(var, out=out, trials=trials, load=bomb)
        except SystemExit as e:
            assert "реестр" in str(e)
        else:
            raise AssertionError("run без регистрации не отказал")
        assert not out.exists(), "до отказа создан каталог выходов"
    (tmp / "out_dup").mkdir(exist_ok=True)
    (tmp / "out_dup" / (W.VARS["harq"] + ".parquet")).write_bytes(b"x")
    try:
        W.run("harq", out=tmp / "out_dup", trials=tmp / "reg.csv", load=bomb)
    except SystemExit as e:
        assert "повторная запись" in str(e)
    else:
        raise AssertionError("повторная запись не отказана")
    assert [p.name for p in (tmp / "out_dup").rglob("*")] == [W.VARS["harq"] + ".parquet"]
    assert (tmp / "out_dup" / (W.VARS["harq"] + ".parquet")).read_bytes() == b"x"
    try:
        W.run("nope", out=out, trials=tmp / "reg.csv", load=bomb)
    except SystemExit:
        pass
    else:
        raise AssertionError("неизвестный вариант допущен")


def inv_run_synthetic_refused(W, tmp):
    """Регистрация есть, данные синтетические (rv ≠ rck): запись отказана, каталога выходов нет (проверки до записи)."""
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "reg2.csv").write_text("id\n%s\n%s\n" % (W.VARS["harq"], W.VARS["rg"]))
    out = tmp / "out_syn"
    day, fr = joint(83060)
    for var in W.VARS:
        try:
            W.run(var, out=out, trials=tmp / "reg2.csv", load=lambda: (fr.copy(), {k: v.copy() for k, v in day.items()}))
        except SystemExit as e:
            assert "rck" in str(e)
        else:
            raise AssertionError("синтетика с чужим rv записана")
        assert not out.exists()


def inv_run_ok(W, tmp):
    """Полный `run` на синтетике со ссылочным rck в tmp (WFD.RCK подменён на время вызова): запись атомарная, = `walk`, счётчики в печати, повторная запись отказана."""
    import io
    (tmp / "reg3.csv").write_text("id\n%s\n%s\n" % (W.VARS["harq"], W.VARS["rg"]))
    day, fr = joint(83060)
    ref = tmp / "rck_syn.parquet"
    fr[["d", "t_plus", "rv", "F"]].to_parquet(ref, index=False)
    out = tmp / "out_ok"
    with patched(W.WFD, RCK=ref):
        for var in W.VARS:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                df = W.run(var, out=out, trials=tmp / "reg3.csv", load=lambda: (fr.copy(), {k: v.copy() for k, v in day.items()}))
            f = out / (W.VARS[var] + ".parquet")
            got = pd.read_parquet(f)
            want = W.walk(day, fr, var)
            assert list(got.columns) == list(want.columns) and all(got[c].to_numpy().tobytes() == want[c].to_numpy().tobytes() for c in got.columns)
            assert "fallback S-RCK %d" % int((~want["active"]).sum()) in buf.getvalue() and "без обрезки" in buf.getvalue()
            assert not (out / "_part" / (W.VARS[var] + ".tmp.parquet")).exists()
            try:
                W.run(var, out=out, trials=tmp / "reg3.csv", load=lambda: (_ for _ in ()).throw(RuntimeError("данные")))
            except SystemExit as e:
                assert "повторная запись" in str(e)
            else:
                raise AssertionError("повтор не отказан")


def inv_inputs(W):
    day, fr = joint(83060)
    r = W.inputs(day, fr)
    assert r["rv_equal_rck"] is True and r["sessions"] == len(day["date"])
    bad = fr.copy()
    bad.loc[bad.index[100], "rv"] *= 1.0000001
    assert W.inputs(day, bad)["rv_equal_rck"] is False              # побитно, не «примерно»
    sw = fr.copy()
    sw["rv"] = np.roll(fr["rv"].to_numpy(), 1)                       # RV склада на d вместо t⁺ — не равна
    assert W.inputs(day, sw)["rv_equal_rck"] is False
    nanday = corrupt(day, rv=(int(np.flatnonzero(day["date"] == np.datetime64(fr["d"].iloc[500]))[0]), np.nan))
    with np.errstate(all="ignore"):
        assert W.inputs(nanday, fr)["d_features_nan"] == r["d_features_nan"] + 1          # в синтетике 21 строка без окна 22 дней после остановки 2022


def inv_bars(W):
    """day_of_bars на синтетических барах: RV = 1e4·Σr², RQ = (K/3)·Σ(100r)⁴, r_oc = 100·Σr; ночь не входит; бары вне 10:00–18:40 не входят."""
    rows, rng = [], np.random.default_rng(83060)
    c0 = 100.0
    for day in pd.to_datetime(["2019-03-04", "2019-03-05", "2019-03-06"]):
        o = c0 * np.exp(0.01 * rng.standard_normal())                     # гэп: open первого бара ≠ close прошлого дня
        t = day + pd.Timedelta(hours=10) + pd.to_timedelta(10 * np.arange(48), unit="m")        # 10:00 … 17:50 (48 баров)
        for k, tt in enumerate(t):
            c = o * np.exp(0.002 * rng.standard_normal())
            rows.append((tt, o, c))
            o = c
        c0 = o
        rows.append((day + pd.Timedelta(hours=19, minutes=10), 1.0, 5.0))    # вне основной сессии
    bars = pd.DataFrame(rows, columns=["begin", "open", "close"])
    out = W.day_of_bars(bars, set())
    for i, day in enumerate(pd.to_datetime(["2019-03-04", "2019-03-05", "2019-03-06"])):
        b = bars[(bars["begin"].dt.normalize() == day) & (bars["begin"].dt.hour < 19)]
        c, o1 = b["close"].to_numpy(), b["open"].iloc[0]
        r = np.diff(np.log(np.r_[o1, c]))
        assert abs(out["rv"][i] - 1e4 * (r ** 2).sum()) < 1e-9
        assert abs(out["roc"][i] - 100 * np.log(c[-1] / o1)) < 1e-9
        assert abs(out["rq"][i] - len(r) / 3 * ((100 * r) ** 4).sum()) < 1e-6 * out["rq"][i]


def inv_fit_min(M):
    """Итог `fit_rg` — минимум по двум старым стартам (не последний и не максимум)."""
    from scipy.optimize import minimize
    r, lx, _ = M.world_rg(np.random.default_rng(83012), 800)
    rs = np.zeros(800, bool)
    a = M.fit_rg(r, lx, rs)
    f = [minimize(M._f, np.clip(s, [x[0] for x in M.BND], [x[1] for x in M.BND]), args=(r, lx, rs, a["h0"]), jac=M._grad, method="L-BFGS-B", bounds=M.BND,
                  options=dict(maxiter=300, ftol=1e-10, gtol=1e-7)).fun for s in M.starts(r, lx)]
    assert abs(a["nll"] - min(f)) < 1e-12 and a["start"] == int(np.argmin(f))


def inv_run_rv_mismatch(W, tmp):
    """Ссылочный rck = frame, но RV склада на t⁺ иная: `run` отказывает по «RV склада ≠ rv rck» до записи."""
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "reg4.csv").write_text("id\n%s\n" % W.VARS["harq"])
    day, fr = joint(83060)
    ref = tmp / "rck_syn2.parquet"
    fr[["d", "t_plus", "rv", "F"]].to_parquet(ref, index=False)
    bad = {k: v.copy() for k, v in day.items()}
    bad["rv"] = bad["rv"] * 1.5
    out = tmp / "out_mis"
    with patched(W.WFD, RCK=ref):
        try:
            W.run("harq", out=out, trials=tmp / "reg4.csv", load=lambda: (fr.copy(), bad))
        except SystemExit as e:
            assert "RV склада" in str(e)
        else:
            raise AssertionError("несовпадение RV склада и rck допущено")
    assert not out.exists()


def snap(p):
    return sorted((x.name, x.stat().st_mtime_ns, x.stat().st_size) for x in Path(p).rglob("*")) if Path(p).exists() else []


def inv_check(W, tmp):
    """`--check` только читает: снимок каталога выходов до / после; rc 0 на честных синтетике; порча (F ≤ 0 в ряду) -> rc 1."""
    tmp.mkdir(parents=True, exist_ok=True)
    out = tmp / "chk_out"
    with patched(W, OUT=out):
        assert W.check() == 0
        assert not out.exists() or snap(out) == []
        out.mkdir()
        before = snap(out)
        assert W.check() == 0 and snap(out) == before
