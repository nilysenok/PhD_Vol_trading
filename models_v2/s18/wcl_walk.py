"""W12-CL, помесячный проход классических ориентиров (HARQ-J, Realized GARCH) на RV SBER (карточка `docs/otchety/harj_struct/W12/CL/CARD.md`, разд. 3–6; Ж-291 разд. 16).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Самостоятельные модели: опоры гибрида (F_A, S-RCK) в прогнозе нет; S-RCK — только fallback ранних дат (ниже).
Протокол: переоценка в первый торговый день месяца D (`x1_ya_walk.month_starts` по d окна M, 2198 пар); выборка оценки — сессии ≤ D (закрытые пары t⁺ ≤ D, расширяющееся окно с начала баров);
HARQ-J — пары (s, s+1) одного сегмента с датой s+1 ≤ D и конечными признаками; Realized GARCH — все сессии ≤ D (цепочки сбрасываются на первой сессии и после остановки 2022). Параметры месяца — только его переоценка; признаки и фильтр дня d — только сессии ≤ d.
Правило ранних дат и сбоев (одно): выборка оценки < N_MIN = 500 (пар / сессий) или прогноз строки не конечен / ≤ 0 (в т. ч. признаки окон 22 дней ещё не определены) — F := F S-RCK этой строки (колонка F_fb), active = False. Нет прогноза у дат — нет; все 2198 строк в ряду.
Несошедшийся QMLE — прогноз выпускается, флаг fit_ok.
API: `VARS`, `OUT`, `N_MIN`, `day_of_bars`, `load_day`, `frame_real`, `inputs`, `walk(day, fr, var, lead=0, n_min=N_MIN) -> DataFrame`, `run(var)` (после регистрации: `w1_reg.require` первой строкой; отказ при существующем выходе), `check()`.
Запуск: python3 -W ignore -m models_v2.s18.wcl_walk --run harq|rg | --check (только чтение) | --inputs"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2 import daily as D  # noqa: E402
from models_v2.s16.x1_ya_walk import month_starts  # noqa: E402
from models_v2.s17.fwd_src import LAST_SESSION, Src  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wcl_model as M  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402

TEAM = "CL"                                  # идентификатор команды предварительный (решение инженера)
OUT = WFD.ROOT / "data/regen/harj_struct/W12/CL"
VARS = {"harq": "W12-CL-HARQJ", "rg": "W12-CL-RGARCH"}
N_MIN = 500


def day_of_bars(bars: pd.DataFrame, index_days) -> dict:
    """RV, J, окна — `daily.build_daily`; RQ = (K/3)·Σ(100 r)⁴; r_oc = 100·Σr (первый r — open-to-close первого бара, далее close-to-close)."""
    dd, _ = D.build_daily(bars, index_days)
    r = D.intraday_returns(D.main_session(bars))
    r = r[r["date"].isin(dd.index)]
    g = r["r"].groupby(r["date"])
    dd = dd.copy()
    dd["roc"] = (100.0 * g.sum()).reindex(dd.index)
    dd["rq"] = ((g.size() / 3.0) * ((100.0 * r["r"]) ** 4).groupby(r["date"]).sum()).reindex(dd.index)
    return M.day_of(dd)


def load_day() -> dict:
    src = Src()
    return day_of_bars(src.bars("SBER", LAST_SESSION), src.index_days(LAST_SESSION))


def frame_real() -> pd.DataFrame:
    if WFD.sha_file(WFD.RCK) != WFD.RCK_SHA:
        raise SystemExit("sha256 rck.parquet ≠ зафиксированному — отказ")
    x = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv", "F"])
    if len(x) != WFD.N_D or WFD.sha_dates(x) != (WFD.SHA_T, WFD.SHA_DT):
        raise SystemExit("rck: не 2198 пар или sha списка t⁺ / пар (d, t⁺) ≠ пакету — отказ")
    return x


def _pos(day: dict, dates) -> np.ndarray:
    ds = day["date"]
    p = np.searchsorted(ds, np.asarray(dates, dtype="datetime64[ns]"))
    if (p >= len(ds)).any() or (ds[np.minimum(p, len(ds) - 1)] != np.asarray(dates, dtype="datetime64[ns]")).any():
        raise SystemExit("дата пары вне календаря сессий")
    return p


def inputs(day: dict, fr: pd.DataFrame) -> dict:
    """Входы: d, t⁺ ∈ календарю; RV склада на t⁺ = rv rck побитно; признаки на d (число неопределённых окон)."""
    pd_, pt = _pos(day, fr["d"]), _pos(day, fr["t_plus"])
    same = bool(np.array_equal(day["rv"][pt], fr["rv"].to_numpy(float)))
    fin = np.isfinite(np.column_stack([np.log(day["rv"]), 0.5 * np.log(day["rq"]), np.log(day["rvw"]), np.log(day["rvm"]), np.log1p(day["j"])]))[pd_].all(1)
    return dict(sessions=len(day["date"]), rv_equal_rck=same, d_features_nan=int((~fin).sum()), first_session=str(day["date"][0])[:10], last_session=str(day["date"][-1])[:10])


def _feat(day: dict) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.column_stack([np.log(day["rv"]), 0.5 * np.log(day["rq"]), np.log(day["rvw"]), np.log(day["rvm"]), np.log1p(day["j"])])


def _harq_month(day, A, last, pos, n_min):
    i = np.arange(last - 1)
    i = i[(day["seg"][i] == day["seg"][i + 1]) & np.isfinite(A[i]).all(1)]
    if len(i) < n_min:
        return None
    mu, sd = A[i, 1].mean(), A[i, 1].std(ddof=1)

    def X(ix):
        f = A[ix]
        return M.harq_x(f[:, 0], (f[:, 1] - mu) / sd, f[:, 2], f[:, 3], f[:, 4])
    b, s2 = M.ols(X(i), A[i + 1, 0])
    return M.harq_pred(X(pos), b, s2), dict(n=len(i), ok=True, diag=b[2])


def _rg_month(day, A, last, pos, n_min):
    if last < n_min:
        return None
    r, lx, reset = A
    fit = M.fit_rg(r[:last], lx[:last], reset[:last])
    th, pm = fit["th"], int(pos.max()) + 1
    lh = M.filt(lx[:pm], reset[:pm], th, fit["h0"])       # фильтр до последней строки месяца: только сессии ≤ d
    return M.rg_forecast(th, lh[pos], lx[pos]), dict(n=last, ok=fit["ok"], diag=th[1] + th[4] * th[2])


def walk(day: dict, fr: pd.DataFrame, var: str, lead: int = 0, n_min: int = N_MIN) -> pd.DataFrame:
    """Ряд по 2198 строкам fr (d, t_plus, rv, F=S-RCK). `lead` > 0 — только мутант «закрыто + lead» (сторож отказывает)."""
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    dates, d = day["date"], fr["d"].to_numpy("datetime64[ns]")
    pos, n = _pos(day, d), len(fr)
    Fb = fr["F"].to_numpy(float)
    F, act, refit, npl, ok, dg = Fb.copy(), np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int), np.ones(n, bool), np.full(n, np.nan)
    if var == "harq":
        A, month = _feat(day), _harq_month
    else:
        seg = day["seg"]
        A, month = (day["roc"], np.log(day["rv"]), np.r_[True, seg[1:] != seg[:-1]]), _rg_month
    ms = month_starts(fr["d"]) + [n]
    for k, (a, b) in enumerate(zip(ms[:-1], ms[1:])):
        last = min(int(np.searchsorted(dates, d[a], side="right")) + lead, len(dates))
        if dates[last - 1] > d[a]:
            raise SystemExit("пул переоценки содержит сессию > D (%s) — отказ" % str(d[a])[:10])
        refit[a:b] = k
        out = month(day, A, last, pos[a:b], n_min)
        if out is None:
            continue
        f, info = out
        good = np.isfinite(f) & (f > 0)
        F[a:b], act[a:b], npl[a:b], ok[a:b], dg[a:b] = np.where(good, f, Fb[a:b]), good, info["n"], info["ok"], info["diag"]
    return pd.DataFrame(dict(d=fr["d"].to_numpy(), t_plus=fr["t_plus"].to_numpy(), rv=fr["rv"].to_numpy(float), F=F, active=act, refit=refit, n_pool=npl, fit_ok=ok, diag=dg, F_fb=Fb))


def run(var: str, out=None, trials=None, load=None) -> pd.DataFrame:
    """`out`, `trials`, `load` — только для проверок отказов на копии в tmp (по умолчанию боевые каталог, реестр, загрузчики)."""
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    out = out or OUT
    REG.require(TEAM, VARS[var], **({"trials": trials} if trials else {}))     # сторож «реестр до прогона» — до любого чтения данных
    f = out / (VARS[var] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    t0 = time.time()
    fr, day = load() if load else (frame_real(), load_day())
    inp = inputs(day, fr)
    if not inp["rv_equal_rck"]:
        raise SystemExit("RV склада на t⁺ ≠ rv rck побитно — отказ")
    df = walk(day, fr, var)
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv"])
    if len(df) != WFD.N_D or not all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")):
        raise SystemExit("d, t_plus, rv ≠ rck побитно или не 2198 дат — запись отказана")
    if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
        raise SystemExit("прогноз не конечен или ≤ 0 — запись отказана")
    (out / "_part").mkdir(parents=True, exist_ok=True)
    tmp = out / "_part" / (VARS[var] + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)
    ex = int(((df["F"] / df["F_fb"] > 10) | (df["F"] / df["F_fb"] < 0.1)).sum())
    print("%s: записан %s; активных дат %d из %d, fallback S-RCK %d; строк с F/F_S-RCK > 10 или < 0,1: %d (без обрезки); fit_ok нет у %d строк; %.1f с"
          % (VARS[var], f.name, int(df["active"].sum()), len(df), int((~df["active"]).sum()), ex, int((~df["fit_ok"]).sum()), time.time() - t0))
    return df


def check() -> int:
    """Только чтение (снимок файлов выходов до / после). Ряды не записаны — синтетика реального размера (2198 строк, F > 0, d/t_plus/rv = frame); записаны — повторный проход = файл побитно."""
    lst = lambda: sorted((p.name, p.stat().st_mtime_ns) for p in OUT.rglob("*") if p.is_file()) if OUT.exists() else []    # noqa: E731
    before, bad = lst(), []
    if not all((OUT / (v + ".parquet")).exists() for v in VARS.values()):
        day, fr = M.joint(83060)
        for var in VARS:
            df = walk(day, fr, var)
            good = len(df) == WFD.N_D and bool(np.isfinite(df["F"]).all() and (df["F"] > 0).all()) and all(np.array_equal(df[k].to_numpy(), fr[k].to_numpy()) for k in ("d", "t_plus", "rv"))
            bad += [] if good else [var]
            print("check [синтетика, ряды не записаны] %s: строк %d, активно %d, F > 0 конечен, d/t_plus/rv = frame: %s" % (VARS[var], len(df), df["active"].sum(), good))
    else:
        fr, day = frame_real(), load_day()
        for var, i in VARS.items():
            a, b = walk(day, fr, var), pd.read_parquet(OUT / (i + ".parquet"))
            same = list(a.columns) == list(b.columns) and all(a[c].to_numpy().tobytes() == b[c].to_numpy().tobytes() for c in a.columns)
            bad += [] if same else [var]
            print("check: %s записанный = повторный проход побитно: %s" % (i, same))
    bad += ["check изменил файлы"] if lst() != before else []
    print("OK" if not bad else "ОТКАЗ: %s" % bad)
    return 1 if bad else 0


def main(argv) -> int:
    if "--run" in argv:
        i = argv.index("--run") + 1
        run(argv[i] if i < len(argv) else "")
        return 0
    if "--inputs" in argv:                       # сверка входов с реальными данными (читает RV склада; прогнозов не считает)
        r = inputs(load_day(), frame_real())
        print("inputs:", r)
        return 0 if r["rv_equal_rck"] else 1
    return check() if "--check" in argv else (print(__doc__) or 2)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
