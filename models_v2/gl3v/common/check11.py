"""Проверки L0 v1.1: режим `diss` (переобучение HAR-J), очистка `purged`, подшаги Q/M, заполнение и режим `mix`.

Запуск через `python3 -m models_v2.gl3v.common.check --diss-repro | --wf-guard | --data-modes`.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import data, evalq, wf

HARJ_D1 = {1: 0.5241, 5: 0.7958, 22: 0.9608}  # D1 HAR-J, таблица 1 (4 знака)
PREPARED = data.ROOT / "moex_volatility/data/prepared"


def _ln(x: pd.DataFrame) -> np.ndarray:
    """ln(clip(x, 1e-10)) и nan_to_num — преобразование регрессоров HAR-J диссертации."""
    return np.nan_to_num(np.log(np.clip(x.to_numpy(float), 1e-10, None)))


def harj_forecast(panel: pd.DataFrame, h: int, scope: str = "full", **kw) -> pd.DataFrame:
    """HAR-J простым МНК (8 регрессоров + константа) по шагам `wf.walk(..., **kw)`; прогноз exp(ŷ), цель ln(y + 1e-10).

    Возвращает (date, ticker, rv, f) для строк тестовых периодов всех шагов (формат evalq).
    """
    pr = data.pairs(panel, h).reset_index(drop=True)
    X = np.column_stack([_ln(pr[data.HARJ_DM1]), np.ones(len(pr))])
    y = np.log(pr["y"].to_numpy(float) + 1e-10)
    out = []
    for st in wf.walk(pr, scope, **kw):
        beta = np.linalg.lstsq(X[st.train], y[st.train], rcond=None)[0]
        t = pr.loc[st.test, ["date", "ticker", "y"]].rename(columns={"y": "rv"})
        t["f"] = np.exp(X[st.test] @ beta)
        out.append(t)
    return pd.concat(out, ignore_index=True)


def diss_repro(expect, fails: list) -> None:
    """Режим diss: переобучение HAR-J воспроизводит D1 0,5241 / 0,7958 / 0,9608 до 4 знаков (прогнозы не читаются из файлов)."""
    panel = data.load("full", fill="median")  # HAR-J диссертации считался на заполненной медианой матрице
    for h in data.HORIZONS:
        L = evalq.align({"HAR-J": harj_forecast(panel, h, mode="diss")})
        v = evalq.d1(L, ["HAR-J"])["HAR-J"]
        print(f"     HAR-J h={h:2d} D1(diss, переобучение)={v:.6f} печать={HARJ_D1[h]}")
        expect(round(v, 4) == HARJ_D1[h], f"diss: D1 HAR-J h={h} = {HARJ_D1[h]} до 4 знаков", fails)


def leak_free(pr: pd.DataFrame, st: wf.Step) -> bool:
    """В обучении шага нет пары с t⁺ >= начала теста (st.start)."""
    return len(st.train) == 0 or bool((pr.loc[st.train, "tp"] < st.start).all())


def _split_cases(pr):
    """Все шаги dev для purged: (метка, шаг)."""
    for freq in ("Y", "Q", "M"):
        for st in wf.walk(pr, "dev", freq=freq):
            yield freq, st


def wf_guard(expect, fails: list) -> None:
    """(б) purged не берёт пар с t⁺ >= 01.01.Y; (в) подшаги Q/M не видят пар с t⁺ >= начала подшага; diss и окно."""
    panel = data.load("dev")
    for h in data.HORIZONS:
        pr = data.pairs(panel, h).reset_index(drop=True)
        bad = [(f, s.start.date()) for f, s in _split_cases(pr) if not leak_free(pr, s)]
        n = sum(1 for _ in _split_cases(pr))
        expect(not bad, f"purged h={h}: во всех {n} шагах Y/Q/M обучение без пар с t⁺ >= начала теста", fails)
        for s in wf.walk(pr, "dev"):
            expect(bool((pr.loc[s.train, "tp"] < pd.Timestamp(s.year, 1, 1)).all()), f"purged h={h} Y={s.year}: t⁺ < 01.01.{s.year}", fails)
            exact = pr.index[pr["tp"] <= pd.Timestamp(s.year - 1, 12, 31)].to_numpy()
            expect(np.array_equal(s.train, exact), f"purged h={h} Y={s.year}: обучение = все пары с t⁺ <= 31.12.{s.year - 1}", fails)
        for fq, k in (("Q", 4), ("M", 12)):
            y = 2019
            subs = [wf.split(pr, y, freq=fq, sub=i) for i in range(k)]
            tests = np.concatenate([s.test for s in subs])
            full = wf.split(pr, y).test
            expect(np.array_equal(np.sort(tests), full), f"h={h} {fq}: тесты подшагов 2019 = тест года (без пропусков и дублей)", fails)
            grow = all(len(a.train) <= len(b.train) for a, b in zip(subs, subs[1:]))
            expect(grow and np.isin(subs[0].train, wf.split(pr, y).train).all(), f"h={h} {fq}: обучение растёт по подшагам, первый = годовому", fails)
        _diss_and_window(pr, h, expect, fails)
    _mutant_caught(expect, fails)


def _diss_and_window(pr, h, expect, fails) -> None:
    """diss: год t < Y−1, val = Y−1, тест = Y, очистки нет; окно k лет; запрет freq Q/M в diss."""
    for y in (2018, 2020):
        s = wf.split(pr, y, mode="diss")
        yr = pr["date"].dt.year
        ok = (yr[s.train] < y - 1).all() and (yr[s.val] == y - 1).all() and (yr[s.test] == y).all()
        expect(bool(ok) and len(s.train) == int((yr < y - 1).sum()) and len(s.val) == int((yr == y - 1).sum()),
               f"diss h={h} Y={y}: обучение год t < Y−1, val = Y−1, тест = Y", fails)
        p = wf.split(pr, y, skip_years=1)
        expect(not np.array_equal(s.train, p.train), f"diss h={h} Y={y}: без очистки по t⁺ (отличается от purged)", fails)
        w = wf.split(pr, y, window=2)
        lo = pd.Timestamp(y - 1, 12, 31) - pd.DateOffset(years=2)
        expect(bool((pr.loc[w.train, "date"] > lo).all()) and 0 < len(w.train) < len(wf.split(pr, y).train),
               f"окно 2 года h={h} Y={y}: пары с t позже {lo.date()}", fails)
    try:
        wf.split(pr, 2019, mode="diss", freq="Q")
        expect(False, "diss + Q отказ", fails)
    except ValueError:
        expect(True, "diss + freq Q — ValueError", fails)


def _mutant_caught(expect, fails: list) -> None:
    """Проверка проверки: синтетика, где обучение с t⁺ >= начала теста должно быть поймано leak_free."""
    pr = pd.DataFrame({"date": pd.to_datetime(["2018-12-20", "2019-01-04"]), "tp": pd.to_datetime(["2019-01-07", "2019-01-11"])})
    leak = wf.Step(2019, np.array([0]), np.array([1]), pd.Timestamp(2019, 1, 1))
    ok = wf.Step(2019, np.array([], dtype=int), np.array([1]), pd.Timestamp(2019, 1, 1))
    expect(not leak_free(pr, leak) and leak_free(pr, ok), "leak_free ловит обучение с t⁺ >= 01.01.2019 (мутант)", fails)
    s = wf.split(pr, 2019)
    expect(len(s.train) == 0, "split: пара t=20.12.2018, t⁺=07.01.2019 не в обучении шага 2019", fails)


def data_modes(expect, fails: list) -> None:
    """fill='median' = подготовленные данные диссертации; mix: 23 собственных из features_all, внешние из pit_v3, цели те же."""
    med = json.loads((PREPARED / "medians.json").read_text())
    cols = [c for c in data.feature_cols() if c != "rv"]
    raw = data.load("dev")
    flt = data.load("dev", fill="median")
    expect(raw[cols].isna().sum().sum() > 0 and flt[cols].isna().sum().sum() == 0, "fill: NaN есть в сыром и нет в заполненном", fails)
    expect(raw["rv"].equals(flt["rv"]) and all(raw[f"y{h}"].equals(flt[f"y{h}"]) for h in data.HORIZONS), "fill не меняет rv и цели", fails)
    diff = {c: abs(float(flt[c][raw[c].isna()].iloc[0]) - float(med[c])) for c in cols if raw[c].isna().any() and c in med}
    expect(bool(diff) and max(diff.values()) == 0.0, f"fill: значения в пропусках = medians.json ({len(diff)} столбцов)", fails)
    for name in ("train", "val", "test", "walkforward_2020", "walkforward_2021"):
        p = pd.read_parquet(PREPARED / f"{name}.parquet", columns=["date", "ticker"] + cols)
        p["date"] = pd.to_datetime(p["date"])
        m = p.merge(flt[["date", "ticker"] + cols], on=["date", "ticker"], suffixes=("_p", ""))
        gap = max(float(np.nanmax(np.abs(m[c + "_p"].to_numpy(float) - m[c].to_numpy(float)))) for c in cols)
        expect(len(m) == len(p[p["ticker"].isin(data.TICKERS)]) and gap == 0.0, f"fill = data/prepared/{name}: строк {len(m)}, макс. расхождение {gap}", fails)
    try:
        data.load("dev", features="diss", days_since=True)
        expect(False, "days_since при diss должен падать", fails)
    except ValueError:
        expect(True, "days_since при features='diss' — ValueError", fails)
    try:
        data.load("dev", features="mix", fill="median")
        expect(False, "fill при mix должен падать", fails)
    except ValueError:
        expect(True, "fill='median' только для diss (mix → ValueError)", fails)
    _mix(raw, expect, fails)


def _mix(raw, expect, fails: list) -> None:
    """mix: собственные = diss, внешние = pit_v3 (с NaN как есть), цели и rv — диссертации; days_since — +8 столбцов."""
    mix = data.load("dev", features="mix")
    pit = data.load("dev", features="pit_v3")
    own = list(data.OWN_FEATURES)
    ext = [c for c in data.feature_cols() if c not in own]
    expect(len(own) == 23 and len(ext) == 211 and set(own) <= set(data.feature_cols()), "mix: 23 собственных + 211 внешних = 234", fails)
    expect(list(mix[data.feature_cols()].columns) == data.feature_cols() and mix[data.feature_cols()].shape[1] == 234, "mix: 234 признака в порядке config.json", fails)
    same = all(np.array_equal(mix[c].to_numpy(float), raw[c].to_numpy(float), equal_nan=True) for c in own)
    expect(same, "mix: 23 собственных = features_all побитно (с NaN)", fails)
    ext_pit = all(np.array_equal(mix[c].to_numpy(float), pit[c].to_numpy(float), equal_nan=True) for c in ext)
    expect(ext_pit, "mix: 211 внешних = features_pit_v3 побитно (с NaN)", fails)
    diff_ext = sum(not np.array_equal(mix[c].to_numpy(float), raw[c].to_numpy(float), equal_nan=True) for c in ext)
    expect(diff_ext > 0, f"mix: внешние отличаются от diss ({diff_ext} из 211) — подмена реально идёт", fails)
    keys = ["date", "ticker", "rv", "rv_d0", "rv_w0", "rv_m0"] + [f"{p}{h}" for h in data.HORIZONS for p in ("y", "yc", "tp")]
    ok = all(mix[c].equals(raw[c]) for c in keys)
    expect(ok, "mix: rv, rv_d0/w0/m0 и цели = диссертации побитно", fails)
    expect(int(mix[ext].isna().sum().sum()) == int(pit[ext].isna().sum().sum()) > 0, "mix: родные NaN внешних не заменены", fails)
    ds = data.load("dev", features="mix", days_since=True)
    expect(all(c in ds.columns for c in data.DAYS_SINCE) and data.feature_names("mix", True)[-8:] == data.DAYS_SINCE,
           "days_since: +8 столбцов *_days_since_upd, имена в feature_names", fails)
    expect(not any(c in mix.columns for c in data.DAYS_SINCE), "без days_since столбцов *_days_since_upd нет", fails)
