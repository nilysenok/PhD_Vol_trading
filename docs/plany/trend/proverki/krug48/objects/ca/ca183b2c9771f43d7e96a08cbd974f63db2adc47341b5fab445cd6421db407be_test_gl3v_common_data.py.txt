"""L0-T: панель, цели и отсечка по scope (data); синтетический parquet + мутанты; реальные данные — быстрые инварианты."""
from __future__ import annotations

import json

import gl3v_helpers as H
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::pandas.errors.PerformanceWarning", "ignore::RuntimeWarning")
N_FEAT = 234
EXTRA = [f"x{i:03d}" for i in range(N_FEAT - 23)]


def _cols(d):
    return list(d.OWN_FEATURES) + EXTRA


def _make_files(d, tmp):
    """Синтетика: AFLT/SBER/ZZZZ, будни 2017-06-01…2022-03-31, строки перемешаны; rv = 1,2,3… (+1000 у SBER)."""
    dates = pd.bdate_range("2017-06-01", "2022-03-31")
    rows = []
    for k, tk in enumerate(("AFLT", "SBER", "ZZZZ")):
        df = pd.DataFrame({"date": dates, "ticker": tk})
        n = len(df)
        for c in _cols(d):
            df[c] = 1000.0 * (k + 1) + np.arange(n) * 0.5
        df["rv"] = np.arange(1, n + 1, dtype=float) + 1000.0 * k
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    # столбец для проверки медианы: 2017 (≤ 2017-12-31) AFLT=10, SBER=30, ZZZZ=1000 → медиана 3 бумаг = 30; далее 99999
    m = df["date"] <= "2017-12-31"
    df["x000"] = np.where(m, df["ticker"].map({"AFLT": 10.0, "SBER": 30.0, "ZZZZ": 1000.0}), 99999.0)
    df["x001"] = np.where(m, np.nan, 5.0)  # в обучающей части все NaN → заполнение 0.0
    nan_day = pd.Timestamp("2020-03-03")
    df.loc[(df["date"] == nan_day) & (df["ticker"] == "AFLT"), ["x000", "x001"]] = np.nan
    df.loc[(df["date"] == "2021-06-01") & (df["ticker"] == "SBER"), "rv"] = np.nan  # rv не заполняется медианой
    feat = tmp / "features_all.parquet"
    df.sample(frac=1.0, random_state=1).reset_index(drop=True).to_parquet(feat)
    pit = df.copy()
    pit["rv"] = pit["rv"] * 2
    for c in EXTRA:
        pit[c] = pit[c] + 0.25
    for c in d.DAYS_SINCE:
        pit[c] = 7.0
    pit_p = tmp / "features_pit_v3.parquet"
    pit.to_parquet(pit_p)
    cfg = tmp / "config.json"
    cfg.write_text(json.dumps({"feature_cols": _cols(d)}))
    return feat, pit_p, cfg


class _Patched:
    def __init__(self, d, tmp):
        self.d, self.paths = d, _make_files(d, tmp)

    def __enter__(self):
        d = self.d
        self.old = (d.FEATURES_DISS, d.FEATURES_PIT_V3, d.CONFIG)
        d.FEATURES_DISS, d.FEATURES_PIT_V3, d.CONFIG = self.paths
        return d

    def __exit__(self, *a):
        self.d.FEATURES_DISS, self.d.FEATURES_PIT_V3, self.d.CONFIG = self.old


def props(d, tmp):
    """Инварианты data на синтетике."""
    with _Patched(d, tmp):
        dev = d.load("dev")
        cut = pd.Timestamp("2021-12-31")
        # scope dev: ни одной даты > отсечки, ни одной даты цели > отсечки; чужая бумага отброшена; сортировка
        assert dev["date"].max() == cut and sorted(dev["ticker"].unique()) == ["AFLT", "SBER"]
        for h in d.HORIZONS:
            assert dev[f"tp{h}"].max() <= cut
        assert dev.equals(dev.sort_values(["ticker", "date"]).reset_index(drop=True))
        a = dev[dev["ticker"] == "AFLT"].reset_index(drop=True)
        n = len(a)
        rv = a["rv"].to_numpy()
        # известные ответы: цели считаются ПОСЛЕ отсечки (последние h строк бумаги — NaN, хотя ряд за отсечкой есть)
        for h in d.HORIZONS:
            assert a[f"y{h}"].iloc[-h:].isna().all() and a[f"y{h}"].iloc[:-h].notna().all(), f"y{h}: NaN ровно на последних h"
            assert a[f"tp{h}"].iloc[-h:].isna().all()
            assert (a[f"y{h}"].iloc[:-h].to_numpy() == rv[h:]).all(), f"y{h} = RV дня t+{h}"
            assert (a[f"tp{h}"].iloc[:-h].to_numpy() == a["date"].iloc[h:].to_numpy()).all(), f"tp{h} = дата t+{h}"
            exp = np.array([rv[i + 1:i + h + 1].mean() for i in range(n - h)])
            assert np.allclose(a[f"yc{h}"].iloc[:-h].to_numpy(), exp), f"yc{h} = среднее RV за [t+1, t+{h}]"
            assert a[f"yc{h}"].iloc[-h:].isna().all()
        assert (a["rv_d0"].to_numpy() == rv).all()
        assert np.allclose(a["rv_w0"].iloc[4:].to_numpy(), [rv[i - 4:i + 1].mean() for i in range(4, n)])
        assert np.allclose(a["rv_m0"].iloc[21:].to_numpy(), [rv[i - 21:i + 1].mean() for i in range(21, n)])
        assert a["rv_w0"].iloc[:4].isna().all() and a["rv_m0"].iloc[:21].isna().all()
        # full: прежние значения совпадают с dev там, где цель dev определена
        full = d.load("full")
        assert full["date"].max() == pd.Timestamp("2022-03-31")
        fa = full[(full["ticker"] == "AFLT") & (full["date"] <= cut)].reset_index(drop=True)
        assert np.array_equal(fa["y5"].iloc[:-5].to_numpy(), a["y5"].iloc[:-5].to_numpy()) and fa["y5"].iloc[-5:].notna().all()
        # пары
        pr_o, pr_c = d.pairs(dev, 5, "O"), d.pairs(dev, 5, "C")
        assert len(pr_o) == int(dev["y5"].notna().sum()) < len(dev) - 2 * 5 + 1 and (pr_o["y"] == pr_o["y5"]).all() and (pr_o["tp"] == pr_o["tp5"]).all()
        assert (pr_c["y"] == pr_c["yc5"]).all() and abs(pr_o["y"].mean() - pr_c["y"].mean()) > 0.1
        assert pr_o["y"].notna().all() and pr_o["tp"].notna().all()
        # заполнение медианой: обучающая часть ≤ 2017-12-31, ВСЕ бумаги; полностью пустая → 0; rv не заполняется
        raw, flt = d.load("dev"), d.load("dev", fill="median")
        i = (raw["date"] == "2020-03-03") & (raw["ticker"] == "AFLT")
        assert raw.loc[i, "x000"].isna().all() and flt.loc[i, "x000"].iloc[0] == 30.0, "медиана 10/30/1000 = 30"
        assert flt.loc[i, "x001"].iloc[0] == 0.0, "нечисловая медиана → 0.0"
        assert flt[EXTRA].isna().sum().sum() == 0 and raw[EXTRA].isna().sum().sum() > 0
        assert flt.loc[~i, "x000"].equals(raw.loc[~i, "x000"]), "не-NaN значения не трогаются"
        assert raw["rv"].equals(flt["rv"])
        # pit_v3 / mix: RV и цели всегда диссертации; rv_pit — пересчитанный; внешние — из pit
        pit = d.load("dev", features="pit_v3", days_since=True)
        assert np.allclose(pit["rv_pit"].to_numpy(), pit["rv"].to_numpy() * 2, equal_nan=True) and (pit["y1"] == dev["y1"]).sum() == dev["y1"].notna().sum()
        assert pit["x010"].iloc[0] == dev["x010"].iloc[0] + 0.25 and (pit[d.DAYS_SINCE] == 7.0).all().all()
        mix = d.load("dev", features="mix", days_since=True)
        own = [c for c in d.OWN_FEATURES if c != "rv"]
        assert all(mix[c].equals(dev[c]) for c in own) and mix["rv"].equals(dev["rv"]) and mix["y5"].equals(dev["y5"])
        assert (mix["x010"].to_numpy() == dev["x010"].to_numpy() + 0.25).all() and "rv_pit" not in mix.columns
        assert d.feature_names("pit_v3")[d.feature_names("diss").index("rv")] == "rv_pit" and "rv_pit" not in d.feature_names("mix")
        assert d.feature_names("diss", True)[-8:] == d.DAYS_SINCE and len(d.feature_names("diss")) == N_FEAT
        # отказы
        for kw in ({"scope": "test"}, {"scope": "dev", "features": "x"}, {"scope": "dev", "fill": "mean"},
                   {"scope": "dev", "features": "pit_v3", "fill": "median"}, {"scope": "dev", "features": "mix", "fill": "median"},
                   {"scope": "dev", "days_since": True}):
            try:
                d.load(**kw)
            except ValueError:
                continue
            raise AssertionError(f"load({kw}) обязан бросать ValueError")
    # assert_scope: граница включена; дата и t⁺ после отсечки — ScopeError; NaN t⁺ игнорируются
    ok = pd.DataFrame({"date": [cut], **{f"tp{h}": [cut] for h in d.HORIZONS}})
    d.assert_scope(ok, "dev")
    d.assert_scope(pd.DataFrame({"date": [cut], **{f"tp{h}": [pd.NaT] for h in d.HORIZONS}}), "dev")
    late = ok.copy()
    late["date"] = [pd.Timestamp("2022-01-03")]
    bad_tp = ok.copy()
    bad_tp["tp22"] = [pd.Timestamp("2022-01-04")]
    for bad in (late, bad_tp):
        try:
            d.assert_scope(bad, "dev")
        except d.ScopeError:
            continue
        raise AssertionError("assert_scope обязан бросать ScopeError")
    d.assert_scope(late, "full")
    # ConfigError: число признаков
    (tmp / "short.json").write_text(json.dumps({"feature_cols": ["a"]}))
    old = d.CONFIG
    d.CONFIG = tmp / "short.json"
    try:
        with pytest.raises(ValueError):
            d.feature_cols()
    finally:
        d.CONFIG = old


def test_data_real_module_passes(tmp_path):
    props(H.real("data"), tmp_path)


R = ('(df["date"] <= CUT[scope]) & df["ticker"].isin(TICKERS)', 'df["ticker"].isin(TICKERS)')
NOASSERT = ("    assert_scope(df, scope)\n    return df", "    return df")
MUTANTS = {
    "cut_dev_2022": [('"dev": pd.Timestamp("2021-12-31")', '"dev": pd.Timestamp("2022-12-31")')],
    "no_date_filter_in_load": [R, NOASSERT],
    "targets_before_cut": [R, ("    df = _add_targets(df)\n", "    df = _add_targets(df)\n    df = df[df['date'] <= CUT[scope]].reset_index(drop=True)\n"),
                           NOASSERT],
    "assert_scope_ignores_tplus": [("    for h in HORIZONS:\n        tp = panel", "    for h in ():\n        tp = panel")],
    "assert_scope_date_ge": [('if panel["date"].max() > cut:', 'if panel["date"].max() >= cut:')],
    "assert_scope_tplus_ge": [("if len(tp) and tp.max() > cut:", "if len(tp) and tp.max() >= cut:")],
    "y_shift_h_plus_1": [('g[f"y{h}"] = by["rv"].shift(-h)', 'g[f"y{h}"] = by["rv"].shift(-h - 1)')],
    "yc_includes_day_t": [("s.rolling(h).mean().shift(-h)", "s.rolling(h).mean().shift(-h + 1)")],
    "tp_shifted": [('g[f"tp{h}"] = by["date"].shift(-h)', 'g[f"tp{h}"] = by["date"].shift(-h + 1)')],
    "rv_w0_shifted_by_one": [('s.rolling(5).mean())', 's.rolling(5).mean().shift(1))')],
    "rv_m0_window_21": [('s.rolling(22).mean())', 's.rolling(21).mean())')],
    "median_over_all_dates": [('train = df[df["date"] <= MEDIAN_TRAIN_END]', "train = df")],
    "median_fills_rv": [('        if c == "rv":\n            continue\n', "")],
    "nonnumeric_median_nan": [("float(m) if pd.notna(m) else 0.0", "float(m)")],
    "tickers_not_filtered": [('(df["date"] <= CUT[scope]) & df["ticker"].isin(TICKERS)', '(df["date"] <= CUT[scope])')],
    "no_sort": [('df = df.sort_values(["ticker", "date"]).reset_index(drop=True)', "df = df.reset_index(drop=True)")],
    "pairs_scales_swapped": [('{"O": f"y{h}", "C": f"yc{h}"}', '{"O": f"yc{h}", "C": f"y{h}"}')],
    "pairs_tp_of_h1": [('out["tp"] = out[f"tp{h}"]', 'out["tp"] = out["tp1"]')],
    "rv_pit_name_in_mix": [('(c == "rv" and features == "pit_v3")', '(c == "rv" and features == "mix")')],
    "pit_overrides_rv": [('        if features == "pit_v3":\n            pit = pit.rename(columns={"rv": "rv_pit"})\n', "")],
    "fill_allowed_for_pit": [('    if fill and features != "diss":\n        raise ValueError("fill=\'median\' только для features=\'diss\' (режим воспроизведения)")\n', "")],
}


@pytest.mark.parametrize("tag", sorted(MUTANTS))
def test_data_mutant_caught(tag, tmp_path):
    mod = H.mutant("data", *MUTANTS[tag], tag=tag)
    with pytest.raises(Exception):
        props(mod, tmp_path)


def test_real_dev_panel_has_nothing_from_2022():
    """Реальные данные: dev — 17 бумаг, 234 признака, ни даты, ни t⁺ >= 2022; dev = префикс full (цели не из будущего)."""
    d = H.real("data")
    dev = d.load("dev")
    cut = d.CUT["dev"]
    assert dev["date"].max() <= cut and sorted(dev["ticker"].unique()) == sorted(d.TICKERS)
    assert all(dev[f"tp{h}"].max() <= cut for h in d.HORIZONS) and (dev["date"] >= "2022-01-01").sum() == 0
    assert all(c in dev.columns for c in d.feature_names("diss"))
    full = d.load("full")
    assert full["date"].max() > cut and full[f"tp1"].max() > cut
    f = full[full["date"] <= cut].reset_index(drop=True)
    for h in d.HORIZONS:
        m = dev[f"y{h}"].notna().to_numpy()
        assert np.array_equal(dev.loc[m, f"y{h}"].to_numpy(), f.loc[m, f"y{h}"].to_numpy())
        assert dev[f"y{h}"].isna().sum() == 17 * h  # ровно последние h строк каждой бумаги
    with pytest.raises(d.ScopeError):
        d.assert_scope(full, "dev")
