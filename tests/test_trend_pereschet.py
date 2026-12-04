"""Л6: тесты пересчёта B, C, D по файлу прогнозов (scripts/trend/pereschet*.py).

Быстрые — синтетика; общая фикстура короткого счёта (SBER, S3, тест-год 2025, ~17 с на прогон, два прогона).
Полный прогон (--check, 17 бумаг, ~18 мин) — под TREND_SLOW=1.
"""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
import pereschet as CLI  # noqa: E402
import pereschet_lib as P  # noqa: E402
import pereschet_vhod as V  # noqa: E402

SCRIPT = ROOT / "scripts" / "trend" / "pereschet.py"
COLS = V.SIGMA_COLS


def make_ref():
    dates = pd.bdate_range("2019-12-23", "2020-03-31")
    rng = np.random.default_rng(1)
    rows = [(d, t, *rng.uniform(0.012, 0.025, 3)) for t in V.TICKERS for d in dates]
    ref = pd.DataFrame(rows, columns=["date", "ticker", *COLS])
    ref.loc[(ref.ticker == "SBER") & (ref.date == dates[40]), "sigma_h22"] = np.nan  # NaN есть и в исходном
    return ref


def write(tmp, df, name="p.parquet"):
    p = Path(tmp) / name
    df.to_parquet(p, index=False)
    return p


def refusal(tmp_path, df, ref=None):
    with pytest.raises(V.VhodError) as e:
        V.proverit(write(tmp_path, df), ref=make_ref() if ref is None else ref)
    return " | ".join(e.value.messages)


def test_vhod_ok_and_nan_like_original_is_listed(tmp_path):
    ref = make_ref()
    df, info = V.proverit(write(tmp_path, ref), ref=ref)
    assert len(df) == len(ref) and info["строк_после_границы_отрезано"] == 0
    assert info["nan_как_в_исходном"] == {"SBER.sigma_h22": 1}


def test_vhod_missing_column_and_types(tmp_path):
    ref = make_ref()
    assert "нет столбца sigma_h5" in refusal(tmp_path, ref.drop(columns="sigma_h5"))
    assert "date: нужен timestamp" in refusal(tmp_path, ref.assign(date=ref.date.dt.strftime("%Y-%m-%d")))
    assert "sigma_h1: нужен float" in refusal(tmp_path, ref.assign(sigma_h1=1))
    assert "ticker: нужна строка" in refusal(tmp_path, ref.assign(ticker=1))


def test_vhod_missing_ticker_and_hole_and_new_nan(tmp_path):
    ref = make_ref()
    assert "нет бумаг" in refusal(tmp_path, ref[ref.ticker != "LKOH"])
    hole = ref.drop(ref[(ref.ticker == "MGNT")].index[10])
    assert "MGNT: нет 1 дат" in refusal(tmp_path, hole)
    nan = ref.copy()
    nan.loc[nan[nan.ticker == "VTBR"].index[20], "sigma_h5"] = np.nan
    assert "VTBR.sigma_h5: NaN в 1 днях" in refusal(tmp_path, nan)


@pytest.mark.parametrize("name,fn,frag", [
    ("ноль", lambda s: s * 0.0, "вне (0;"),
    ("отрицательная", lambda s: -s, "вне (0;"),
    ("дисперсия", lambda s: s ** 2, "медиана вне"),
    ("годовая σ", lambda s: s * np.sqrt(252), "медиана вне"),
])
def test_vhod_sigma_range(tmp_path, name, fn, frag):
    ref = make_ref()
    bad = ref.copy()
    bad[COLS] = fn(bad[COLS])
    assert frag in refusal(tmp_path, bad)


def test_vhod_duplicates_and_time_of_day(tmp_path):
    ref = make_ref()
    assert "дубли" in refusal(tmp_path, pd.concat([ref, ref.iloc[:3]]))
    assert "временем суток" in refusal(tmp_path, ref.assign(date=ref.date + pd.Timedelta(hours=3)))


def test_vhod_future_rows_cut_at_read_and_counted(tmp_path):
    ref = make_ref()
    fut = ref[ref.ticker == "SBER"].iloc[:4].assign(date=pd.to_datetime(["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05"]))
    df, info = V.proverit(write(tmp_path, pd.concat([ref, fut])), ref=ref)
    assert info["строк_после_границы_отрезано"] == 4 and df["date"].max() <= V.CUT
    assert len(df) == len(ref)


def test_mutation_cut_removed_future_reaches_check(tmp_path, monkeypatch):
    ref = make_ref()
    fut = ref.iloc[:2].assign(date=pd.to_datetime(["2026-03-02", "2026-03-03"]))
    monkeypatch.setattr(V, "CUT", pd.Timestamp("2030-01-01"))
    df, _, _ = V.read_clipped(write(tmp_path, pd.concat([ref, fut])), cut=V.CUT)
    assert df["date"].max() > pd.Timestamp("2026-02-27")  # мутант виден тем же условием, что гарантирует норма


def test_future_rows_do_not_reach_compute():
    vp = make_ref().iloc[:3].assign(date=pd.to_datetime(["2026-03-02", "2026-03-03", "2026-03-04"]))
    with pytest.raises(SystemExit, match="после 27.02.2026"):
        P.run_all(P.code_dir(), vp, ["SBER"], workers=1)


def test_cli_refusals(tmp_path):
    out = tmp_path / "o"
    r = subprocess.run([sys.executable, str(SCRIPT), "--prognozy", str(V.ORIGINAL), "--chek"], capture_output=True)
    assert r.returncode != 0
    r = subprocess.run([sys.executable, str(SCRIPT), "--prognozy", str(V.ORIGINAL), "--vyh", str(out)], capture_output=True)
    assert r.returncode != 0 and not out.exists()
    out.mkdir()
    (out / "x").write_text("1")
    assert CLI.main(["--prognozy", str(V.ORIGINAL), "--vyhod", str(out)]) == 2
    assert [p.name for p in out.iterdir()] == ["x"]
    assert subprocess.run([sys.executable, str(SCRIPT), "--prognozy", str(V.ORIGINAL), "--workers", "3", "--check"],
                          capture_output=True).returncode != 0


def test_bad_input_writes_nothing(tmp_path):
    bad = write(tmp_path, make_ref().drop(columns="sigma_h1"))
    out = tmp_path / "vyhod"
    with pytest.raises(SystemExit) as e:
        CLI.main(["--prognozy", str(bad), "--vyhod", str(out)])
    assert e.value.code == 2 and not out.exists()


def test_check_refuses_other_file(tmp_path):
    assert CLI.main(["--prognozy", str(write(tmp_path, make_ref())), "--check"]) == 2


def test_params_and_code_sha_catch_changes(monkeypatch):
    mk = lambda: (SimpleNamespace(SIGNAL_GRIDS={"S3": {"dc_window": [10, 15]}, "S4": {"atr_period": [10]}, "S1": {"x": 1}},
                                  COMMISSION=0.0, C_THRESHOLDS=[0.25, 0.35], BCD_TEST_YEARS=[2022], A_TEST_YEARS=[2022]),
                  SimpleNamespace(COMM_DAILY=0.004, D_GATE_THRESHOLDS=[0.3, 0.5]))
    base = P.params_digest(*mk())
    assert P.params_digest(*mk()) == base
    swf, v4 = mk(); swf.SIGNAL_GRIDS["S3"]["dc_window"] = [10, 20]
    assert P.params_digest(swf, v4) != base
    swf, v4 = mk(); swf.COMMISSION = 0.0005
    assert P.params_digest(swf, v4) != base
    swf, v4 = mk(); v4.COMM_DAILY = 0.0005
    assert P.params_digest(swf, v4) != base
    swf, v4 = mk(); swf.BCD_TEST_YEARS = [2022, 2023]
    assert P.params_digest(swf, v4) != base
    swf, v4 = mk(); swf.SIGNAL_GRIDS["S1"]["x"] = 2  # другие стратегии на digest не влияют
    assert P.params_digest(swf, v4) == base
    with pytest.raises(SystemExit, match="сетка, комиссия"):
        P.check_params(*mk(), expected="0" * 64)
    monkeypatch.setitem(P.CODE_SHA, "strategies_walkforward.py", "0" * 64)
    with pytest.raises(SystemExit, match="sha кода"):
        P.code_dir()


def test_real_params_sha_matches_pinned():
    code = ("import sys; sys.path.insert(0,'scripts/trend'); import pereschet_lib as P; "
            "s=P.code_dir(); swf,v4=P.L.load_modules(s); print(P.check_params(swf,v4))")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == P.PARAMS_SHA, r.stderr[-400:]
    r2 = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                        env={**os.environ, "WF_COMMISSION": "0.0005"})
    assert r2.returncode != 0  # комиссия кода из окружения меняет digest — отказ


def test_diff_positions_catches_sign_and_missing_rows():
    d = pd.date_range("2024-01-01", periods=5)
    a = pd.DataFrame({"strategy": "S3_Donchian", "approach": "B", "ticker": "SBER", "date": d,
                      "position": [1.0, 1, 0, -1, 0], "daily_gross_return": [0.01, 0.0, 0.02, -0.01, 0.0]})
    assert P.is_identical(P.diff_positions(a, a.copy()))
    flip = a.copy(); flip["position"] = -flip["position"]
    assert P.diff_positions(a, flip)["dpos"] == 3
    assert P.diff_positions(a, a.iloc[:4])["only_a"] == 1
    assert not P.is_identical(P.diff_positions(a.iloc[:0], a.iloc[:0]))  # пустая лента не «совпала»


def test_summary_known_answer():
    d = pd.bdate_range("2022-01-03", periods=40)
    r = np.tile([0.01, -0.004], 20)
    pos = pd.DataFrame({"date": d, "strategy": "S3_Donchian", "tf": "daily", "ticker": "SBER", "approach": "B",
                        "test_year": 2022, "position": 1.0, "daily_gross_return": r})
    net = r.copy(); net[0] -= P.ml.COMM
    s = P.summary(pos)
    row = s[s.period == "2022-2025"].iloc[0]
    assert row.sharpe_portfolio == pytest.approx(net.mean() / net.std(ddof=1) * np.sqrt(252))
    assert row.exposure_pct == pytest.approx(100.0) and row.return_pct_year == pytest.approx(net.mean() * 252 * 100)
    assert row.maxdd_cumsum_pct == pytest.approx(-0.4 * 100 / 100)


@pytest.fixture(scope="module")
def short_runs():
    vp, _ = V.proverit(V.ORIGINAL)
    sc = P.code_dir()
    shifted = vp.sort_values(["ticker", "date"]).copy()
    shifted[COLS] = shifted.groupby("ticker")[COLS].shift(-1)  # значение дня d+1 в строке d
    shifted = shifted.dropna(subset=COLS)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(2) as pool:  # два процесса счёта — предел задания
        base, mut = pool.starmap(_short, [(sc, vp), (sc, shifted)])
    return base, mut


def _short(sc, vp):
    return P.run_all(sc, vp, ["SBER"], workers=1, years=(2025,), strats=("S3",), log=lambda *_: None)[0]


def test_short_run_equals_c22a_bitwise(short_runs):
    base, _ = short_runs
    ref = P.load_c22a(["SBER"])
    ref = ref[(ref["test_year"] == 2025) & (ref["strategy"] == "S3_Donchian")]
    assert P.is_identical(P.diff_positions(base[base["test_year"] == 2025], ref))


def test_mutation_forecast_shifted_plus_one_day_changes_bcd_not_a(short_runs):
    base, mut = short_runs
    for app in "BCD":
        d = P.diff_positions(base[base.approach == app], mut[mut.approach == app])
        assert d["dpos"] + d["only_a"] + d["only_b"] > 0, f"{app}: сдвиг прогноза не изменил результат"
    assert P.is_identical(P.diff_positions(base[base.approach == "A"], mut[mut.approach == "A"]))


def test_a_independent_of_forecasts_and_mutation_caught(short_runs):
    base, _ = short_runs
    ready = P.load_c22a(["SBER"], "A")
    ready = ready[(ready["test_year"] == 2025) & (ready["strategy"] == "S3_Donchian")]
    P.merge_a(base[base["test_year"] == 2025], ready)
    broken = ready.copy(); broken.loc[broken.index[7], "position"] += 1.0
    with pytest.raises(SystemExit, match="A пересчитанный"):
        P.merge_a(base[base["test_year"] == 2025], broken)


def test_c22a_sha_mismatch_refused(monkeypatch, tmp_path):
    P.load_c22a(["SBER"])  # честный sha проходит
    p = tmp_path / "bad.json"
    p.write_text('{"pos_SBER.parquet": "' + "0" * 64 + '"}')
    monkeypatch.setattr(P, "C22A_SHA", p)
    with pytest.raises(SystemExit, match="sha pos_SBER"):
        P.load_c22a(["SBER"])


@pytest.mark.skipif(os.environ.get("TREND_SLOW") != "1", reason="полный прогон ~18 мин: TREND_SLOW=1")
def test_full_check_equals_c22a():
    assert CLI.main(["--prognozy", str(V.ORIGINAL), "--check"]) == 0
