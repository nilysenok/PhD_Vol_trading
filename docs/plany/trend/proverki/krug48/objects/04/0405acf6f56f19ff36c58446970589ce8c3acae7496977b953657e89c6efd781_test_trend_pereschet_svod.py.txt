"""Л7б: сводка формулой диссертации, режимы --svodka/--check-svodka/--sravnit, sha цен, выравнивание входа, rc отказов."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
import pereschet as CLI  # noqa: E402
import pereschet_lib as P  # noqa: E402
import pereschet_svod as S  # noqa: E402
import pereschet_vhod as V  # noqa: E402

L4 = ROOT / "docs" / "plany" / "trend" / "sharpe_pech" / "variants_c22a.csv"
SCRIPT = ROOT / "scripts" / "trend" / "pereschet.py"


@pytest.fixture(scope="module")
def base():
    pos = S.read_positions_dir(P.C22A)
    summ, skipped = S.build_summary(pos)
    return pos, summ, skipped


def test_summary_on_l3_positions_equals_l4_files(base):
    _, summ, skipped = base
    assert skipped is None
    d = S.compare_l4(summ, L4)  # источник чисел — файл Л4, не литералы
    assert d["n"] == 8 and all(d[c] <= 1e-12 for c in S.L4_COLS), d


def test_column_names_distinct_and_net_below_gross(base):
    _, summ, _ = base
    assert len(set(S.EW_COLS)) == 4 and S.NET_COL.endswith("_s5c") and S.NET_COL != "sharpe_portfolio"
    r = summ[summ.period == S.PERIOD]
    assert (r[S.NET_COL] < r.sharpe_trading_gross_all_ew).all()  # комиссия снижает торговый Шарп
    assert (r.potolok_sharpe_trading_gross_max15 >= r.sharpe_trading_gross_all_ew).all()


def test_net_trading_known_answer_and_mutation_swapped_columns():
    d = pd.bdate_range("2022-01-03", periods=60)
    g = np.tile([0.01, -0.004], 30)
    rows = [(x, t, "S3", 1.0, v) for t in V.TICKERS for x, v in zip(d, g)]
    df = pd.DataFrame(rows, columns=["date", "ticker", "strategy", "position", "daily_gross_return"])
    net_r = g.copy(); net_r[0] -= 0.0005  # вход в первый день: |Δp| = 1
    want = net_r.mean() * np.sqrt(252) / net_r.std(ddof=1)
    gross = g.mean() * np.sqrt(252) / g.std(ddof=1)
    got = S.net_trading_sharpe_ew(df)["S3"]
    assert got == pytest.approx(want, abs=1e-12) and abs(got - gross) > 1e-3  # перепутанные столбцы дали бы gross
    assert S.net_trading_sharpe_ew(df, comm=0.0)["S3"] == pytest.approx(gross, abs=1e-12)


def test_ceiling_note_and_b_note_required(base):
    _, summ, _ = base
    assert S.check_notes(summ) == []
    no_note = summ.assign(potolok_pometka="")
    assert any("потолок без пометки" in e for e in S.check_notes(no_note))
    assert any("B без пометки" in e for e in S.check_notes(summ.assign(primechanie_B="")))
    assert (summ[summ.approach == "B"].primechanie_B.dropna() == S.B_NOTE).all()


def test_partial_tickers_no_portfolio_columns_and_explicit_line(base, monkeypatch):
    pos = base[0]
    part = pos[pos.ticker.isin(["SBER", "LKOH"])]
    s, skipped = S.build_summary(part)
    assert skipped and "17 бумаг" in skipped and not any(c in s.columns for c in S.NEW_COLS)
    with pytest.raises(SystemExit, match="17 бумаг"):
        S.portfolio_table(part)
    monkeypatch.setattr(S, "is_full", lambda p: True)  # мутация: набор не проверяется — показатели выводятся
    s2, sk2 = S.build_summary(part)
    assert sk2 is None and "sharpe_excess_all_ew" in s2.columns  # тест выше упал бы


def test_data_sha_checked_before_count(tmp_path, monkeypatch):
    dd = ROOT / "moex_volatility" / "results" / "final" / "strategies" / "data"
    assert P.check_data(dd)["ohlcv_daily_full.parquet"] == json.loads(P.DATA_SHA.read_text())["ohlcv_daily_full.parquet"]
    bad = tmp_path / "bad.json"
    bad.write_text('{"ohlcv_daily_full.parquet": "' + "0" * 64 + '"}')
    with pytest.raises(SystemExit, match="sha данных"):
        P.check_data(dd, expected_file=bad)
    monkeypatch.setattr(P, "DATA_SHA", bad)  # через боевой путь: отказ до чтения цен и счёта
    with pytest.raises(SystemExit, match="sha данных"):
        P.run_all(P.code_dir(), pd.DataFrame({"date": [pd.Timestamp("2022-01-03")]}), ["SBER"], workers=1)


def test_sravnit_zero_on_same_dir_and_nonzero_on_changed(base):
    pos, summ, _ = base
    z = S.sravnit(pos, pos, summ, summ)
    assert S.check_sravnit_notes(z) == []
    assert S.check_sravnit_notes(z.assign(potolok_pometka="")) and S.check_sravnit_notes(z.drop(columns="potolok_pometka"))
    assert len(z) == 8 and z.filter(like="raznitsa").abs().to_numpy().max() == 0 and (z.share_days_position_changed == 0).all()
    ch = pos.copy()
    m = (ch.strategy == "S3_Donchian") & (ch.approach == "C") & (ch.ticker == "SBER") & (ch.date.dt.year == 2024)
    ch.loc[m, "position"] = 0.0
    ch.loc[m, "daily_gross_return"] = 0.0
    t = S.sravnit(pos, ch, sb=summ).set_index(["strategy", "approach"])
    row = t.loc[("S3_Donchian", "C")]
    assert row.share_days_position_changed > 0 and row.sharpe_trading_gross_all_ew_raznitsa != 0
    assert t.loc[("S3_Donchian", "A")].share_days_position_changed == 0


def run_cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


def test_svodka_check_svodka_cli_and_refusals(tmp_path, base, monkeypatch):
    out = tmp_path / "o"
    r = run_cli("--svodka", str(P.C22A), "--vyhod", str(out))
    assert r.returncode == 0 and (out / "summary.csv").is_file() and (out / "manifest.json").is_file()
    man = json.loads((out / "manifest.json").read_text())
    assert man["sharpe_pech"]["rate"]["series_sha256"] and "потолок" in man["sharpe_pech"]["potolok"]
    assert CLI.main(["--check-svodka", str(out)]) == 0  # настоящая пересборка из позиций Л3
    s = pd.read_csv(out / "summary.csv")
    s.loc[0, "sharpe_excess_all_ew"] += 0.001  # подмена числа
    s.to_csv(out / "summary.csv", index=False)
    monkeypatch.setattr(S, "build_summary", lambda pos: (base[1], None))  # пересборка берётся готовая: сравнение без счёта
    assert CLI.main(["--check-svodka", str(out)]) == 1
    s.assign(potolok_pometka="").to_csv(out / "summary.csv", index=False)  # потолок без пометки
    assert CLI.main(["--check-svodka", str(out)]) == 1
    assert run_cli("--svodka", str(P.C22A), "--vyhod", str(out)).returncode == 2  # не пуст
    assert run_cli("--check-svodka", str(out), "--vyhod", str(tmp_path / "x")).returncode == 2
    assert run_cli("--svodka", str(P.C22A)).returncode == 2 and run_cli("--svodka", str(tmp_path), "--vyhod", str(tmp_path / "y")).returncode != 0


# --- выравнивание входа -------------------------------------------------------------------------------------------
def synth(seed=7):
    """Лог-доходности со стохастической волатильностью; честный σ[d] — EWMA (вес 0,5) по r до d−1: максимум корреляции σ²[d]
    с r²[d+k] при k = −1, как у исходного файла."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", "2026-02-27")
    px, sg = [], []
    for t in V.TICKERS:
        lv = np.zeros(len(dates)); e = rng.normal(size=len(dates)); u = rng.normal(size=len(dates))
        for i in range(1, len(dates)):
            lv[i] = 0.9 * lv[i - 1] + 0.3 * u[i]
        r = 0.015 * np.exp(lv) * e
        v = np.empty(len(dates)); v[0] = r[:30].var()
        for i in range(1, len(dates)):
            v[i] = 0.5 * v[i - 1] + 0.5 * r[i - 1] ** 2
        px.append(pd.DataFrame({"date": dates, "ticker": t, "close": 100 * np.exp(np.cumsum(r))}))
        sg.append(pd.DataFrame({"date": dates, "ticker": t, "sigma_h1": np.sqrt(v), "sigma_h5": np.sqrt(v), "sigma_h22": np.sqrt(v)}))
    return pd.concat(sg, ignore_index=True), pd.concat(px, ignore_index=True)


def shifted(sig, k=1):
    """Значение d+k в строке d; последние k строк бумаги и NaN после сдвига заполнены исходными — покрытие не страдает
    (худший случай для проверки: отказать может только диагностика выравнивания)."""
    out = sig.sort_values(["ticker", "date"]).copy()
    out[V.SIGMA_COLS] = out.groupby("ticker")[V.SIGMA_COLS].shift(-k).fillna(sig.loc[out.index, V.SIGMA_COLS])
    return out


def test_alignment_honest_passes_shifted_refused_and_mutation_caught(tmp_path):
    sig, px = synth()
    al = V.alignment(sig, px)
    assert al["sigma_h1"]["поздних"] == 0 and sum(al["sigma_h1"]["лаги"].values()) == 17
    V.proverit(_w(tmp_path, sig), ref=sig, prices=px)  # честный ряд проходит
    for k in (1, 2):
        bad = shifted(sig, k)
        with pytest.raises(V.VhodError, match="выравнивание"):
            V.proverit(_w(tmp_path, bad, f"s{k}.parquet"), ref=sig.loc[bad.index], prices=px)
    bad = shifted(sig)
    V.proverit(_w(tmp_path, bad), ref=sig.loc[bad.index], prices=None)  # prices=None — проверка выключена (мутация)
    assert V.alignment_errors(V.alignment(bad, px))  # диагностика без отключения ловит


def _w(tmp, df, name="p.parquet"):
    p = Path(tmp) / name
    df.to_parquet(p, index=False)
    return p


def test_original_passes_and_numbers_recorded():
    vp, info = V.proverit(V.ORIGINAL)
    a = info["выравнивание"]
    assert a["sigma_h1"]["лаги"] == {-1: 15, 0: 1, 1: 1} and a["sigma_h1"]["поздних"] == 2
    assert a["sigma_h5"]["лаги"] == {-3: 2, -2: 1, -1: 14} and a["sigma_h22"]["поздних"] == 0
    shifted_vp = shifted(vp)  # исходный файл со сдвигом +1 день — отказ на реальных ценах
    assert V.alignment_errors(V.alignment(shifted_vp, V.read_prices()))


# --- rc отказа для каждого вида нарушения входа (CLI целиком, ничего не записано) ------------------------------------
@pytest.fixture(scope="module")
def orig():
    return V.read_clipped(V.ORIGINAL)[0]


def _bad(o):
    r = o.copy()
    w = r[(r.date >= "2021-01-01") & (r.date < "2021-03-01")]  # внутри окна проверки 2020 … 27.02.2026
    ix = w[w.ticker == "MGNT"].index[10]
    nan = r.copy(); nan.loc[w[w.ticker == "VTBR"].index[20], "sigma_h5"] = np.nan
    return {"нет столбца": r.drop(columns="sigma_h5"), "тип date": r.assign(date=r.date.dt.strftime("%Y-%m-%d")),
            "тип sigma": r.assign(sigma_h1=1), "тип ticker": r.assign(ticker=1), "нет бумаги": r[r.ticker != "LKOH"],
            "дыра": r.drop(ix), "новый NaN": nan, "σ=0": r.assign(sigma_h1=0.0), "σ<0": r.assign(sigma_h1=-r.sigma_h1),
            "дисперсия": r.assign(sigma_h22=r.sigma_h22 ** 2), "годовая σ": r.assign(sigma_h5=r.sigma_h5 * np.sqrt(252)),
            "дубли": pd.concat([r, r.iloc[:3]]), "время суток": r.assign(date=r.date + pd.Timedelta(hours=3)),
            "сдвиг +1 день": shifted(r)}


VIOLATIONS = ["нет столбца", "тип date", "тип sigma", "тип ticker", "нет бумаги", "дыра", "новый NaN", "σ=0", "σ<0",
              "дисперсия", "годовая σ", "дубли", "время суток", "сдвиг +1 день"]


@pytest.mark.parametrize("name", VIOLATIONS)
def test_every_input_violation_gives_rc2_and_writes_nothing(name, orig, tmp_path):
    bad = _bad(orig)[name]
    out = tmp_path / "o"
    with pytest.raises(SystemExit) as e:
        CLI.main(["--prognozy", str(_w(tmp_path, bad)), "--vyhod", str(out)])
    assert e.value.code == 2 and not out.exists()


def test_rc2_in_real_process(orig, tmp_path):
    r = run_cli("--prognozy", str(_w(tmp_path, shifted(orig))), "--vyhod", str(tmp_path / "o"))
    assert r.returncode == 2 and "выравнивание" in r.stderr and not (tmp_path / "o").exists()
