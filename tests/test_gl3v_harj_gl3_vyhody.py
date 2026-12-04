"""HARJ-GLAVA3: выходы на реальных рядах `K11.Jl15`. Числа файлов равны НЕЗАВИСИМОМУ пересчёту (numpy, без функций пакета); годовые числа 2017–2025 равны `ITOG2/GODA.csv`; тест 2019 — отдельный прогон, не срез общего ряда;
`--check` ничего не пишет, ловит изменённый и отсутствующий файл; неизвестный флаг — отказ без записи. Тесты пропускаются, пока выходы не собраны (`--out`)."""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_gl3 import g3_komanda as KM, g3_konst as K, g3_obshie as OB, g3_ohrana as O, g3_vyhod as V

pytestmark = pytest.mark.skipif(not (K.DOCS / "T3_2.csv").exists(), reason="выходы ещё не собраны (`--out`)")


def rd(name: str) -> pd.DataFrame:
    return pd.read_csv(K.DOCS / name, comment="#")


def series(h: int) -> pd.DataFrame:
    d = pd.read_parquet(K.RYADY / f"HARJ_{K.SEL_ID}_h{h}.parquet")
    return d[d["rv"] > 0]


def qlike(d: pd.DataFrame) -> np.ndarray:
    r = d["rv"].to_numpy() / d["f"].to_numpy()
    return r - np.log(r) - 1.0


def m17_indep(d: pd.DataFrame) -> float:
    """Независимо: среднее по бумагам среднего QLIKE бумаги."""
    return float(np.mean([qlike(g).mean() for _, g in d.groupby("ticker")]))


@pytest.fixture(scope="module")
def built():
    return V.assemble()


def test_table_32_years_equal_independent_recompute_and_goda():
    t = rd("T3_2.csv")
    goda = pd.read_csv(K.GODA_ITOG2, comment="#")
    for h in K.HORIZONS:
        d = series(h)
        yr = d["date"].dt.year  # год — по дате прогноза
        for y in K.YEARS:
            g = d[yr == y]
            row = t[(t["h"] == h) & (t["строка"] == str(y))].iloc[0]
            assert row["qlike_m17"] == pytest.approx(m17_indep(g), rel=1e-12) and row["qlike_pul"] == pytest.approx(qlike(g).mean(), rel=1e-12) and row["n_строк"] == len(g)
            gr = goda[(goda["h"] == h) & (goda["год"] == str(y))].iloc[0]
            assert row["qlike_m17"] == pytest.approx(gr["по_бумагам_М17_года"], rel=1e-12) and row["qlike_pul"] == pytest.approx(gr["по_годам_пул_года"], rel=1e-12)
        full = t[(t["h"] == h) & t["строка"].str.contains("М17 full")].iloc[0]
        nine = t[(t["h"] == h) & t["строка"].str.contains("девять")].iloc[0]
        yrs = d[yr.between(2017, 2025)]
        assert full["qlike_m17"] == pytest.approx(m17_indep(yrs), rel=1e-12) == pytest.approx(K.CONTROL_FULL[h], abs=5e-7)
        assert nine["qlike_pul"] == pytest.approx(np.mean([qlike(yrs[yr == y]).mean() for y in K.YEARS]), rel=1e-12)
        assert nine["qlike_m17"] == pytest.approx(np.mean([m17_indep(yrs[yr == y]) for y in K.YEARS]), rel=1e-12)
        assert full["n_строк"] == nine["n_строк"] == len(yrs)


def test_row_2026_counts_independent_and_not_in_averages():
    """Строк 2026 = 17 · (дат 2026 года на бумагу − h): независимо по датам панели; строка 2026 не входит в средние."""
    p = O.read_panel()
    n26 = p[(p["ticker"] == "SBER") & (p["date"].dt.year == 2026)]["date"]
    assert n26.max() == K.LIMIT
    t = rd("T3_2.csv")
    for h in K.HORIZONS:
        r = t[(t["h"] == h) & t["строка"].str.startswith("январь")].iloc[0]
        assert r["n_строк"] == 17 * (len(n26) - h)
        nine = t[(t["h"] == h) & t["строка"].str.contains("девять")].iloc[0]
        mean9 = np.mean([t[(t["h"] == h) & (t["строка"] == str(y))]["qlike_m17"].iloc[0] for y in K.YEARS])
        assert nine["qlike_m17"] == pytest.approx(mean9, rel=1e-12)
        ser = pd.read_parquet(K.OUT / V.SERIES.format(h=h))
        assert len(ser) == r["n_строк"] and ser["date"].min().year == 2026 and ser["tp"].max() <= K.LIMIT and (ser["step"] == 2026).all()
        assert r["qlike_pul"] == pytest.approx(qlike(ser[ser["rv"] > 0]).mean(), rel=1e-12)


def test_table_38_and_36_equal_independent_recompute():
    """ИЗМЕНЕНО (задание 04.12, п. 1): основные строки 3.8 — на общих ключах семи моделей (MET_SPEC п. 3), а не на собственных ключах HAR-J; собственные ключи — справочные строки (прежние ожидания)."""
    t8, t6 = rd("T3_8.csv").set_index("показатель"), rd("T3_6.csv").set_index("показатель")
    ck = OB.common_keys()
    for h in K.HORIZONS:
        own = series(h)
        own = own[own["date"].dt.year.between(2017, 2025)]
        d = own[pd.MultiIndex.from_arrays([own["date"], own["ticker"]]).isin(ck[h])]
        e = d["rv"].to_numpy() - d["f"].to_numpy()
        eo = own["rv"].to_numpy() - own["f"].to_numpy()
        col = f"h{h}"
        assert len(d) == len(ck[h]) == t8.loc["строк (общие ключи семи моделей, rv > 0)", col] < len(own) == t8.loc["строк, собственные ключи HAR-J (rv > 0)", col]
        assert t8.loc["RMSE × 10⁴", col] == pytest.approx(1e4 * np.sqrt(np.mean(e ** 2)), rel=1e-12)
        assert t8.loc["MAE × 10⁴", col] == pytest.approx(1e4 * np.mean(np.abs(e)), rel=1e-12)
        assert t8.loc["QLIKE (М17 full)", col] == pytest.approx(m17_indep(d), rel=1e-12) != pytest.approx(t6.loc["QLIKE М17 full (итог, по бумагам)", col], rel=1e-6)
        assert t8.loc["справочно, собственные ключи HAR-J: RMSE × 10⁴", col] == pytest.approx(1e4 * np.sqrt(np.mean(eo ** 2)), rel=1e-12)
        assert t8.loc["справочно, собственные ключи HAR-J: MAE × 10⁴", col] == pytest.approx(1e4 * np.mean(np.abs(eo)), rel=1e-12)
        assert t8.loc["справочно, собственные ключи HAR-J: QLIKE (М17 full)", col] == pytest.approx(m17_indep(own), rel=1e-12) == pytest.approx(t6.loc["QLIKE М17 full (итог, по бумагам)", col], rel=1e-12)
        assert t8.loc["RMSE × 10⁴", col] > t8.loc["MAE × 10⁴", col] > 0  # корень не потерян
        assert t6.loc["цель", col] == K.FULL_GOAL[h] and t6.loc["было (оригинал диссертации)", col] == K.ORIG_FULL[h]


def test_test2019_is_separate_run_not_slice():
    t = rd("T3_1_3_3_3_5.csv")
    for h in K.HORIZONS:
        z = pd.read_parquet(K.T2019_DIR / f"{K.SEL_ID}.T2019_h{h}.parquet")
        assert set(z["anchor"]) == {"test2019"}
        z19 = z[(z["date"].dt.year == 2019) & (z["rv"] > 0)]
        sep = m17_indep(z19)
        full = series(h)
        slice19 = m17_indep(full[full["date"].dt.year == 2019])
        for tab in ("3.1", "3.3", "3.5"):
            r = t[(t["таблица"] == tab) & t["показатель"].str.startswith("QLIKE М17, тест 2019")].iloc[0]
            assert r[f"h{h}"] == pytest.approx(sep, rel=1e-12) == pytest.approx(K.CONTROL_TEST[h], abs=5e-7)
            assert abs(r[f"h{h}"] - slice19) > 1e-5  # срез общего ряда — другое число (мутант отличим)
        ref = t[t["показатель"].str.startswith("справочно: 2019 как срез")].iloc[0]
        assert ref[f"h{h}"] == pytest.approx(slice19, rel=1e-12)
        val = t[t["показатель"].str.startswith("валидация 2018")].iloc[0]
        assert val[f"h{h}"] == pytest.approx(m17_indep(z[(z["date"].dt.year == 2018) & (z["rv"] > 0)]), rel=1e-12)


def snapshot() -> dict:
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for r in (K.DOCS, K.OUT) for p in sorted(r.rglob("*")) if p.is_file()}


def test_check_passes_and_writes_nothing(capsys):
    before = snapshot()
    assert V.check() == 0
    assert "check: ок" in capsys.readouterr().out
    assert snapshot() == before


def test_check_catches_changed_and_missing_file(tmp_path, monkeypatch, capsys):
    shutil.copytree(K.DOCS, tmp_path / "G")
    monkeypatch.setattr(K, "DOCS", tmp_path / "G")
    assert V.check() == 0
    f = tmp_path / "G" / "T3_8.csv"
    f.write_text(f.read_text(encoding="utf-8").replace("RMSE × 10⁴", "RMSE × 10³", 1), encoding="utf-8")
    assert V.check() == 1 and "T3_8.csv не равен пересборке" in capsys.readouterr().out
    (tmp_path / "G" / "T3_2.csv").unlink()
    assert V.check() == 1 and "T3_2.csv не равен пересборке" in capsys.readouterr().out


def test_git_line_not_compared_but_inputs_line_is(tmp_path, monkeypatch, capsys):
    shutil.copytree(K.DOCS, tmp_path / "G")
    monkeypatch.setattr(K, "DOCS", tmp_path / "G")
    f = tmp_path / "G" / "T3_6.csv"
    txt = f.read_text(encoding="utf-8").splitlines()
    f.write_text("\n".join(ln.replace("# git:", "# git: x") if ln.startswith("# git:") else ln for ln in txt) + "\n", encoding="utf-8")
    assert V.check() == 0  # другой git sha (коммит) — не расхождение
    f.write_text("\n".join(ln.replace("# входы (sha256): ", "# входы (sha256): 0") if ln.startswith("# входы") else ln for ln in txt) + "\n", encoding="utf-8")
    assert V.check() == 1 and "T3_6.csv" in capsys.readouterr().out  # другой хэш входа — расхождение


def test_cli_unknown_flag_refused_without_writing(capsys):
    before = snapshot()
    assert KM.main(["--freeze"]) == 2 and KM.main([]) == 2
    assert "использование" in capsys.readouterr().out
    assert snapshot() == before


def test_assemble_controls(built):
    c = built["ctl"]
    assert c["панель_последняя_дата"] == "2026-02-03" and c["GODA"]["макс_расхождение"] < 1e-12 and max(c["якорь_2025_макс_отн"].values()) < 1e-12
    assert all(v["max_date"] <= "2024-12-31" and v["max_tp"] <= "2025-12-31" for v in c["якорь_2026"].values())
    assert {h: len(d) for h, d in built["series"].items()} == {1: 442, 5: 374, 22: 85}
    assert O.code_sha() in built["files"]["T3_2.csv"]
