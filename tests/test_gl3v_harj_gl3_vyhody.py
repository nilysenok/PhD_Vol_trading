"""HARJ-GLAVA3: выходы на реальных рядах. Блок 11 (06.12.2026): базовая — `K14.L6250.J5-6-8-10-12.W62.U125` (пакет `GLAVA3/`, ряды `CENTR/KANDIDAT`); `K11.Jl15` — строка сравнения (пакет `SRAVN_K11/`, ряды `SRAVN_K11` в `data/regen`).
Каждое утверждение прежнего теста проверяется для обеих версий: числа файлов равны НЕЗАВИСИМОМУ пересчёту (numpy, без функций пакета); годовые числа 2017–2025 равны `GODA.csv` версии; тест 2019 — отдельный прогон, не срез общего ряда;
ряды 2026 — даты и цели не позже 03.02.2026; `--check` ничего не пишет, ловит изменённый и отсутствующий файл, сверяет строку входов; неизвестный флаг — отказ без записи. Тесты пропускаются, пока выходы не собраны (`--out`)."""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_gl3 import g3_baza as GB, g3_komanda as KM, g3_konst as K, g3_obshie as OB, g3_ohrana as O, g3_versiya as GV
from models_v2.gl3v.harj_itog2 import i2_b11 as B, i2_vers_info as VI

NEW, OLD = B.BASE, B.OLD
SRAVN = K.ROOT / "docs/plany/harj/SRAVN_K11"
PACK = {NEW: {"docs": K.DOCS, "rows": B.DATA[NEW], "goda": K.GODA_ITOG2}, OLD: {"docs": SRAVN, "rows": B.DATA[OLD], "goda": SRAVN / "DVIZHOK_K11/GODA.csv"}}
pytestmark = pytest.mark.skipif(not (K.DOCS / "T3_2.csv").exists() or not (SRAVN / "T3_2.csv").exists(), reason="выходы ещё не собраны (`--out`)")
VIDS = pytest.mark.parametrize("vid", [NEW, OLD])


def rd(vid: str, name: str) -> pd.DataFrame:
    return pd.read_csv(PACK[vid]["docs"] / name, comment="#")


def series(vid: str, h: int) -> pd.DataFrame:
    d = pd.read_parquet(K.RYADY / f"HARJ_{vid}_h{h}.parquet")
    return d[d["rv"] > 0]


def control(vid: str, key: str, h: int) -> float:
    """Контрольное число версии: K11.Jl15 — константы задания пакета; базовая — запись круга 14 (`CENTR/K14/STUPENI.csv`, шесть знаков)."""
    return (K.CONTROL_FULL if key == "full" else K.CONTROL_TEST)[h] if vid == OLD else float(VI.stupeni(vid)[f"{'full' if key == 'full' else 'test2019'}_h{h}"])


def qlike(d: pd.DataFrame) -> np.ndarray:
    r = d["rv"].to_numpy() / d["f"].to_numpy()
    return r - np.log(r) - 1.0


def m17_indep(d: pd.DataFrame) -> float:
    """Независимо: среднее по бумагам среднего QLIKE бумаги."""
    return float(np.mean([qlike(g).mean() for _, g in d.groupby("ticker")]))


@VIDS
def test_table_32_years_equal_independent_recompute_and_goda(vid):
    t = rd(vid, "T3_2.csv")
    goda = pd.read_csv(PACK[vid]["goda"], comment="#")
    for h in K.HORIZONS:
        d = series(vid, h)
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
        assert full["qlike_m17"] == pytest.approx(m17_indep(yrs), rel=1e-12) == pytest.approx(control(vid, "full", h), abs=5e-7)
        assert nine["qlike_pul"] == pytest.approx(np.mean([qlike(yrs[yr == y]).mean() for y in K.YEARS]), rel=1e-12)
        assert nine["qlike_m17"] == pytest.approx(np.mean([m17_indep(yrs[yr == y]) for y in K.YEARS]), rel=1e-12)
        assert full["n_строк"] == nine["n_строк"] == len(yrs)


@VIDS
def test_row_2026_counts_independent_and_not_in_averages(vid):
    """Строк 2026 = 17 · (дат 2026 года на бумагу − h): независимо по датам панели; строка 2026 не входит в средние; ряды 2026 версии — даты и цели не позже 03.02.2026."""
    p = O.read_panel()
    n26 = p[(p["ticker"] == "SBER") & (p["date"].dt.year == 2026)]["date"]
    assert n26.max() == K.LIMIT
    t = rd(vid, "T3_2.csv")
    for h in K.HORIZONS:
        r = t[(t["h"] == h) & t["строка"].str.startswith("январь")].iloc[0]
        assert r["n_строк"] == 17 * (len(n26) - h)
        nine = t[(t["h"] == h) & t["строка"].str.contains("девять")].iloc[0]
        mean9 = np.mean([t[(t["h"] == h) & (t["строка"] == str(y))]["qlike_m17"].iloc[0] for y in K.YEARS])
        assert nine["qlike_m17"] == pytest.approx(mean9, rel=1e-12)
        ser = pd.read_parquet(PACK[vid]["rows"] / f"{vid}.Y2026_h{h}.parquet")
        assert len(ser) == r["n_строк"] and ser["date"].min().year == 2026 and ser["tp"].max() <= K.LIMIT and ser["date"].max() <= K.LIMIT and (ser["step"] == 2026).all()
        assert r["qlike_pul"] == pytest.approx(qlike(ser[ser["rv"] > 0]).mean(), rel=1e-12)


@VIDS
def test_table_38_and_36_equal_independent_recompute(vid):
    """ИЗМЕНЕНО (задание 04.12, п. 1): основные строки 3.8 — на общих ключах семи моделей (MET_SPEC п. 3), а не на собственных ключах HAR-J; собственные ключи — справочные строки (прежние ожидания)."""
    t8, t6 = rd(vid, "T3_8.csv").set_index("показатель"), rd(vid, "T3_6.csv").set_index("показатель")
    ck = OB.common_keys()
    for h in K.HORIZONS:
        own = series(vid, h)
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


@VIDS
def test_test2019_is_separate_run_not_slice(vid):
    t = rd(vid, "T3_1_3_3_3_5.csv")
    for h in K.HORIZONS:
        z = pd.read_parquet(PACK[vid]["rows"] / f"{vid}.T2019_h{h}.parquet")
        assert set(z["anchor"]) == {"test2019"}
        z19 = z[(z["date"].dt.year == 2019) & (z["rv"] > 0)]
        sep = m17_indep(z19)
        full = series(vid, h)
        slice19 = m17_indep(full[full["date"].dt.year == 2019])
        for tab in ("3.1", "3.3", "3.5"):
            r = t[(t["таблица"] == tab) & t["показатель"].str.startswith("QLIKE М17, тест 2019")].iloc[0]
            assert r[f"h{h}"] == pytest.approx(sep, rel=1e-12) == pytest.approx(control(vid, "test", h), abs=5e-7)
            assert abs(r[f"h{h}"] - slice19) > 1e-5  # срез общего ряда — другое число (мутант отличим)
        ref = t[t["показатель"].str.startswith("справочно: 2019 как срез")].iloc[0]
        assert ref[f"h{h}"] == pytest.approx(slice19, rel=1e-12)
        val = t[t["показатель"].str.startswith("валидация 2018")].iloc[0]
        assert val[f"h{h}"] == pytest.approx(m17_indep(z[(z["date"].dt.year == 2018) & (z["rv"] > 0)]), rel=1e-12)


def snapshot() -> dict:
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for r in (K.DOCS, K.OUT, SRAVN) for p in sorted(r.rglob("*")) if p.is_file()}


def test_check_passes_and_writes_nothing(capsys):
    before = snapshot()
    assert GB.check() == 0  # базовая K14.W62
    assert "check: ок" in capsys.readouterr().out
    assert GV.check(OLD, PACK[OLD]["rows"], PACK[OLD]["docs"]) == 0  # строка сравнения K11.Jl15 — той же сверкой по её рядам
    assert "check: ок" in capsys.readouterr().out
    assert snapshot() == before


@VIDS
def test_check_catches_changed_and_missing_file(vid, tmp_path, monkeypatch, capsys):
    shutil.copytree(PACK[vid]["docs"], tmp_path / "G")
    check = (lambda: GB.check()) if vid == NEW else (lambda: GV.check(OLD, PACK[OLD]["rows"], tmp_path / "G"))
    if vid == NEW:
        monkeypatch.setattr(K, "DOCS", tmp_path / "G")
    assert check() == 0
    f = tmp_path / "G" / "T3_8.csv"
    f.write_text(f.read_text(encoding="utf-8").replace("RMSE × 10⁴", "RMSE × 10³", 1), encoding="utf-8")
    assert check() == 1 and "T3_8.csv" in capsys.readouterr().out
    (tmp_path / "G" / "T3_2.csv").unlink()
    assert check() == 1 and "T3_2.csv" in capsys.readouterr().out


@VIDS
def test_git_line_not_compared_but_inputs_line_is(vid, tmp_path, monkeypatch, capsys):
    """Строка git не сравнивается, sha кода и строка входов — сравниваются (базовая: шапка `GLAVA3/` несёт `# git:` и sha кода, возвращено К8). Пакет строки сравнения `SRAVN_K11/` строк git не несёт: проверяется строка входов."""
    shutil.copytree(PACK[vid]["docs"], tmp_path / "G")
    f = tmp_path / "G" / "T3_6.csv"
    txt = f.read_text(encoding="utf-8")
    lines = txt.splitlines()
    assert any(ln.startswith("# входы (sha256): ") for ln in lines)
    if vid == NEW:  # прежний тест (027964b2c): строка git не сравнивается; sha кода — в шапке и участвует в сверке
        monkeypatch.setattr(K, "DOCS", tmp_path / "G")
        assert any(ln.startswith("# git: ") for ln in lines) and f"# код harj_gl3 (sha256 g3_*.py): {O.code_sha()}" in lines
        f.write_text("\n".join(ln.replace("# git:", "# git: x") if ln.startswith("# git:") else ln for ln in lines) + "\n", encoding="utf-8")
        assert GB.check() == 0  # другой git sha (коммит) — не расхождение
        f.write_text("\n".join(ln.replace("# код harj_gl3 (sha256 g3_*.py): ", "# код harj_gl3 (sha256 g3_*.py): 0") if ln.startswith("# код harj_gl3") else ln for ln in lines) + "\n", encoding="utf-8")
        assert GB.check() == 1 and "T3_6.csv" in capsys.readouterr().out  # другой sha кода — расхождение
        f.write_text(txt, encoding="utf-8")
    else:
        assert not [ln for ln in lines if ln.startswith("# git")]  # пакет строки сравнения шапки git не несёт
    check = (lambda: GB.check()) if vid == NEW else (lambda: GV.check(OLD, PACK[OLD]["rows"], tmp_path / "G"))
    assert check() == 0
    f.write_text("\n".join(ln.replace("# входы (sha256): ", "# входы (sha256): 0") if ln.startswith("# входы") else ln for ln in txt.splitlines()) + "\n", encoding="utf-8")
    assert check() == 1 and "T3_6.csv" in capsys.readouterr().out  # другой хэш входа — расхождение


def test_cli_unknown_flag_refused_without_writing(capsys):
    before = snapshot()
    assert KM.main(["--freeze"]) == 2 and KM.main([]) == 2
    assert "использование" in capsys.readouterr().out
    assert snapshot() == before


@pytest.fixture(scope="module")
def built():
    return GB.assemble()


@VIDS
def test_assemble_controls(vid, built):
    """Прежние контроли сборки: последняя дата панели; годовые числа равны GODA; якорь 2026 — ряды версии не позже 03.02.2026, цели не позже 03.02.2026, строк {442, 374, 85}; файлы пакета равны сборке."""
    p = O.read_panel()
    assert str(p["date"].max().date()) == "2026-02-03"
    t = rd(vid, "T3_2.csv")
    g = pd.read_csv(PACK[vid]["goda"], comment="#")
    for h in K.HORIZONS:
        for y in K.YEARS:
            a, b = t[(t["h"] == h) & (t["строка"] == str(y))].iloc[0], g[(g["h"] == h) & (g["год"] == str(y))].iloc[0]
            assert abs(a["qlike_m17"] - b["по_бумагам_М17_года"]) < 1e-12  # GODA: макс. расхождение < 1e-12
    z = {h: pd.read_parquet(PACK[vid]["rows"] / f"{vid}.Y2026_h{h}.parquet") for h in K.HORIZONS}
    assert all(d["date"].max() <= K.LIMIT and d["tp"].max() <= K.LIMIT for d in z.values())
    assert {h: len(d) for h, d in z.items()} == {1: 442, 5: 374, 22: 85}
    files = built["files"] if vid == NEW else GV.assemble(OLD, PACK[OLD]["rows"])["files"]
    assert set(files) == {"T3_2.csv", "T3_1_3_3_3_5.csv", "T3_6.csv", "T3_8.csv", "GLAVA3.md"}
    assert all((PACK[vid]["docs"] / n).read_bytes() == txt.encode("utf-8") for n, txt in files.items())
    if vid == NEW:  # пакет базовой отдаёт контроли сборки (`ctl`), как прежний `V.assemble` (027964b2c): строки git и sha кода — в шапке
        c = built["ctl"]
        assert c["панель_последняя_дата"] == "2026-02-03" and c["GODA"]["макс_расхождение"] < 1e-12 and max(c["якорь_2025_макс_отн"].values()) < 1e-12
        assert all(v["max_date"] <= "2024-12-31" and v["max_tp"] <= "2025-12-31" for v in c["якорь_2026"].values())
        assert max(v["max_отн"] for v in c["якорь_2026_против_ряда"].values()) < 1e-12
        assert {h: v["строк"] for h, v in c["якорь_2026_против_ряда"].items()} == {1: 442, 5: 374, 22: 85}
        assert all(abs(v["расчёт"] - v["CENTR"]) <= 5e-7 for v in c["контрольные_числа"].values())
        assert O.code_sha() in built["files"]["T3_2.csv"]
