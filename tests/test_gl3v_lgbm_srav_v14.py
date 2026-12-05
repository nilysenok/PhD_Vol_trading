"""В14-ITOG, сравнение с HAR-J: окна 2017–2021 и по годам, ряд по зёрнам (H5-7.SREZ), итоговые версии в таблице; известные ответы — файлы ворот, README HAR-J, независимый счёт DM.

Прежние строки SRAV_HARJ.csv не меняются: четыре версии × три окна закреплены числами прежнего выпуска (до В14-ITOG).
"""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd
import pytest
from test_gl3v_lgbm_srav import naive_dm, synth  # noqa: E402  (тесты лежат в одном каталоге; независимый DM циклами)

from models_v2.gl3v.lgbm_itog import refs
from models_v2.gl3v.lgbm_srav import calc, readers, spec
from models_v2.gl3v.lgbm_srav.spec import SravError

SRAV = spec.SRAV_DIR / "SRAV_HARJ.csv"
NEW = spec.FINAL_IDS


def _rows() -> list:
    if not SRAV.exists():
        pytest.skip("SRAV_HARJ.csv ещё не собран")
    return list(csv.DictReader(open(SRAV, encoding="utf-8", newline="")))


def _pair(seed_a=1, seed_b=2):
    a, b = synth(seed_a), synth(seed_b)
    b["rv"] = a["rv"]
    b["f"] = a["rv"] * np.exp(np.random.default_rng(3).normal(0.05, 0.3, len(a)))
    return a, b


# ---------- окна ----------

def test_windows_table_keeps_old_three_and_adds_subperiod_and_each_year():
    assert list(spec.ALL_WINDOWS)[:3] == ["full", "2022–2025", "2019"] and {k: spec.ALL_WINDOWS[k] for k in spec.WINDOWS} == spec.WINDOWS
    assert spec.ALL_WINDOWS["2017–2021"] == (2017, 2018, 2019, 2020, 2021) and len(spec.ALL_WINDOWS) == 12
    assert sorted(y for k, (y, *rest) in spec.ALL_WINDOWS.items() if k.isdigit() and not rest) == list(range(2017, 2026))


@pytest.mark.parametrize("window", ["2017–2021", "2022", "2017"])
def test_new_windows_dm_equals_independent_calc(window):
    a, b = _pair()
    L = calc.pair_L([a], b)
    Lw = L[L["year"].isin(list(spec.ALL_WINDOWS[window]))].reset_index(drop=True)
    r = calc.window_row(L, spec.ALL_WINDOWS[window], 5)
    dm, p1, p2 = naive_dm(Lw, 5)
    assert r["dm_hln"] == pytest.approx(dm, rel=1e-9) and r["p1"] == pytest.approx(p1, rel=1e-9) and r["p2"] == pytest.approx(p2, rel=1e-9)
    assert r["T"] == Lw["date"].nunique()


def test_window_mutant_shifted_years_is_caught():
    a, b = _pair()
    L = calc.pair_L([a], b)
    good, bad = calc.window_row(L, spec.ALL_WINDOWS["2017–2021"], 1), calc.window_row(L, (2017, 2018, 2019, 2020), 1)   # мутант: без 2021
    assert good["T"] > bad["T"] and good["m17_lgbm"] != bad["m17_lgbm"] and good["dm_hln"] != bad["dm_hln"]


def test_compare_returns_one_row_per_window_in_table_order():
    a, b = _pair()
    rows, _ = calc.compare([a], b, 1)
    assert [r["window"] for r in rows] == list(spec.ALL_WINDOWS)


# ---------- ряд по зёрнам ----------

def _seed_file(tmp_path, dates):
    d = pd.DataFrame({"date": pd.to_datetime(dates), "ticker": "A", "rv": 1.0, "tp": pd.to_datetime(dates)})
    for s, k in zip(spec.SEEDS, (1.0, 2.0, 3.0)):
        d[f"F_s{s}"], d[f"G_s{s}"], d[f"w_s{s}"] = 10.0, k, 0.5
    p = tmp_path / "s5.parquet"
    d.to_parquet(p)
    return p


def _row(p):
    return {"id": "V", "h": 5, "src": "session_seeds", "series_id": "sha256:" + readers.sha256(p), "path": p.name}


def test_seed_reader_takes_version_columns_one_frame_per_seed_and_mutants_are_caught(tmp_path, monkeypatch):
    p = _seed_file(tmp_path, ["2025-12-30", "2026-03-02", "2026-04-10"])
    frames, files = readers.load_lgbm(_row(p), tmp_path, tmp_path)
    assert [float(f["f"].iloc[0]) for f in frames] == [1.0, 2.0, 3.0] and all(len(f) == 1 for f in frames) and files[0][1] == readers.sha256(p)   # G_s*, не F_s* (= 10)
    monkeypatch.setattr(spec, "SEED_PREFIX", "F_s")                                                    # мутант: прочитана база вместо версии
    assert [float(f["f"].iloc[0]) for f in readers.load_lgbm(_row(p), tmp_path, tmp_path)[0]] == [10.0] * 3
    monkeypatch.undo()
    orig = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda path, **kw: orig(path, **{k: v for k, v in kw.items() if k != "filters"}))   # мутант: без предиката даты
    with pytest.raises(SravError, match="2026-03-02"):
        readers.load_lgbm(_row(p), tmp_path, tmp_path)
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: pytest.fail("файл читался при чужом sha"))
    with pytest.raises(SravError, match="sha256"):
        readers.load_lgbm(_row(p) | {"series_id": "sha256:" + "0" * 64}, tmp_path, tmp_path)


def test_seed_loss_is_mean_of_seed_losses_known_answer():
    a, b = _pair()
    seeds = []
    for k in (0.9, 1.0, 1.3):
        s = a.copy()
        s["f"] = s["rv"] * k
        seeds.append(s)
    L = calc.pair_L(seeds, b)
    q = lambda r: r - np.log(r) - 1
    want = np.mean([q(1 / k) for k in (0.9, 1.0, 1.3)])                                               # r = rv / f = 1 / k, одинаково во всех строках
    assert L["a"].to_numpy() == pytest.approx(np.full(len(L), want), rel=1e-12)
    one = calc.pair_L([seeds[0]], b)
    assert abs(float(one["a"].mean()) - want) > 1e-4                                                  # мутант: одно зерно вместо среднего — другое число


# ---------- итоговые версии в таблице ----------

def test_old_rows_unchanged_known_numbers_of_previous_release():
    by = {(r["id"], r["window"]): r for r in _rows()}
    for key, col, want in ((("H1-5.VOL", "full"), "p1", 0.0299235), (("H1-5.VOL", "full"), "diff_pct", -25.338383775), (("UPR8.LG5.GF175", "full"), "m17_harj", 0.725221122),
                           (("H22-11.ENS", "2022–2025"), "diff_pct", 4.08), (("H22-18.ENSK1", "2019"), "p1", 0.0357), (("H22-18.ENSK1", "full"), "m17_lgbm", 0.847455691)):
        assert float(by[key][col]) == pytest.approx(want, abs=6e-5 if col == "p1" else 6e-3 if want == 4.08 else 5e-7), key


def test_new_versions_present_with_all_windows_and_known_m17():
    rows = _rows()
    for v in NEW:
        mine = {r["window"]: r for r in rows if r["id"] == v}
        assert list(mine) == list(spec.ALL_WINDOWS), v
        full = mine["full"]
        assert abs(float(full["m17_lgbm"]) - refs.vorota(v)["m17_full"]) <= 1e-9, v                   # известный ответ: VOROTA_REZULTAT
        for r in mine.values():
            assert float(r["diff_pct"]) == pytest.approx(100 * (float(r["m17_lgbm"]) / float(r["m17_harj"]) - 1), abs=1e-6)
    harj = {int(r["h"]): float(r["m17_harj"]) for r in rows if r["id"] in NEW and r["window"] == "full"}
    assert harj == {1: pytest.approx(0.488425, abs=5e-7), 5: pytest.approx(0.725221, abs=5e-7), 22: pytest.approx(0.882, abs=5e-7)}      # README ветки HAR-J


def test_years_sum_to_full_in_dates_and_rows_for_every_version():
    rows = _rows()
    for v in dict.fromkeys(r["id"] for r in rows):
        mine = {r["window"]: r for r in rows if r["id"] == v}
        assert sum(int(mine[str(y)]["T"]) for y in spec.YEARS) == int(mine["full"]["T"]), v           # даты года не пересекаются
        assert sum(int(mine[str(y)]["n_rows"]) for y in spec.YEARS) == int(mine["full"]["n_rows"]) == 39488, v
        assert int(mine["2017–2021"]["n_rows"]) + int(mine["2022–2025"]["n_rows"]) == 39488, v


def test_subperiod_m17_equals_itog_table_for_new_versions():
    """М17 2017–2021 / 2022–2025 версии в сравнении с HAR-J = в таблице итога (те же 39 488 строк): два независимых пути к одному числу."""
    p = spec.REPO / "docs/plany/lgbm/itog/ITOG_FINAL.csv"
    if not p.exists():
        pytest.skip("ITOG_FINAL.csv не собран")
    itog = {r["version"]: r for r in csv.DictReader(open(p, encoding="utf-8", newline=""))}
    for r in _rows():
        if r["id"] in NEW and r["window"] in ("2017–2021", "2022–2025"):
            col = "m17_2017_2021" if r["window"] == "2017–2021" else "m17_2022_2025"
            assert float(r["m17_lgbm"]) == pytest.approx(float(itog[r["id"]][col]), abs=2e-9), (r["id"], r["window"])


def test_final_ids_follow_old_four_in_versions_list():
    ids = [v["id"] for v in spec.versions()]
    assert ids[:4] == ["H1-5.VOL", "UPR8.LG5.GF175", "H22-11.ENS", "H22-18.ENSK1"] and tuple(ids[4:]) == NEW and len(ids) == 8
