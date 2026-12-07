"""В33-RYADY: пакет рядов и потерь итоговых версий LightGBM. Схема, М17 из потерь = ворота, мутант «потеря h5 по среднему прогнозу зёрен», граница дат, приём повтора h1."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_nhry import bazovye, build, h1t19, losses, spec, sverka, t19a, y2026

HAVET = all((spec.OUT / n).exists() for n in t19a.data_files()) and (spec.DOCS / "BAZOVYE.csv").exists()
realt = pytest.mark.skipif(not HAVET, reason="h5 т2019 с дообучением и указатель не собраны (--t19a, --docs)")
HAVE26 = all((spec.OUT / n).exists() for n in y2026.data_files())
real26 = pytest.mark.skipif(not HAVE26, reason="ряды 2026 года не собраны (python3 -m models_v2.gl3v.lgbm_nhry.y2026 --build)")
HAVE = all((spec.OUT / f"{n}.parquet").exists() for k in build.KEYS for n in build.file_names(k).values()) and (spec.DOCS / "SHA256SUMS.txt").exists()
real = pytest.mark.skipif(not HAVE, reason="пакет рядов не собран (python3 -m models_v2.gl3v.lgbm_nhry --build)")


def _seeds(f_by_seed, rv=1.0, n=3) -> pd.DataFrame:
    rows = [{"ticker": "AAA", "date": pd.Timestamp("2019-01-03") + pd.Timedelta(days=i), "tp": pd.Timestamp("2019-01-10") + pd.Timedelta(days=i), "rv": rv, "seed": s, "f": f}
            for i in range(n) for s, f in zip(spec.SEEDS, f_by_seed)]
    return pd.DataFrame(rows)


def test_qlike_known_answers_and_rv_nonpositive_empty():
    q = losses.qlike_col([1.0, 2.0, 0.0, -1.0], [1.0, 1.0, 1.0, 1.0])
    assert q[0] == 0.0 and abs(q[1] - (2 - np.log(2) - 1)) < 1e-15
    assert np.isnan(q[2]) and np.isnan(q[3])


def test_h5_loss_is_mean_of_seed_losses_not_loss_of_mean_forecast():
    s = _seeds([0.5, 1.0, 2.0])
    mean_loss = losses.seed_loss(s, "f").iloc[0]
    geo = losses.geo_of_seeds(s, "f")
    assert abs(geo["f"].iloc[0] - 1.0) < 1e-12  # геометрическое среднее 0,5; 1; 2
    mutant = losses.qlike_col(geo["rv"], geo["f"])[0]
    assert mutant == 0.0 and mean_loss > 0.1 and abs(mean_loss - np.mean(losses.qlike_col([1, 1, 1], [0.5, 1.0, 2.0]))) < 1e-15


def test_poteri_schema_flags_and_m17_known_answer():
    tk = [f"T{i:02d}" for i in range(17)]
    d = pd.DataFrame([{"ticker": t, "date": pd.Timestamp("2017-01-03") + pd.Timedelta(days=i), "tp": pd.Timestamp("2017-01-04") + pd.Timedelta(days=i), "rv": 2.0 if i else 0.0, "f": 1.0}
                      for t in tk for i in range(4)])
    p = losses.poteri(losses.series(d, "V"))
    assert list(p.columns) == losses.SERIES_COLS + ["loss", "god", "v_m17", "tp_le_2025"]
    assert p["loss"].isna().sum() == 17 and not p.loc[p["rv"] <= 0, "v_m17"].any()  # rv = 0: потеря пуста, строка вне М17
    assert abs(losses.m17(p) - (2 - np.log(2) - 1)) < 1e-15


def test_m17_refuses_not_17_tickers():
    d = pd.DataFrame({"ticker": ["A"] * 3, "date": pd.to_datetime(["2017-01-03", "2017-01-04", "2017-01-05"]), "tp": pd.to_datetime(["2017-01-04", "2017-01-05", "2017-01-06"]), "rv": 1.0, "f": 1.0})
    with pytest.raises(ValueError):
        losses.m17(losses.poteri(losses.series(d, "V")))


def test_t2019_vm17_is_test_rows_only_and_val18_flag():
    base = {"ticker": "A", "tp": pd.Timestamp("2019-01-10"), "rv": 1.0, "f": 1.0}
    d = pd.DataFrame([{**base, "date": pd.Timestamp("2018-12-31")}, {**base, "date": pd.Timestamp("2019-01-03")}])
    p = losses.poteri(losses.series(d, "V", rol=True))
    assert list(p["rol"]) == ["val2018", "test2019"] and list(p["v_m17"]) == [False, True]
    assert list(p["v_val18"]) == [False, False]  # цель 10.01.2019 > 31.12.2018


def test_date_boundary_03_02_2026_passes_04_02_and_02_03_refused(tmp_path):
    ok = pd.DataFrame({"date": pd.to_datetime(["2026-02-03"]), "tp": pd.to_datetime(["2026-02-03"])})
    spec.check_limit(ok)
    for bad in ("2026-02-04", "2026-03-02"):
        with pytest.raises(RuntimeError):
            spec.check_limit(ok.assign(tp=pd.to_datetime([bad])))
        with pytest.raises(RuntimeError):
            spec.check_limit(ok.assign(date=pd.to_datetime([bad])))
    p = tmp_path / "x.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2026-02-03", "2026-02-04", "2026-03-02"]), "v": [1, 2, 3]}).to_parquet(p)
    assert list(spec.read(p)["v"]) == [1]  # предикат при чтении


def test_h1_rerun_acceptance_stops_on_mismatch(monkeypatch):
    monkeypatch.setattr(h1t19, "recorded", lambda vid: (0.2675700134, 0.3340575827))
    good = {"m17_test": 0.2675700134 + 5e-10, "m17_val2018": 0.3340575827, "n_test": 4284}
    assert abs(h1t19.accept("PO", good)["test"]) < 1e-9
    for bad in ({**good, "m17_test": 0.2675700134 + 2e-9}, {**good, "m17_val2018": 0.3340575827 - 2e-9}, {**good, "n_test": 4283}):
        with pytest.raises(RuntimeError, match="СТОП"):
            h1t19.accept("PO", bad)


@real
def test_m17_from_loss_files_equals_gate_numbers_six_digits():
    res = sverka.numbers(sverka.load_made())
    assert len(res) == 9
    for r in res:
        assert round(r["m17_A"], 6) == r["zapisano"], r["key"]
        assert abs(r["m17_A"] - r["m17_A_ryad"]) < 1e-12, r["key"]  # второй путь (lgbm_nhc.chtenie) даёт то же
        assert r["ok"], r["key"]


@real
def test_schema_of_all_files_and_row_counts():
    made = sverka.load_made()
    for key, m in made.items():
        cols = losses.SERIES_COLS + (["rol"] if key.startswith("T2019") else [])
        assert list(m["ser"].columns) == cols, key
        assert list(m["pot"].columns) == cols + ["loss", "god", "v_m17", "tp_le_2025"] + (["v_val18"] if key.startswith("T2019") else []), key
        assert not m["ser"].duplicated(["ticker", "date"]).any(), key
        assert m["ser"]["date"].max() <= spec.LIMIT and m["ser"]["tp"].max() <= spec.LIMIT, key
        assert (m["pot"]["v_m17"].sum() == 4284) if key.startswith("T2019") else m["pot"]["v_m17"].sum() > 39000
    assert (made["full_h1"]["ser"].shape[0], made["full_h5"]["ser"].shape[0]) == (39492, 39492)
    assert set(made["full_h5"]["seeds"]["seed"]) == set(spec.SEEDS) and made["T2019_h5"]["seeds"]["seed"].nunique() == 3


@real
def test_mutant_h5_loss_by_mean_forecast_is_caught_by_gate_check():
    made = sverka.load_made()
    m = made["full_h5"]
    mutant = m["pot"].assign(loss=losses.qlike_col(m["ser"]["rv"], m["ser"]["f"]))  # QLIKE геометрического среднего зёрен
    assert abs(losses.m17(mutant) - losses.m17(m["pot"])) > 1e-5  # числа различаются (≈ 9,7e-5 — в пятом знаке; допуск ворот 5e-7)
    made["full_h5"] = {**m, "pot": mutant}
    bad = [r["key"] for r in sverka.numbers(made) if not r["ok"]]
    assert bad == ["full_h5"]


@real
def test_sha256sums_match_files():
    lines = (spec.DOCS / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
    n0 = len(build.data_files())
    assert n0 == 2 * sum(len(build.file_names(k)) for k in build.KEYS) == 40
    assert len(lines) == n0 + (len(y2026.data_files()) if HAVE26 else 0) + (len(t19a.data_files()) if HAVET else 0)  # 40, затем 18 строк 2026 года, затем 6 строк h5 т2019 с дообучением
    assert [ln.split("  ", 1)[1] for ln in lines[:n0]] == build.data_files()
    for ln in lines:
        digest, name = ln.split("  ", 1)
        assert hashlib.sha256((spec.OUT / name).read_bytes()).hexdigest() == digest, name


@real
def test_docs_tables_not_wider_than_60():
    for name in ("README.md", "ZAPISKA_GIBRIDU.md", "KLYUCHI_HARJ.md", "BAZOVYE.md"):
        for ln in (spec.DOCS / name).read_text(encoding="utf-8").splitlines():
            if ln.startswith("|"):
                assert len(ln) <= 60, (name, ln)


# ---- В34-RYADY2: строки 05.01–03.02.2026 (ryady_2026/) ----

def _p26_fake(tmp_path, rows):
    """Подмена каталога P26: один h1-ряд с заданными (date, tp)."""
    d = pd.DataFrame([{"date": pd.Timestamp(a), "ticker": "AAA", "rv": 1.0, "tp": pd.Timestamp(b), "f": 1.0, "versiya": "H1-N.OBA.P", "seed_i": 0} for a, b in rows])
    d.to_parquet(tmp_path / "P26_h1.series.parquet", index=False)


def test_y2026_boundary_three_dates(tmp_path, monkeypatch):
    monkeypatch.setattr(y2026, "P26", tmp_path)
    _p26_fake(tmp_path, [("2026-02-03", "2026-02-03")])
    assert len(y2026.make("Y2026_h1")["ser"]) == 1  # 03.02.2026 проходит
    for bad in ("2026-02-04", "2026-03-02"):
        _p26_fake(tmp_path, [("2026-01-05", bad)])  # цель позже предела — отказ
        with pytest.raises(RuntimeError):
            y2026.make("Y2026_h1")
        _p26_fake(tmp_path, [("2026-01-05", "2026-01-06"), (bad, bad)])  # строка с датой позже предела не читается (предикат), остаётся одна
        assert len(y2026.make("Y2026_h1")["ser"]) == 1


def test_y2026_check_part_year_rules():
    one = pd.DataFrame({"date": pd.to_datetime(["2026-01-05"]), "tp": pd.to_datetime(["2026-01-06"])})
    y2026.check_part("Y2026_h1", one)
    with pytest.raises(RuntimeError):  # 2025 в файле 2026 года
        y2026.check_part("Y2026_h1", pd.concat([one, one.assign(date=pd.to_datetime(["2025-12-30"]))]))
    with pytest.raises(RuntimeError):  # строка 2026 года в файле full 2017–2025
        y2026.check_part("full_h1", one)
    y2026.check_part("full_h1", one.assign(date=pd.to_datetime(["2025-12-30"]), tp=pd.to_datetime(["2025-12-31"])))


def test_y2026_m17_known_answer_and_rv_zero_excluded():
    tk = [f"T{i:02d}" for i in range(17)]
    d = pd.DataFrame([{"ticker": t, "date": pd.Timestamp("2026-01-05") + pd.Timedelta(days=i), "tp": pd.Timestamp("2026-01-12") + pd.Timedelta(days=i), "rv": 2.0 if i else 0.0, "f": 1.0}
                      for t in tk for i in range(3)])
    p = losses.poteri(losses.series(d, "V"))
    assert not p["v_m17"].any() and not p["tp_le_2025"].any() and (p["god"] == 2026).all()
    assert abs(y2026.m17_2026(p) - (2 - np.log(2) - 1)) < 1e-15


@real26
def test_y2026_schema_counts_dates_flags():
    made = y2026.load_made()
    assert list(made) == ["Y2026_h1", "Y2026_h5", "Y2026_h22", "Y2026_h22k1"]
    for key, m in made.items():
        ser, pot = m["ser"], m["pot"]
        assert list(ser.columns) == losses.SERIES_COLS and list(pot.columns) == losses.SERIES_COLS + ["loss", "god", "v_m17", "tp_le_2025"], key
        assert not ser.duplicated(["ticker", "date"]).any() and ser["ticker"].nunique() == 17, key
        assert (ser["step"] == 2026).all() and (pot["god"] == 2026).all() and not pot["tp_le_2025"].any() and not pot["v_m17"].any(), key
        assert ser["date"].min() == pd.Timestamp("2026-01-05") and ser["date"].max() <= spec.LIMIT and ser["tp"].max() <= spec.LIMIT, key
        assert ser["versiya"].nunique() == 1 and ser["versiya"].iloc[0] == spec.GATES[y2026.KEYS[key][0]][2], key
        y2026.check_part(key, ser)
    assert [len(m["ser"]) for m in made.values()] == [442, 374, 85, 85]
    assert made["Y2026_h22"]["ser"]["date"].nunique() == 5 and set(made["Y2026_h5"]["seeds"]["seed"]) == set(spec.SEEDS)
    assert len(made["Y2026_h5"]["seeds"]) == 3 * 374


@real26
def test_y2026_m17_equals_recorded_six_digits_and_period_union():
    res = y2026.numbers(y2026.load_made(), sverka.load_made())
    assert [round(r["m17_2026"], 6) for r in res] == [0.481468, 0.503900, 0.555776, 0.555776]
    assert [round(r["period"], 6) for r in res] == [0.361103, 0.624366, 0.848211, 0.822459]
    for r in res:
        assert r["ok"] and r["tickers"] == 17 and abs(r["m17_2026"] - r["m17_route2"]) < 1e-12, r["key"]


@real26
def test_y2026_mutant_row_2026_in_full_file_is_caught():
    made, full = y2026.load_made(), sverka.load_made()
    row = made["Y2026_h1"]["ser"].iloc[[0]]
    with pytest.raises(RuntimeError):  # (1) отказ по году в файле full
        y2026.check_part("full_h1", pd.concat([full["full_h1"]["ser"], row], ignore_index=True))
    bad_pot = pd.concat([full["full_h1"]["pot"], made["Y2026_h1"]["pot"].assign(v_m17=True)], ignore_index=True)  # (2) строки 2026 года с флагом в full
    assert abs(losses.m17(bad_pot) - losses.m17(full["full_h1"]["pot"])) > 1e-4  # М17 2017–2025 сдвигается: проверка ворот краснеет
    full["full_h1"] = {**full["full_h1"], "pot": bad_pot}
    assert [r["key"] for r in sverka.numbers(full) if not r["ok"]] == ["full_h1"]
    assert [r["ok"] for r in y2026.numbers(made, full)][0] is False  # и сверка периода


@real26
def test_y2026_keys_equal_harj_y2026_and_no_overwrite():
    made = y2026.load_made()
    if (spec.HARJ.parent / "ryady_2026").exists():
        assert all(k["only_lgbm"] == k["only_harj"] == k["tp_diff"] == 0 for k in y2026.keys_harj26(made))
    with pytest.raises(FileExistsError):  # прежние файлы не перезаписываются
        y2026.write_all()


# ---- В36-PAKET: указатель базовых версий, h5 теста 2019 с дообучением ----

SUMS58_SHA = "07b22d74d9eab72afc93bcbca71354677fe82889a6fdeec113a8edf6a3e842a9"  # sha256 первых 58 строк SHA256SUMS.txt до В36 (замер 22:37 07.12.2026)


def _rows_fake(**kw) -> list:
    """Строки указателя без чтения файлов (для мутантов): те же роли и версии, М17 = записанные."""
    out = []
    for key, (role, name, goal, note) in bazovye.ROWS.items():
        out.append({"rol": kw.get("roles", {}).get(key, role), "nazvanie": name, "klyuch": key, "versiya": kw.get("vers", {}).get(key, bazovye.VERS[key]),
                    "fajl_ryada": "README.md", "fajl_poteri": "README.md", "cel": goal, "m17_A": bazovye.RECORDED[key], "m17_B": bazovye.RECORDED[key], "ogovorka": note})
    return out


def test_bazovye_validate_accepts_decision_and_mutant_h22_without_signal_is_caught():
    bazovye.validate(_rows_fake())
    swap = {"full_h22": bazovye.BASE, "full_h22k1": bazovye.COMP}  # мутант: базовой названа версия без сигнала
    with pytest.raises(ValueError):
        bazovye.validate(_rows_fake(roles=swap))
    with pytest.raises(ValueError):  # мутант: базовая h5 т2019 — вариант с дообучением
        bazovye.validate(_rows_fake(roles={"T2019_h5": bazovye.COMP, "T2019_h5A": bazovye.BASE}))
    assert [k for k, v in bazovye.ROWS.items() if v[0] == bazovye.BASE] == ["full_h1", "full_h5", "full_h22k1", "T2019_h1", "T2019_h5", "T2019_h22k1"]


def test_t19a_accept_stops_on_wrong_m17():
    p = losses.poteri(losses.series(pd.DataFrame([{"ticker": f"T{i:02d}", "date": pd.Timestamp("2019-01-03"), "tp": pd.Timestamp("2019-01-10"), "rv": 2.0, "f": 1.0} for i in range(17)]),
                                    "V", rol=True))
    with pytest.raises(RuntimeError, match="СТОП"):
        t19a.accept(p)


@realt
def test_bazovye_files_exist_m17_equals_loss_files_and_recorded():
    rs = bazovye.rows()
    bazovye.validate(rs)
    csv = pd.read_csv(spec.DOCS / "BAZOVYE.csv", dtype=str)
    assert list(csv["klyuch"]) == list(bazovye.ROWS) and list(csv["rol"]) == [v[0] for v in bazovye.ROWS.values()]
    base = csv[csv["rol"] == bazovye.BASE]
    assert "full_h22k1" in set(base["klyuch"]) and "full_h22" not in set(base["klyuch"]) and len(base) == 6
    for r, c in zip(rs, csv.itertuples()):
        p = pd.read_parquet(spec.REPO / r["fajl_poteri"])
        assert round(losses.m17(p, "A"), 6) == float(c.m17_A) == round(bazovye.RECORDED[r["klyuch"]], 6), r["klyuch"]
        assert round(losses.m17(p, "B"), 6) == float(c.m17_B), r["klyuch"]
        assert (spec.REPO / c.fajl_ryada).exists()
    assert float(csv.set_index("klyuch").loc["T2019_h5A", "m17_A"]) == 0.3773 or round(float(csv.set_index("klyuch").loc["T2019_h5A", "m17_A"]), 4) == 0.3773


@realt
def test_t19a_files_2019_only_seed_loss_and_json_number():
    m = t19a.load_made()
    assert len(m["ser"]) == 4284 and len(m["seeds"]) == 3 * 4284 and set(m["seeds"]["seed"]) == set(spec.SEEDS)
    assert (m["ser"]["date"].dt.year == 2019).all() and (m["ser"]["rol"] == "test2019").all() and m["ser"]["versiya"].eq(t19a.VERSIYA).all()
    assert m["ser"]["date"].max() <= spec.LIMIT and m["ser"]["tp"].max() <= spec.LIMIT
    assert abs(losses.m17(m["pot"]) - t19a.json_m17()) < 1e-9 and round(losses.m17(m["pot"]), 6) == 0.377300
    mutant = m["pot"].assign(loss=losses.qlike_col(m["ser"]["rv"], m["ser"]["f"]))  # потеря по геометрическому среднему зёрен — другое число
    assert abs(losses.m17(mutant) - losses.m17(m["pot"])) > 1e-6


@realt
def test_old_58_sums_unchanged_and_new_appended_after():
    raw = (spec.DOCS / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    assert hashlib.sha256(("\n".join(raw[:58]) + "\n").encode()).hexdigest() == SUMS58_SHA
    assert [ln.split("  ", 1)[1] for ln in raw[58:]] == t19a.data_files() and len(raw) == 64
    assert "BAZOVYE" not in "".join(raw)  # указатель — документ, не файл данных


@realt
def test_readme_and_zapiska_open_with_base_versions_and_say_fifth_opening():
    for name in ("README.md", "ZAPISKA_GIBRIDU.md"):
        txt = (spec.DOCS / name).read_text(encoding="utf-8")
        heads = [ln for ln in txt.splitlines() if ln.startswith("## ") or ln.startswith("**Версии")]
        assert heads[0] == "## Базовые версии", name
        assert "пятое открытие теста 2019" in txt and "правило выбора записано после просмотра годовых чисел 2019 года" in txt, name
        assert "0,3711" in txt and "0,3773" in txt and "0,8894" in txt and "0,851982" in txt, name
