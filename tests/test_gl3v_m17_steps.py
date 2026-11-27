"""Р3-M17ALL: `m17_steps` и `m17_steps_src` — имена файлов, зёрна, окна, известный ответ М17, отказы, мутанты (monkeypatch, без правки модулей)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.common import m17_steps as S  # noqa: E402
from models_v2.gl3v.common import m17_steps_src as SRC  # noqa: E402

TK = [f"T{k:02d}" for k in range(17)]
YEARS = range(2017, 2022)


def frame(ratio: float, tickers=TK, years=YEARS, n=3) -> pd.DataFrame:
    """Лента: на бумагу-год n дней; прогноз f = rv / ratio, потеря = r − ln r − 1 при r = ratio."""
    rows = []
    for t in tickers:
        for y in years:
            for j in range(n):
                rows.append((pd.Timestamp(year=y, month=3, day=1 + j), t, 0.001 * (1 + j), 0.001 * (1 + j) / ratio))
    return pd.DataFrame(rows, columns=["date", "ticker", "rv", "f"])


def loss(r: float) -> float:
    return r - math.log(r) - 1


def spec(tmp: Path, seeds=(None,), h=1, sid="X.s") -> SRC.Spec:
    return SRC.Spec(sid, h, "T9", [(s, tmp / f"{sid}_{s}.parquet") for s in seeds])


def run(frames: dict, seeds, strict=lambda L, h: L, **kw):
    sp = spec(Path("."), seeds)
    loader = lambda p: frames[p.name]  # noqa: E731
    return S.series_rows(sp, {}, {}, strict, loader)


def test_parse_names():
    p = SRC.parse
    assert p("T3.K1.h22.s43.parquet") == ("T3.K1", 22, 43)
    assert p("T2-X0_h5_s42.parquet") == ("T2-X0", 5, 42)
    assert p("T1-C1-K0_h1.parquet") == ("T1-C1-K0", 1, None)
    assert p("T3.S1e.h22.es.s42.parquet") == ("T3.S1e.es", 22, 42)  # тег .es остаётся в id: это другой ряд
    assert p("M7-GJRNOW-full.parquet") is None and p("T1-C1-K0_h1.key") is None and p("T3-FULL.h1.s42.json") is None
    assert p("T1-C1-K0_h2.parquet") is None  # h вне 1/5/22


def test_discover_groups_seeds_skips_later_and_marks_pkl(tmp_path):
    t = tmp_path / "T2"
    t.mkdir()
    for n in ("A_h5_s42.parquet", "A_h5_s43.parquet", "A_h1_s42.parquet", "T1-C3B-X_h5.parquet", "KAL.x_h5.parquet", "C1_unit_h1_C.pkl", "A_h5.key"):
        (t / n).write_bytes(b"")
    got = {(s.id, s.h): (len(s.files), s.reason) for s in SRC.merged(SRC.discover(tmp_path, ("T2",)))}
    assert got[("A", 5)] == (2, "") and got[("A", 1)] == (1, "")
    assert not any(k[0].startswith(("T1-C3B", "KAL")) for k in got)  # ряды следующих листов — не прежние циклы
    assert got[("C1_unit", 1)][0] == 0 and "без ключей" in got[("C1_unit", 1)][1]


def test_columns_prefer_f_over_F_and_need_both():
    d = pd.DataFrame({"y": [1.0], "f": [1.0], "F": [9.0], "date": [1], "ticker": ["a"]})
    assert SRC.columns(d) == ("y", "f")
    assert SRC.columns(pd.DataFrame({"y": [1.0], "F": [1.0]})) == ("y", "F")
    assert SRC.columns(pd.DataFrame({"zz": [1.0]})) == (None, None)


def test_known_answer_m17_and_seeds_average_losses_not_forecasts():
    rows, skipped = run({"X.s_42.parquet": frame(2.0), "X.s_43.parquet": frame(0.5)}, (42, 43))
    r = {x["window"]: x for x in rows}
    want = (loss(2.0) + loss(0.5)) / 2  # среднее потерь зёрен (как в m17_table), не потеря среднего прогноза
    assert r["dev"]["status"] == "ок" and r["dev"]["n_tickers"] == 17 and r["dev"]["n_seeds"] == 2
    assert r["dev"]["M17"] == pytest.approx(want, abs=1e-12) and r["dev"]["D1"] == pytest.approx(want, abs=1e-12)
    assert "full" not in r and skipped == 1  # годы 2022–2025 нет: окно full пропущено по покрытию, не строкой с нулём


def test_sixteen_tickers_gives_reason_without_m17():
    rows, _ = run({"X.s_None.parquet": frame(2.0, TK[:16])}, (None,))
    assert rows[0]["status"].startswith("М17 не считается") and rows[0]["M17"] is None and rows[0]["D1"] is None and rows[0]["n_tickers"] == 16


def test_full_window_needs_all_nine_years_and_dev_does_not_see_2022():
    f = frame(2.0, years=range(2017, 2026))
    rows, skipped = run({"X.s_None.parquet": f}, (None,), strict=lambda L, h: L[L["year"] <= 2021])
    r = {x["window"]: x for x in rows}
    assert set(r) == {"dev", "full"} and skipped == 0
    assert r["dev"]["n_rows"] == 17 * 5 * 3 and r["full"]["n_rows"] == 17 * 9 * 3


def test_strict_applies_to_dev_only_not_full():
    f = frame(2.0, years=range(2017, 2026))
    drop = lambda L, h: L[L["ticker"] != "T00"]  # noqa: E731 — строгий срез, который теряет бумагу
    r = {x["window"]: x for x in run({"X.s_None.parquet": f}, (None,), strict=drop)[0]}
    assert r["dev"]["n_tickers"] == 16 and r["dev"]["M17"] is None  # dev идёт через `strict`
    assert r["full"]["n_tickers"] == 17 and r["full"]["M17"] is not None  # full — без среза


def test_mutation_loss_of_mean_forecast_instead_of_mean_of_losses_is_caught():
    """Мутант «зёрна усредняются по прогнозу»: f = среднее f зёрен → другая потеря; ответ теста его не принимает."""
    a, b = frame(2.0), frame(0.5)
    mean_f = a.assign(f=(a["f"] + b["f"]) / 2)
    r_mut = run({"X.s_None.parquet": mean_f}, (None,))[0][0]["M17"]
    r_ok = run({"X.s_42.parquet": a, "X.s_43.parquet": b}, (42, 43))[0][0]["M17"]
    assert abs(r_mut - r_ok) > 1e-3 and r_ok == pytest.approx((loss(2.0) + loss(0.5)) / 2, abs=1e-12)


def test_unreadable_and_duplicate_keys_become_reason_rows(tmp_path):
    dup = pd.concat([frame(2.0), frame(2.0)])
    rows, _ = run({"X.s_None.parquet": dup}, (None,))
    assert len(rows) == 1 and "не лента прогнозов" in rows[0]["status"] and rows[0]["M17"] is None
    p = tmp_path / "Z_h1.parquet"
    pd.DataFrame({"date": ["2018-01-02"], "ticker": ["a"], "a": [1]}).to_parquet(p)
    rows, _ = S.series_rows(SRC.Spec("Z", 1, "T9", [(None, p)]), {}, {})  # настоящий загрузчик
    assert "нет столбцов цели/прогноза" in rows[0]["status"] and rows[0]["M17"] is None


def test_series_with_f_equal_rv_is_flagged():
    f = frame(1.0)  # f ≡ rv: потеря 0 везде
    r = run({"X.s_None.parquet": f}, (None,))[0][0]
    assert r["M17"] == pytest.approx(0.0, abs=1e-12) and "содержит цель" in r["note"]
    assert run({"X.s_None.parquet": frame(2.0)}, (None,))[0][0]["note"] == ""


def test_series_not_covering_any_window_gets_one_reason_row():
    rows, skipped = run({"X.s_None.parquet": frame(2.0, years=(2018, 2019))}, (None,))
    assert len(rows) == 1 and rows[0]["window"] == "—" and "не покрывает" in rows[0]["status"] and skipped == 0


def test_reestr_lookup_and_accepted():
    idx = {"T3.C2": ("T3", "2", "dev"), "T1-C1-K1": ("T1", "1", "dev")}
    assert SRC.reestr_of("T3c2.C2p5", idx)[0] == idx["T3.C2"] and SRC.reestr_of("T3.C2p5", idx)[0] == idx["T3.C2"]
    assert SRC.reestr_of("T3.C3p5", idx)[0] is None  # родитель только у сетки C2
    assert SRC.reestr_of("T1-C1-K1.es", idx)[0] == idx["T1-C1-K1"] and SRC.reestr_of("nope", idx)[1] == "нет в реестре по имени"
    acc = SRC.accepted_map()
    assert SRC.accepted("T1-C1-K1", 5, acc).startswith("ступень принята") and SRC.accepted("T1-FULL-FINAL", 1, acc).startswith("итог цепочки")
    assert SRC.accepted("T3c3.F3", 22, acc).startswith("итоговый ряд") and SRC.accepted("T2-X0", 5, acc) == "не определено машинно"


def test_cli_rejects_unknown_argument_without_writing(capsys):
    before = {p: p.stat().st_mtime for p in (S.CSV, S.MD)}
    assert S.main(["--help"]) == 2 and S.main([]) == 2
    assert {p: p.stat().st_mtime for p in (S.CSV, S.MD)} == before


def test_check_is_read_only_and_matches_files():
    before = {p: p.read_bytes() for p in (S.CSV, S.MD)}
    assert S.cmd_check() == 0
    assert {p: p.read_bytes() for p in (S.CSV, S.MD)} == before


def test_real_table_one_row_per_window_and_no_fake_m17():
    d = pd.read_csv(S.CSV, dtype={"M17": float})
    assert not d.duplicated(["team", "id", "h", "window"]).any()
    assert d.loc[d["status"] != "ок", "M17"].isna().all() and d.loc[d["status"] == "ок", "M17"].notna().all()
    assert (d.loc[d["status"] == "ок", "n_tickers"] == 17).all()
