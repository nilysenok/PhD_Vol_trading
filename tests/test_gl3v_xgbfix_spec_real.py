"""Лист С (X-003): реальные ряды и записанные csv — независимая пересборка D1 / М17 печатного ряда без модулей xgbfix, G1/G2, цель y, ячейки гиперпараметров, `--check`, отказ на опечатке."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common.data import ROOT
from models_v2.gl3v.xgbfix import spec_run

DIR = ROOT / "docs/plany/xgb/spec"
WF = ROOT / "moex_volatility/results/final/data/predictions_walkforward"
PARAMS = ROOT / "moex_volatility/models/xgboost"
DOCX = {"max_depth": (3, 8), "n_estimators": (500, 2000), "learning_rate": (0.01, 0.1), "subsample": (0.7, 0.9), "colsample_bytree": (0.5, 0.8),
        "min_child_weight": (5, 50), "reg_alpha": (0.0, 1.0), "reg_lambda": (0.0, 5.0)}  # таблица 2.6 (docx), столбец XGBoost — как в ISHODNYE.md


def T():
    return spec_run.read_tables()


def printed_independent(h):
    d = pd.read_parquet(WF / f"xgboost_h{h}_annual.parquet", filters=[("date", "<=", pd.Timestamp("2025-12-31"))])
    d = d[d["rv_actual"] > 0]
    r = d["rv_actual"] / d["rv_pred"]
    d = d.assign(q=r - np.log(r) - 1, y=d["date"].dt.year)
    return d


@pytest.mark.parametrize("h,d1_print", [(1, 0.400), (5, 0.956), (22, 1.127)])
def test_d1_of_printed_series_independent_matches_print_and_csv(h, d1_print):
    d = printed_independent(h)
    d1 = d.groupby("y")["q"].mean().loc[2017:2025].mean()
    m17 = d.groupby("ticker")["q"].mean().mean()
    assert abs(d1 - d1_print) <= 0.001  # G1: допуск 0,001
    row = T()["S2_ITOG"].query("spec == 'orig' and h == @h").iloc[0]
    assert row.D1 == pytest.approx(d1, abs=1e-9) and row.M17 == pytest.approx(m17, abs=1e-9) and row.n_rows == len(d)
    assert printed_independent(h)["date"].max() <= pd.Timestamp("2025-12-31")


def test_g2_current_m17_four_digits():
    I = T()["S2_ITOG"]
    for k, h, v in spec_run.G2_EXPECT:
        assert round(float(I.query("spec == @k and h == @h")["M17"].iloc[0]), 4) == v


def test_y_same_everywhere():
    y = T()["S0_Y"]
    assert len(y) >= 11 and (y["share_equal"] == 1.0).all() and (y["max_abs"] == 0.0).all() and (y["n_common"] == 39492).all()


def test_hyper_cells_independent_count_and_every_cell_has_source():
    g = T()["S1_GIPERPARAMETRY"]
    assert not g["source_value"].isna().any() and not g["source_docx"].isna().any()
    out = 0
    for h in (1, 5, 22):
        p = json.load(open(PARAMS / f"params_h{h}.json"))
        for k, (lo, hi) in DOCX.items():
            ok = lo <= p[k] <= hi
            row = g.query("h == @h and parameter == @k").iloc[0]
            assert float(row["value"]) == pytest.approx(p[k]) and row["in_docx"] == ("да" if ok else "нет")
            out += not ok
    assert out == int(((g["in_docx"] == "нет") & g["parameter"].isin(DOCX)).sum()) == 10


def test_dm_main_six_rows_holm_and_p_relations():
    d = T()["S3_DM"]
    m = d[d["main"] == "да"]
    assert len(m) == 6 and set(zip(m["spec"], m["h"])) == {(s, h) for s in ("orig", "cur") for h in (1, 5, 22)}
    ok = m[np.isfinite(m["p_one"])]
    assert np.allclose(ok["p_rev"] + ok["p_one"], 1.0, atol=1e-12, rtol=0) and (ok["p_holm"] >= ok["p_one"] - 1e-15).all() and (ok["p_holm"] <= 1).all()
    assert ok["p_holm"].min() == pytest.approx(min(1.0, 6 * ok["p_one"].min()), abs=1e-12)  # наименьший p умножается на m = 6
    assert (np.sign(ok["rel_pct"]) == -np.sign(ok["dm_hln"])).all(), "XGBoost лучше (разница < 0) ⇔ статистика DM > 0"
    assert (d[d["main"] == "нет"]["p_holm"].isna()).all()


def test_check_is_readonly_and_green_and_typo_refused():
    snap = lambda: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DIR.iterdir()) if p.is_file()}  # noqa: E731
    before = snap()
    assert spec_run.check() == 0
    assert spec_run.main(["--chek"]) == 2 and spec_run.main([]) == 2 and spec_run.main(["--gate", "G0"]) == 2
    assert snap() == before, "проверка и отказ ничего не пишут"


def test_every_csv_listed_and_md_built_from_csv():
    from models_v2.gl3v.xgbfix import spec_md
    names = {p.stem for p in DIR.glob("S*.csv")} | {p.stem for p in DIR.glob("VHODY_SHA.csv")}  # VHODY_SHA — дополнение 04.12 (круг 2), имя по заданию
    assert names == set(spec_run.NAMES)
    assert (DIR / "SPEC_SRAVNENIE.md").read_text(encoding="utf-8") == spec_md.render(T())
    assert Path(DIR / "KLYUCH_CHISLA.md").read_text(encoding="utf-8") == spec_md.render_key(T())
