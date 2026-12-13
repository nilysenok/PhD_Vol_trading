"""T1 цикл 11: сквозной прогон `run_dev` на синтетике (17 бумаг, dev целиком) во временных каталогах и изолированном реестре: таблицы, decision.json, ряды, отчёты, `--check` по снимку.
Реальные данные не читаются; боевой реестр не меняется."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from models_v2.gl3v.common import data, m17_extra, reestr
from models_v2.gl3v.t1c10 import c10_eng as E0
from models_v2.gl3v.t1c11 import c11_report as RP, c11_run as R, c11_spec as S, c11_tables as TB
from tests.gl3v_t1c11_helpers import panel_dev17

REAL = reestr.REESTR


@pytest.fixture(scope="module")
def pan():
    return panel_dev17()


@pytest.fixture(scope="module")
def done(pan, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("c11")
    mp = pytest.MonkeyPatch()
    base = E0.series22(pan, "B0", "dev")
    n = len(REAL.read_text(encoding="utf-8").splitlines()) if REAL.exists() else 0
    mp.setattr(R, "REG_PATH", tmp / "REESTR.csv")
    mp.setattr(R, "DEC", tmp / "decision.json")
    mp.setattr(S, "DOCS", tmp)
    mp.setattr(S, "OUT", tmp / "out")
    mp.setattr(R.s_calc, "panel", lambda scope: pan)
    mp.setattr(TB, "b0_frame", lambda scope: base)
    pr = data.pairs(pan, S.H)  # строгое окно dev — из синтетической панели, не из реальной
    pr = pr[(pr["y"] > 0) & (pr["date"].dt.year >= 2017) & (pr["tp"] <= data.CUT["dev"])]
    mp.setitem(m17_extra._KEYS, S.H, pd.MultiIndex.from_frame(pr[["date", "ticker"]]))
    assert R.main(["--reg"]) == 0 and R.main(["--dev"]) == 0
    yield tmp, n
    mp.undo()


def test_tables_decision_series_and_registry(done):
    tmp, n = done
    for f in ("dev_inputs.csv", "dev_variants.csv", "dev_draws.csv", "dev_years.csv", "dev_tick.csv", "dev_coef.csv", "dev_simp.csv", "dev_kl.csv", "dev_simp_years.csv", "dev_simp_tick.csv", "dev_reg.csv", "decision.json"):
        assert (tmp / f).exists(), f
    v = pd.read_csv(tmp / "dev_variants.csv").set_index("variant")
    assert set(S.SELECT + S.DIAG + ("J1b", "CL", "REF.KL6b")) <= set(v.index) and v.loc[list(S.SELECT), "p_perm"].notna().all()
    assert len(pd.read_csv(tmp / "dev_draws.csv")) == len(S.SELECT) * S.N_DRAWS and len(pd.read_csv(tmp / "dev_reg.csv")) == 22
    dec = json.loads((tmp / "decision.json").read_text(encoding="utf-8"))
    assert dec["code_sha"] == S.code_sha() and dec["nest"]["J1b_vs_c10"] == 0.0 and set(dec["select"]["accepted"]) <= set(S.SELECT)
    assert len(list((tmp / "out").glob("T1c11.*.dev.h22.parquet"))) >= 6
    rows = reestr.read(R.REG_PATH)
    assert sum(r["kind"] == "res" for r in rows) >= 20 and sum(r["kind"] == "reg" for r in rows) == 22
    assert (len(REAL.read_text(encoding="utf-8").splitlines()) if REAL.exists() else 0) == n  # боевой реестр не тронут


def test_window_direction_closed_sources_exist_and_no_new_window_series(done):
    import re

    from models_v2.gl3v.t1c11 import c11_text as TX
    tmp, _ = done
    paths = {x for _, src, _ in TX.CLOSED for x in re.findall(r"`([^`]+)`", src)}
    assert len(paths) >= 8 and all((S.ROOT / TX.SRC_ROOT / x).exists() for x in paths), sorted(x for x in paths if not (S.ROOT / TX.SRC_ROOT / x).exists())
    assert {"T1/C1/C1_DEV.md", "T1/S7/S7_CARD.md", "T1/C8/C8_DEV.md"} <= paths  # K4-R1…R5, EW2, EW4, G1, П23
    assert not [f for f in (tmp / "out").glob("*.parquet") if "window" in f.name.lower() or ".W" in f.name]  # ступень «длина окна» новых рядов не создаёт
    assert "T1/S7/S7_CARD.md" in TX.dev_text()


def test_report_write_check_and_checks_catch_substitution(done):
    tmp, _ = done
    assert RP.main(["--write"]) == 0 and RP.main(["--check"]) == 0
    before = {f.name: f.read_bytes() for f in tmp.iterdir() if f.is_file()}
    assert RP.main(["--check"]) == 0 and {f.name: f.read_bytes() for f in tmp.iterdir() if f.is_file()} == before  # `--check` ничего не пишет
    f = tmp / "C11_DEV.md"
    t = f.read_text(encoding="utf-8")
    assert "формула до" in t and "параметров" in t and "Закрытые направления" in t
    f.write_text(t.replace("| да |", "| нет |", 1) if "| да |" in t else t.replace("| нет |", "| да |", 1), encoding="utf-8")
    assert RP.main(["--check"]) == 1
    f.write_text(t, encoding="utf-8")
    d = pd.read_csv(tmp / "dev_variants.csv")
    d.loc[0, "M17"] += 0.01
    d.to_csv(tmp / "dev_variants.csv", index=False)
    assert RP.main(["--check"]) == 1  # таблица подменена — отчёт не сходится
    assert RP.main(["--chek"]) == 2 and RP.main([]) == 2
