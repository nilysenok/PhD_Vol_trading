"""LEST HJ5, Ж-348: записанные выходы V1 равны пересчёту из рядов (`v1.check` — только чтение), выбор — первая допущенная ступень с М17 full ≤ 0,7178, регистрация full раньше рядов,
ступеней выше выбранной на full нет, числа таблицы совпадают с независимыми источниками (FIX R14, прежние выходы В2, реестр). Ничего не считает и не пишет."""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.lest_hj5 import calc, out, spec as S, tab, v1

D = v1.outdir()
TB = out.read_csv(D / "TABLICA_VLADELTSU.csv")
OB = out.read_csv(D / "OBHOD.csv")


def test_outputs_equal_rebuild_from_series_and_registration_is_before_series():
    assert v1.check() == []


def test_choice_is_first_eligible_passing_gate_and_nothing_above_has_full():
    man = json.loads((D / "MANIFEST_V1.json").read_text())
    chosen = man["chosen"]
    ob = OB[OB["допущена_В1-Ж348"] == "да"].reset_index(drop=True)
    i = int(ob.index[ob["ступень"] == chosen][0])
    walked, above = ob.iloc[: i + 1], ob.iloc[i + 1:]
    assert chosen == TB.iloc[0]["ступень"] and i > 0
    assert (walked["ворота_full"].iloc[:-1] == "нет").all() and walked["ворота_full"].iloc[-1] == "да"
    assert float(walked["М17_full"].iloc[-1]) <= S.GATE < min(float(x) for x in walked["М17_full"].iloc[:-1])
    assert set(above.loc[above["М17_full"] != "не считался", "ступень"]) <= {"P3", "P5"}          # только ряды прежнего расчёта В2
    assert not above["источник_full"].fillna("").str.startswith("досчитан").any()


def test_table_numbers_equal_series_and_independent_sources():
    t = TB.set_index("ступень")
    sel = t.iloc[0]
    fr = calc.read_series(S.series_path(S.BY_NAME[sel.name], "full"))
    assert float(sel["М17_full"]) == pytest.approx(tab.m17_win(fr, "full"), abs=1e-6)
    assert float(sel["запас_к_цели_%"]) == pytest.approx(100 * (S.TARGET - float(sel["М17_full"])) / S.TARGET, abs=1e-3)           # М17 в таблице округлён до 6 знаков
    fix = {v["series_id"]: v["m17_full_raw"] for v in json.loads((S.ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json").read_text())["versions"] if "m17_full_raw" in v}
    assert float(t.loc["S1", "М17_full"]) == pytest.approx(fix["UPR11.HJ5.S1"], abs=1e-6)                      # нынешняя простая: ряд R14
    old = out.read_csv(S.RESULT / "STUPENI.csv").set_index("ступень")                                          # прежние выходы В2 не менялись
    for n in ("P5",):
        assert float(t.loc[n, "М17_dev"]) == pytest.approx(old.loc[n, "М17_dev"], abs=1e-6) and float(t.loc[n, "М17_full"]) == pytest.approx(old.loc[n, "М17_full"], abs=1e-6)
    assert t.loc["S1", "бумаг_хуже_S1_dev_из_17"] == 0 and t.loc["S1", "лет_хуже_S1_full_из_9"] == 0


def test_registry_has_full_pair_before_each_walked_series_and_result_equals_table():
    rows = reestr.read(reestr.REESTR)
    for name in OB.loc[OB["источник_full"].fillna("").str.startswith("досчитан"), "ступень"]:
        rid = f"LEST.V1.HJ5.{name}.full"
        reg = [r for r in rows if r["kind"] == "reg" and r["id"] == rid and r["scope"] == "full" and r["h"] == "5"]
        res = [r for r in rows if r["kind"] == "res" and r["id"] == rid]
        assert len(reg) == 1 and len(res) == 1 and reg[0]["code_sha"]
        p = S.series_path(S.BY_NAME[name], "full")
        assert datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds") >= reg[0]["time"]
        assert float(res[0]["qlike_dev"]) == pytest.approx(float(OB.loc[OB["ступень"] == name, "М17_full"].iloc[0]), abs=1e-6)
    assert pd.read_parquet(S.series_path(S.BY_NAME[TB.iloc[0]["ступень"]], "full"))["date"].max() <= pd.Timestamp(S.LAST_DATE)
