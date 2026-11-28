"""Р4-STATKL: Ж1 называет версию и КЛ базы столбцами `base_id`, `base_kl`; М17 базы Ж1 (full) равен М17 версии в манифесте FIX с её КЛ (дефект 1 `VERIFY_R4C.md`)."""
from __future__ import annotations

import csv

import pytest

from models_v2.gl3v.stat import final, final_rows as R, ni_fix, series as S

OUT = S.STAT


def zh1() -> list:
    with open(OUT / "FINAL_ZH1.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_zh1_has_base_version_columns_equal_to_manifest():
    rows = [r for r in zh1() if r["window"] == "full"]
    assert len(rows) == 9 and "base_id" in rows[0] and "base_kl" in rows[0]
    for r in rows:
        v = ni_fix.most_accurate(int(r["h"]), r["model"] if "model" in r else r["base"].split(":")[0])
        assert (r["base_id"], r["base_kl"]) == (v["series_id"], v["kl"]) and r["base"] == f"{r['base'].split(':')[0]}: {v['series_id']} ({v['kl']})"


def test_zh2_columns_unchanged():
    i = final.C_ROW.index("base") + 1
    assert "base_id" not in final.C_ROW and final.C_ROW1 == final.C_ROW[:i] + ["base_id", "base_kl"] + final.C_ROW[i:]


@pytest.mark.parametrize("h", (1, 5, 22))
@pytest.mark.parametrize("model", R.BASES)
def test_zh1_m17_base_equals_manifest_m17_full_of_the_version(h, model):
    """База Ж1 на full — М17 версии из манифеста (с КЛ); LightGBM h22 — full-файл `OVERRIDE`."""
    v = ni_fix.most_accurate(h, model)
    rows = [r for r in zh1() if r["window"] == "full" and r["h"] == str(h) and r["base"].startswith(f"{model}:")]
    assert len(rows) == 1 and rows[0]["base_id"] == v["series_id"] and rows[0]["base_kl"] == v["kl"]
    m = v["numbers"].get("m17_full")
    assert m is not None
    assert abs(float(rows[0]["m17_base"]) - m) < 3e-3, (h, model, rows[0]["m17_base"], m)  # на ключах пары (общих с гибридом) М17 чуть отличается от М17 на своих ключах
