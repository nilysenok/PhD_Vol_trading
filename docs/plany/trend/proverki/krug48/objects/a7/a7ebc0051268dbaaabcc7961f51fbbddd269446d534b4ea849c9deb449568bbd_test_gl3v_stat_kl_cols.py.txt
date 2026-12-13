"""Р4-STATKL: Ж1 называет версию и КЛ базы столбцами `base_id`, `base_kl`; М17 базы Ж1 (full) равен М17 версии в манифесте FIX с её КЛ (дефект 1 `VERIFY_R4C.md`)."""
from __future__ import annotations

import csv
import json

import pytest

from models_v2.gl3v.stat import final, final_rows as R, ni_fix, series as S

OUT = S.STAT


def exact_of(h: int, model: str) -> dict:
    """Версия базы Ж1 — с ролью «точная» в манифесте FIX (читается из json, не из `ni_fix`): после R6 «точная» не всегда наиболее точная по dev ((92) п. 3)."""
    d = json.loads((S.ROOT / f"docs/otchety/gl3v/FIX/FIX_h{h}.json").read_text(encoding="utf-8"))
    got = [v for v in d["versions"] if v["model"] == model and v["role"] == "exact"]
    assert len(got) == 1, (h, model)
    return got[0]


def zh1() -> list:
    with open(OUT / "FINAL_ZH1.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_zh1_has_base_version_columns_equal_to_manifest():
    rows = [r for r in zh1() if r["window"] == "full"]
    assert len(rows) == 9 and "base_id" in rows[0] and "base_kl" in rows[0]
    for r in rows:
        v = exact_of(int(r["h"]), r["model"] if "model" in r else r["base"].split(":")[0])
        assert (r["base_id"], r["base_kl"]) == (v["series_id"], v["kl"]) and r["base"] == f"{r['base'].split(':')[0]}: {v['series_id']} ({v['kl']})"


def test_zh2_columns_unchanged():
    i = final.C_ROW.index("base") + 1
    assert "base_id" not in final.C_ROW and final.C_ROW1 == final.C_ROW[:i] + ["base_id", "base_kl"] + final.C_ROW[i:]


@pytest.mark.parametrize("h", (1, 5, 22))
@pytest.mark.parametrize("model", R.BASES)
def test_zh1_m17_base_equals_manifest_m17_full_of_the_version(h, model):
    """База Ж1 на full — М17 версии из манифеста (с КЛ); LightGBM h22 — full-файл `OVERRIDE`."""
    v = exact_of(h, model)
    rows =[r for r in zh1() if r["window"] == "full" and r["h"] == str(h) and r["base"].startswith(f"{model}:")]
    assert len(rows) == 1 and rows[0]["base_id"] == v["series_id"] and rows[0]["base_kl"] == v["kl"]
    m = v["numbers"].get("m17_full")
    assert m is not None
    assert abs(float(rows[0]["m17_base"]) - m) < 3e-3, (h, model, rows[0]["m17_base"], m)  # на ключах пары (общих с гибридом) М17 чуть отличается от М17 на своих ключах
