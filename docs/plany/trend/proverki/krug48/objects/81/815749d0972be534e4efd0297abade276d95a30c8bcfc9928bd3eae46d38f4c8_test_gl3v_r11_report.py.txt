"""Р8-R11: исправление по VERIFY_C12 — версия V2 отчётов C12 (`C12_DEV_V2.md`, `C12_FULL_V2*`): роли h5 по (126), вырожденный к1, HS22s/HS22ss хуже B0 на full.

Записанные `C12_DEV.md`, `C12_FULL.md` не перезаписываются (класс № 230 а). Известные ответы — на синтетике; мутанты: формулировка «к1 вырожден» при невырожденном ряде, потеря знака «хуже B0», неоднозначная строка таблицы ролей."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.t4c12 import rep12, repf12v2 as V2
from models_v2.gl3v.t4c9 import rep9 as R9

DOC = Path(__file__).resolve().parents[1] / "docs/otchety/gl3v/T4/C12"


def _tl(c1k_equal: bool = True, hs: float = 0.8073) -> dict:
    yrs = pd.DataFrame({"year": [2017, 2018], "B0": [0.3, 0.4], "F": [0.29, 0.39], "C1k": [0.3, 0.4] if c1k_equal else [0.3, 0.41]})
    t1 = {"m17": {"B0": 0.3488, "F": 0.3449, "C1k": 0.3488 if c1k_equal else 0.3490}, "years": yrs}
    t5 = {"m17": {"B0": 0.6228, "F5s": 0.6204}, "m17_part": {"B0": 1.0, "F5s": 0.99}}
    t22 = {"m17": {"B0": 0.8069, "HS22s": hs, "HS22ss": 0.8074}, "m17_part": {"B0": 1.1665, "HS22s": 1.1678, "HS22ss": 1.1675}}
    return {1: t1, 5: t5, 22: t22}


def _sts() -> pd.DataFrame:
    rows = [dict(h=5, ours=o, role="точная", model=m, base=f"{m}-b", adv_pct=0.5, dm_hln=1.0, p1=0.2, p_holm=1.0, p_boot=0.3, status="не подтверждена", adv_part_pct=-1.0, p1_part=0.7)
            for o in ("F5c (B0)", "F5s") for m in ("HAR-J", "XGBoost", "LightGBM")]
    return pd.DataFrame(rows)


def test_k1_degenerate_known_answer_and_mutation():
    assert V2.k1_degenerate(_tl()[1]) and not V2.k1_degenerate(_tl(False)[1])
    c2 = {"n": 19, "block": 22, "p": 0.05, "n_le": 0}
    assert "вырожден" in V2.k1_extra(_tl()[1], c2) and "сдвиг 252" in V2.k1_extra(_tl()[1], c2)
    with pytest.raises(ValueError):
        V2.k1_extra(_tl(False)[1], c2)  # мутант: формулировка «вырожден» при невырожденном ряде печататься не должна


def test_h22_worse_than_b0_sign_known_answer():
    s = "\n".join(V2.h22_lines(_tl()))
    assert s.count("**хуже B0**") == 2 and "+0.050 %" in s and "+0.062 %" in s  # 100·(0,8073/0,8069 − 1) и 100·(0,8074/0,8069 − 1)
    assert "**лучше B0**" in "\n".join(V2.h22_lines(_tl(hs=0.8000)))  # мутант «всегда хуже» ловится


def test_role_row_must_be_unique():
    st = _sts()
    assert len(V2.h5_lines(st)) == 6
    with pytest.raises(ValueError):
        V2.h5_lines(pd.concat([st, st.iloc[[0]]]))  # дубль строки таблицы ролей — отказ, не первая попавшаяся
    with pytest.raises(ValueError):
        V2.h5_lines(st.iloc[1:])


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_v2_files_exist_h5_roles_by_126_and_old_report_untouched():
    full, old = (DOC / "C12_FULL_V2.md").read_text(encoding="utf-8"), (DOC / "C12_FULL.md").read_text(encoding="utf-8")
    sec = full[full.index("## Исправление по VERIFY_C12"):]
    assert "T1c10.E1" in sec and "T2S2.D1" in sec and "T2U.Kv.r2" not in full.split("## h = 5")[1].split("## h = 22")[0]  # точные h5 по (126), не роли R9
    assert "не подтверждена" in sec and "хуже B0" in sec and "вырожден" in sec
    assert "T2U.Kv.r2" in old and "## Исправление по VERIFY_C12" not in old  # записанный отчёт не переписан
    assert "вырожден" in (DOC / "C12_DEV_V2.md").read_text(encoding="utf-8") and "## Исправление по VERIFY_C12" in (DOC / "C12_DEV_V2.md").read_text(encoding="utf-8")


def test_sync_refuses_overwrite_of_recorded_report(tmp_path):
    p = DOC / "C12_FULL.md"
    before = _sha(p)
    assert R9.sync({"C12_FULL.md": "иное содержимое"}, False, DOC) == ["C12_FULL.md"] and _sha(p) == before


def test_check_v2_reads_only_and_is_green(capsys):
    names = ["C12_DEV_V2.md", "C12_FULL_V2.md", "C12_FULL_V2.csv", "C12_FULL_V2_STATS.csv", "C12_FULL_V2_TICK.csv", "C12_FULL_V2_YEARS.csv"]
    before = {n: (_sha(DOC / n), (DOC / n).stat().st_mtime_ns) for n in names}
    rep12.main(["--check", "v2"])
    assert before == {n: (_sha(DOC / n), (DOC / n).stat().st_mtime_ns) for n in names}
    with pytest.raises(SystemExit):
        rep12.main(["--check", "v3"])  # неизвестный аргумент — отказ без записи
