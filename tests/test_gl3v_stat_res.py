"""Р4-RES (толкование (67)): резерв гибрида — F последнего цикла (B0 из `T4/C4/C4_CARD.md`): h5 = HAR-C, h22 = LightGBM `T3c3.F3`; мутант «резерв h22 = HAR-J»."""
from pathlib import Path

import pytest

from models_v2.gl3v.stat import final_rows as FR
from models_v2.gl3v.stat import series as S
from models_v2.gl3v.stat import tek_rows as TR

ROOT = Path(__file__).resolve().parents[1]

CARD = """| h | H | X | L | B0 по FIX dev |
|---|---|---|---|---|
| 1 | `T1-FULL-FINAL` + КЛ1, 0,2836 | `T2-FULL` + КЛ2, 0,2850 | `T3c5.F2f`, 0,2781 | L |
| 5 | `T1-C3B-HARC-F` (HAR-C + КЛ1), 0,3708 | `T2U.Kv.r2` + КЛ1, 0,3802 | `US.L4` + КЛ1, 0,3742 | H |
| 22 | `T1-FULL-FINAL`, 0,5363 | `T2U.Kv`, 0,5522 | `T3c3.F3`, 0,5265 | L |
"""


def test_reserve_h22_is_f_of_cycle_4_lightgbm():
    assert TR.reserve(22) == ("T3c3.F3", "KL0", "LightGBM")  # (67): не HAR-J FINAL
    assert TR.reserve(5) == ("T1-C3B-HARC-F", "KL1", "HAR-C")


def test_reserve_is_derived_from_card_not_constant(tmp_path, monkeypatch):
    p = tmp_path / "C4_CARD.md"
    p.write_text(CARD.replace("`T3c3.F3`, 0,5265 | L", "`T3c3.F3`, 0,5265 | H"), encoding="utf-8")  # B0 h22 = H по подложенной карточке
    monkeypatch.setattr(TR.RES, "CARD", p)
    assert TR.reserve(22) == ("T1-FULL-FINAL", "KL0", "HAR-J")  # смена карточки меняет резерв: константы нет


def test_signature_and_frames_h22_full_and_dev(monkeypatch):
    import json

    import pandas as pd
    v = next(x for x in json.loads((ROOT / "docs/otchety/gl3v/FIX/FIX_h22.json").read_text(encoding="utf-8"))["versions"] if x["series_id"] == "T3c3.F3")
    want = {w: [Path(p).name for grp in v["files_by_window"][w] for p in grp] for w in ("dev", "full")}  # файлы окон — из манифеста (R6: окна заданы явно, склейка кадров)
    got = []
    monkeypatch.setattr(S, "read_frame", lambda p: got.append(p.name) or pd.DataFrame())
    _, sig = FR.hybrid(22, "full")
    assert "резерв = LightGBM" in sig and "HAR-J" not in sig
    assert got == want["full"] == ["T3c3.F3.full.h22.s0.parquet"]  # full-файл версии, не ряд HAR-J
    got.clear()
    _, sig = FR.hybrid(22, "dev")
    assert "резерв = LightGBM" in sig and got == want["dev"] and "full" not in got[0]


def test_h5_channel_is_anc_and_harc_is_reference_row():
    """(109): канал гибрида h5 — ANC (подпись из манифеста, не «резерв»); HAR-C остаётся резервом h5 только справочной строкой (`reserve(5)`, `FINAL_ZH7.csv`)."""
    import csv
    import json

    import pandas as pd
    from gl3v_fixt7_indep import m17_of
    hb = json.loads((ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json").read_text(encoding="utf-8"))["hybrid"]
    assert hb["id"] == "T4C7H5.ANC" and hb["id"].split(".")[-1] in FR.hybrid(5, "full")[1]
    (d,), sig = FR.hybrid(5, "full")
    assert not FR.is_reserve(sig) and "резерв" not in sig.split("(")[0]
    src = pd.read_parquet(ROOT / next(p for p in hb["series"] if p.endswith(".parquet")))
    assert (d["f"].to_numpy() == src["f"].to_numpy()).all() and not (d["f"].to_numpy() == src["f_B0"].to_numpy()).all()  # канал — f, а не резерв f_B0
    assert TR.reserve(5) == ("T1-C3B-HARC-F", "KL1", "HAR-C")
    rows = {r["window"]: r for r in csv.DictReader(open(ROOT / "docs/otchety/gl3v/STAT/FINAL_ZH7.csv", encoding="utf-8")) if r["h"] == "5"}
    for w in ("dev", "full"):  # справочная строка: числа — независимый пересчёт из ряда, подпись базы — резерв HAR-C
        assert rows[w]["family"] == "reserve" and "HAR-C" in rows[w]["base"] and "не достижение гибрида" in rows[w]["base"] and rows[w]["status"] == "справочно"
        a, b = m17_of(src, "f", w), m17_of(src, "f_B0", w)
        assert float(rows[w]["m17_new"]) == pytest.approx(a, abs=1e-9) and float(rows[w]["m17_base"]) == pytest.approx(b, abs=1e-9)
        assert float(rows[w]["delta_pct"]) == pytest.approx((b - a) / b * 100, abs=1e-7)


def test_mutation_h5_channel_points_to_reserve_is_caught(monkeypatch):
    """Мутанты: канал h5 читает столбец резерва `f_B0`; канал подписан как резерв."""
    import pandas as pd
    path, col, lab = TR.HYBRID_FULL[5]
    src = pd.read_parquet(path)
    monkeypatch.setitem(TR.HYBRID_FULL, 5, (path, "f_B0", lab))
    (d,), _ = FR.hybrid(5, "full")
    assert (d["f"].to_numpy() == src["f_B0"].to_numpy()).all() and not (d["f"].to_numpy() == src["f"].to_numpy()).all()  # проверка выше отличает
    monkeypatch.setitem(TR.HYBRID_FULL, 5, (path, col, "резерв = HAR-C (ступени не приняты)"))
    assert FR.is_reserve(FR.hybrid(5, "full")[1])  # подпись «резерв» ловится is_reserve (тест канала требует обратное)


def test_mutation_reserve_h22_har_j_is_caught(monkeypatch):
    monkeypatch.setattr(TR, "reserve", lambda h: ("T1-FULL-FINAL", "KL0", "HAR-J FINAL") if h == 22 else ("T1-C3B-HARC-F", "KL1", "HAR-C"))
    _, sig = FR.hybrid(22, "full")
    with pytest.raises(AssertionError):
        assert "резерв = LightGBM" in sig  # подпись мутанта «HAR-J» тест роняет
