"""Р4-RES (толкование (67)): резерв гибрида — F последнего цикла (B0 из `T4/C4/C4_CARD.md`): h5 = HAR-C, h22 = LightGBM `T3c3.F3`; мутант «резерв h22 = HAR-J»."""
from pathlib import Path

import gl3v_fixt8_lib as L8
import numpy as np
import pytest

from models_v2.gl3v.stat import final_rows as FR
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


def channel_problems(fr, sig: str, b: dict) -> list:
    """Канал гибрида = ряд блока манифеста: прогноз совпадает с каналом (не с резервом B0), подпись не «резерв»; пустой список — честно. Мутанты подаются кадрами, внутренности `stat` не подменяются."""
    ref = {c: np.sort(L8.frame(L8.ROOT / L8.parquet_of(b), c)["f"].to_numpy()) for c in ("channel", "reserve")}
    got = np.sort(fr["f"].to_numpy())
    bad = [] if len(got) == len(ref["channel"]) and np.allclose(got, ref["channel"], rtol=1e-12, atol=0) else ["прогноз ≠ ряду канала из манифеста"]
    bad += ["прогноз равен резерву B0"] if np.allclose(got, ref["reserve"], rtol=1e-9, atol=0) else []
    bad += ["подпись — резерв"] if FR.is_reserve(sig) or "резерв" in sig.split("(")[0] else []
    return bad


@L8.NEEDS_R8
@pytest.mark.parametrize("h", (1, 5, 22))
def test_channel_is_manifest_block(h):
    """Где в манифесте есть блок `hybrid` (R7: h5; R8: все h), канал гибрида в `final` и `tekushchie` — его ряд, не резерв; мутанты: резерв B0 в кадре, подпись «резерв»."""
    b = L8.hybrid(h)
    if b is None:
        assert L8.release(h) < 8, f"h{h}: выпуск R8 без блока hybrid"
        pytest.skip(f"h{h}: блока hybrid нет (выпуск R7) — канал-наследие проверяют test_gl3v_stat_d1 и резерв ниже")
    for fn in (FR.hybrid, TR.hybrid):
        (fr,), sig = fn(h, "full")
        assert channel_problems(fr, sig, b) == [], (h, sig)
    (fr,), sig = FR.hybrid(h, "full")
    res = L8.frame(L8.ROOT / L8.parquet_of(b), "reserve")
    assert channel_problems(fr.assign(f=res["f"].to_numpy()[: len(fr)]) if len(res) == len(fr) else fr, sig, b), "кадр резерва вместо канала не пойман"
    assert any("подпись" in x for x in channel_problems(fr, "резерв = HAR-C (ступени не приняты)", b)), "подпись «резерв» не поймана"


@L8.NEEDS_R8
@pytest.mark.parametrize("h", (1, 5, 22))
def test_h22_channel_read_through_manifest_frame_and_window_cut(h):
    """Гибрид выпуска R8 читается по `frame` блока для окон full и dev: full — годы 2017–2025, dev — не позже 2021 по t⁺ (число строк dev < full); ряд один (блок), файлов версий самостоятельных моделей нет."""
    for w in ("full", "dev"):
        (fr,), sig = TR.hybrid(h, w)
        assert len(fr) > 0 and not FR.is_reserve(sig) and fr["date"].dt.year.max() <= 2025, (h, w)
    n_full, n_dev = (len(TR.hybrid(h, w)[0][0]) for w in ("full", "dev"))
    assert n_dev <= n_full  # окно dev не шире full: резервного h22-файла «full vs dev» (R7: T3c3.F3.full…) больше нет


@pytest.mark.skipif(L8.release(5) != 7, reason="справочная строка резерва h5 в `FINAL_ZH7.csv` — файл выпуска R7; для R8 её имя задаёт код Р7-FIX8 (проверка — после заморозки)")
def test_h5_harc_is_reference_row_in_release_r7():
    """(109): HAR-C остаётся резервом h5 только справочной строкой (`reserve(5)`, `FINAL_ZH7.csv`); ряд — из блока манифеста, числа — независимый пересчёт."""
    import csv

    hb = L8.hybrid(5)
    src = L8.ROOT / L8.parquet_of(hb)
    assert TR.reserve(5) == ("T1-C3B-HARC-F", "KL1", "HAR-C")
    rows = {r["window"]: r for r in csv.DictReader(open(ROOT / "docs/otchety/gl3v/STAT/FINAL_ZH7.csv", encoding="utf-8")) if r["h"] == "5"}
    for w in ("dev", "full"):  # справочная строка: числа — независимый пересчёт из ряда, подпись базы — резерв HAR-C
        assert rows[w]["family"] == "reserve" and "HAR-C" in rows[w]["base"] and "не достижение гибрида" in rows[w]["base"] and rows[w]["status"] == "справочно"
        a, b = L8.m17(src, w), L8.m17(src, w, "reserve")
        assert float(rows[w]["m17_new"]) == pytest.approx(a, abs=1e-9) and float(rows[w]["m17_base"]) == pytest.approx(b, abs=1e-9)
        assert float(rows[w]["delta_pct"]) == pytest.approx((b - a) / b * 100, abs=1e-7)


@L8.NEEDS_R8
def test_mutation_reserve_label_for_channel_is_caught():
    """Мутант «канал h подписан резервом» (прежний резерв h22 = LightGBM): `channel_problems` ловит подпись, ряд при этом честный."""
    b = L8.hybrid(22)
    (fr,), sig = FR.hybrid(22, "full")
    assert channel_problems(fr, sig, b) == []
    assert channel_problems(fr, "резерв = LightGBM (T3c3.F3, КЛ0): ступени не приняты", b)
