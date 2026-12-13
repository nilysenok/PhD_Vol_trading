"""Р5-STATD1 (RASH Д-1): гибрид в `tekushchie` — тот же ряд, что в `final`; в R7 h1 — D1 над B0 = L (`T4C4K.full_h1`), а не `T4.F.h1` цикла 1 (≡ B0).
Р7-T8: ожидаемое число — независимый пересчёт из ряда канала, который называет манифест (блок `hybrid`), а для h1 выпуска R7 (блока нет) — из файла закрытого цикла 4; констант чисел и id нет."""
import gl3v_fixt8_lib as L8
import pytest
from gl3v_fixt7_indep import m17_of

from models_v2.gl3v.stat import core
from models_v2.gl3v.stat import final_rows as FR
from models_v2.gl3v.stat import series as S
from models_v2.gl3v.stat import tek_rows as TR


def m17_frames(frames: list, h: int, w: str) -> float:
    L = core.pair_losses(frames, frames, h, w)  # a = b: берём М17 ряда из своего же сравнения
    return float(core.dm_m17([], [], h, w, L=L)["m17_a"])


@pytest.mark.parametrize("w", ["dev", "full"])
@pytest.mark.parametrize("h", [1, 5, 22])
def test_hybrid_m17_in_tekushchie_equals_final(h, w):
    try:
        ft, _ = TR.hybrid(h, w)
    except S.NoSeries:
        pytest.fail("в tekushchie нет ряда гибрида, в final он есть")
    ff, _ = FR.hybrid(h, w)
    assert m17_frames(ft, h, w) == pytest.approx(m17_frames(ff, h, w), abs=1e-12)


@pytest.mark.parametrize("w", ["dev", "full"])
@pytest.mark.parametrize("h", [1, 5, 22])
def test_hybrid_m17_equals_independent_recount_from_the_channel_named_by_the_manifest(h, w):
    """Число канала гибрида в `tekushchie` = независимый пересчёт из ряда, который называет блок `hybrid` манифеста (`frame.forecast`), и не равно числу базы B0 (`frame.base`)."""
    b = L8.hybrid(h)
    ft, sig = TR.hybrid(h, w)
    got = m17_frames(ft, h, w)
    assert got == pytest.approx(m17_of(L8.frame_of_block(b, "f"), "f", w), abs=1e-9)
    assert abs(got - m17_of(L8.frame_of_block(b, "base"), "f", w)) > 1e-5  # мутант «канал ≡ B0 под подписью гибрида» дал бы число B0 (разность 0); у P5½ h5 канал близок к B0 (C7 ANC): 1,7·10⁻⁴
    assert not FR.is_reserve(sig) and b["id"] in sig


def test_independent_recount_known_answer_and_mutant():
    """Известный ответ на синтетике: f = 2·rv даёт ln 2 − 0,5 у всех 17 бумаг; мутант (резерв вместо канала) даёт другое число."""
    import numpy as np
    import pandas as pd

    dates = pd.to_datetime(["2017-03-01", "2018-03-01"])
    d = pd.DataFrame([(x, f"T{i:02d}", 1.0, 2.0, 1.0, x) for i in range(17) for x in dates], columns=["date", "ticker", "rv", "f", "f_B0", "tp"])
    assert m17_of(d, "f", "full") == pytest.approx(np.log(2) - 0.5, abs=1e-12)
    assert m17_of(d, "f_B0", "full") == pytest.approx(0.0, abs=1e-12) and m17_of(d, "f_B0", "full") != m17_of(d, "f", "full")
