"""Р5-STATD1 (RASH Д-1): гибрид h1 в `tekushchie` — тот же ряд, что в `final` (D1 над B0 = L, `T4C4K.full_h1`), а не `T4.F.h1` цикла 1 (≡ B0)."""
import pytest

from models_v2.gl3v.stat import core
from models_v2.gl3v.stat import final_rows as FR
from models_v2.gl3v.stat import series as S
from models_v2.gl3v.stat import tek_rows as TR


def m17_of(frames: list, h: int, w: str) -> float:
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
    assert m17_of(ft, h, w) == pytest.approx(m17_of(ff, h, w), abs=1e-12)


def test_h1_dev_is_d1_hybrid_not_b0():
    ft, sig = TR.hybrid(1, "dev")
    assert m17_of(ft, 1, "dev") == pytest.approx(0.27254310, abs=1e-6)  # не 0,2809 (B0 цикла 1)
    assert "T4C4K" in sig
