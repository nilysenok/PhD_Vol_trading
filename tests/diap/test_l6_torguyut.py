"""L13: столбец «бумаг с весом / из них торгуют» (R.bumagi_s_vesom) — «торгуют» считаются в году столбца, а не за все годы.
Известный ответ: AAA торговала в 2023 и не торгует в 2024; BBB — наоборот; CCC без позиций."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l6_raschet as R  # noqa: E402


def _d():
    d23, d24 = pd.bdate_range("2023-03-01", periods=5), pd.bdate_range("2024-03-01", periods=5)
    poz = {"AAA": (1.0, 0.0), "BBB": (0.0, -1.0), "CCC": (0.0, 0.0)}  # позиция в 2023 и в 2024 (-1: короткая — тоже торгует)
    return pd.concat([pd.DataFrame({"date": dt, "ticker": tk, "position": p[i], "daily_gross_return": 0.0})
                      for tk, p in poz.items() for i, dt in enumerate((d23, d24))], ignore_index=True)


W = pd.Series({"AAA": 0.4, "BBB": 0.4, "CCC": 0.2})


def test_l6_torguyut_tolko_v_god_stolbca_a_ne_za_vse_gody():
    r24 = R.bumagi_s_vesom(_d(), W, 2024)
    assert (r24["bumag_s_vesom"], r24["bumag_s_vesom_torguyut"]) == (3, 1)  # AAA торговала в 2023 — в 2024 не считается
    assert r24["bumagi_s_vesom_torguyut"] == "BBB" and r24["bumagi_s_vesom"] == "AAA BBB CCC"
    r23 = R.bumagi_s_vesom(_d(), W, 2023)
    assert (r23["bumag_s_vesom"], r23["bumag_s_vesom_torguyut"], r23["bumagi_s_vesom_torguyut"]) == (3, 1, "AAA")


def test_l6_torguyut_ves_nizhe_poroga_ne_schitaetsya_a_god_bez_strok_dayet_nol():
    w = pd.Series({"AAA": 0.0, "BBB": 1e-7, "CCC": 1.0})  # вес ≤ 1e-6 — «веса нет»
    r = R.bumagi_s_vesom(_d(), w, 2024)
    assert (r["bumag_s_vesom"], r["bumag_s_vesom_torguyut"], r["bumagi_s_vesom"]) == (1, 0, "CCC")  # CCC с весом, но не торгует
    assert R.bumagi_s_vesom(_d(), W, 2030)["bumag_s_vesom_torguyut"] == 0  # в 2030 году строк нет — никто не торгует
