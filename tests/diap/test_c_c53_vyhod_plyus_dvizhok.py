"""Ц65б: сквозной бумажный прогон `otbor_bumag` с полем `vyhod_plyus` через `c_dvizhok.poschitat` (ДОП9 раздел 3) и мутация М9
(бумажный прогон без поля — копия `c_dvizhok` из текста файла с одной заменой; исходный код не трогается).

Лента бумаги A: 28.01 (вход 18:30/18:40), 29.01 (10:00…10:50), 01.03 (два бара, позиции нет). Ядро (заготовка): poz = 1 на барах 0…4, выход ядра
исполняется на idx5 (open 110): сделка без поля = ln(110/100) − 0,001 > 0 → в марте бумага допущена. Опора — close idx1 = 102; бар 10:00 (idx2, close 102):
ln = 0 < 1 % — не решение; бар 10:10 (idx3, close 104): ln(104/102) = 1,94 % ≥ 1 % → решение, исполнение по open idx4 = 95:
сделка с полем = ln(95/100) − 0,001 = −0,052293 < 0 → бумага в марте не допущена. Состав допущенных с полем и без поля разный.
"""
import importlib.util
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_p = Path(__file__).with_name("test_c_c53_vyhod_plyus.py")
_spec = importlib.util.spec_from_file_location("c53_osnovnoj_dv", _p)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
import c_dvizhok as D  # noqa: E402
import c_posle as P  # noqa: E402
import c_variant as V  # noqa: E402

OTB = {"shag": "mesyac", "okno_mes": None, "min_mes": 1, "porog": 0.0}
OP = {**T.BAZA, "otbor_bumag": OTB}
MART = pd.Timestamp("2021-03-01")
M_BUMAGA = ('opb = _mod("c_variant").normalizovat(ob.bumazhnoe(op))',
            'opb = _mod("c_variant").normalizovat({k: v for k, v in ob.bumazhnoe(op).items() if k != "vyhod_plyus"})')


def rynok_dvizhka():
    t = pd.to_datetime(["2021-01-28 18:30", "2021-01-28 18:40"] + [f"2021-01-29 10:{m:02d}" for m in range(0, 60, 10)]
                       + ["2021-03-01 10:00", "2021-03-01 10:10"])
    o = np.array([100, 101, 103, 102, 95, 110, 108, 109, 100, 100], float)
    c = np.array([100, 102, 102, 104, 96, 111, 109, 109, 100, 100], float)
    b = pd.DataFrame({"vremya": t, "den": t.normalize(), "open": o, "close": c, "high": np.maximum(o, c), "low": np.minimum(o, c),
                      "i_setki": np.arange(10), "i_dnya": np.array([0, 0, 1, 1, 1, 1, 1, 1, 2, 2])})
    return {"bumagi": ["A"], "bary": {"A": b}, "setka": pd.DatetimeIndex(t), "dni": pd.DatetimeIndex(b["den"].unique()), "tf": "M10",
            "klyuch": "sintetika"}


@pytest.fixture
def jadro(monkeypatch):
    """Ядро — заготовка: и `c_posle._pravila`, и `_Raschet.schitat` (путь без полей «после ядра») отдают одни позиции ядра."""
    poz, kod = T.yadro(10, 4)
    monkeypatch.setattr(P, "_pravila", lambda rynok, op, zapret=None: [{"op": op, "poz": {"A": poz.copy()}, "kod": {"A": kod.copy()}, "sob": None}])
    monkeypatch.setattr(D._Raschet, "schitat", lambda self: ({"A": poz.copy()}, D._pustye_sdelki()))
    return poz


def stroka_marta(modul, op):
    tab = modul.poschitat(rynok_dvizhka(), op)["sluzhebnoe"]["otbor_bumag"]
    return tab[(tab["ticker"] == "A") & (tab["period_s"] == MART)].iloc[0]


def prov_bumaga_s_polem(modul):
    s_polem = stroka_marta(modul, V.normalizovat({**OP, "vyhod_plyus": T.VP}))
    bez_polya = stroka_marta(modul, V.normalizovat(OP))
    assert s_polem["summa"] == pytest.approx(np.log(0.95) - 0.001, abs=1e-9), s_polem["summa"]
    assert bez_polya["summa"] == pytest.approx(np.log(1.10) - 0.001, abs=1e-9), bez_polya["summa"]
    assert bool(s_polem["dopushchena"]) is False and bool(bez_polya["dopushchena"]) is True  # разный состав допущенных


def test_bumazhnyj_progon_schitaetsya_s_polem(jadro):
    prov_bumaga_s_polem(D)


def test_mutant_m9_bumazhnyj_progon_bez_polya_lovitsya(jadro):
    src = Path(D.__file__).read_text(encoding="utf-8")
    assert src.count(M_BUMAGA[0]) == 1
    m = types.ModuleType("c_dvizhok_mut")
    exec(compile(src.replace(*M_BUMAGA), "c_dvizhok_mut", "exec"), m.__dict__)
    m._Raschet.schitat = lambda self: ({"A": jadro.copy()}, m._pustye_sdelki())
    with pytest.raises(AssertionError):
        prov_bumaga_s_polem(m)
