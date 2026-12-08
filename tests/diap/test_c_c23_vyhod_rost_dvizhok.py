"""Ц32в: дополнительные тесты `vyhod_rost` по вердикту П21: срок `do`, порог 12:00, последний бар перед `do`, сквозной бумажный прогон
через `c_dvizhok.poschitat` и прежний тест реестра C14 (подложенная ошибка на копии реестра). Каждый тест ловит свою мутацию,
мутанты — копии модулей из текста файла (`T.zagruzit`), код реализации не меняется.

М-срок `do` заменён на 18:00; М-порог POLDEN = 24:00 (и `>` вместо `>=`); М-последний бар перед `do` не проверяется на рост;
М-бумажный прогон без поля (`c_dvizhok._otbor_bumag`); М-в реестр до C14 добавлена строка с хэшем № 1402.
"""
import csv
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_p = Path(__file__).with_name("test_c_c23_vyhod_rost.py")
_spec = importlib.util.spec_from_file_location("c23_osnovnoj_dv", _p)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dvizhok as D  # noqa: E402
import c_posle as P  # noqa: E402
import c_variant as V  # noqa: E402
import test_c_c14_varianty as C14  # noqa: E402

VREMYA, ROST = T.VREMYA, T.ROST
BASE = pd.Timestamp("2021-03-02 10:00")


def lenta_dnya(n, rost, dni_vhoda=2):
    """Бары: `dni_vhoda` баров дня входа (18:30, 18:40) и n баров дня выхода с 10:00 шагом 10 мин; растущие — с индексами `rost` дня выхода.
    open = 100 + idx, close = open ± 1 (растущий +1, иначе −1)."""
    t = pd.to_datetime(["2021-03-01 18:30", "2021-03-01 18:40"][:dni_vhoda]) .append(pd.DatetimeIndex([BASE + pd.Timedelta(minutes=10 * i) for i in range(n)]))
    m = len(t)
    o = 100.0 + np.arange(m)
    zn = np.array([-1.0] * dni_vhoda + [1.0 if i in rost else -1.0 for i in range(n)])
    return pd.DataFrame({"vremya": t, "den": t.normalize(), "open": o, "close": o + zn})


def yadro(m, e, kod_e=VREMYA):
    """Позиция 1 до бара e включительно (исполнение выхода на e+1); код причины на e."""
    poz = np.zeros(m)
    poz[:e + 1] = 1.0
    kod = np.zeros(m, np.int8)
    kod[e] = kod_e
    return poz, kod


def prim(VR, b, e, s="10:00", do="10:50"):
    poz, kod = yadro(len(b), e)
    return VR.primenit(b, poz, kod, {"s": s, "do": do})


def mut(zamena):
    return T.zagruzit(zamena=[zamena])


# ---------- 1. срок do ----------

M_DO = ("pozdno = np.flatnonzero(mn[a:b + 1] >= do)", "pozdno = np.flatnonzero(mn[a:b + 1] >= 1080)")


def prov_do_dlinnaya_lenta(VR):
    # День выхода: 52 бара до 18:40, растущих нет. Ядро выходит рано (исполнение 10:20 → e = idx 3, бар 10:10 = idx 2+1).
    # do = 10:40 (idx 2+4 = 6): последний бар до do — 10:30 (idx 5); решение на нём, исполнение по открытию бара do: poz[:6] = 1, дальше 0; причина vremya.
    b = lenta_dnya(52, set())
    poz, kod = prim(VR, b, 3, do="10:40")
    ozid = np.zeros(len(b))
    ozid[:6] = 1.0
    np.testing.assert_array_equal(poz, ozid)
    assert kod[5] == VREMYA and kod[3] == 0 and (kod != ROST).all()


def test_do_ispolnenie_na_otkrytii_bara_do():
    prov_do_dlinnaya_lenta(T.zagruzit())


def test_mutant_do_18_00_lovitsya():
    with pytest.raises(AssertionError):
        prov_do_dlinnaya_lenta(mut(M_DO))


# ---------- 3. порог 12:00 ----------

M_POLDEN = ("POLDEN = 720", "POLDEN = 1440")
M_POLDEN_GT = ("mn[e + 1] >= POLDEN", "mn[e + 1] > POLDEN")


def prov_poldnya(VR):
    # День выхода от 10:00, 31 бар (до 15:00), растущий бар — 10:10 (idx 2+1 = 3). do = 13:00.
    # Ядро: исполнение выхода в 12:00 (бар e+1 = idx 2+12 = 14) — правило не трогает: poz, kod без изменений.
    b = lenta_dnya(31, {1})
    ya = yadro(len(b), 13)
    poz, kod = VR.primenit(b, ya[0].copy(), ya[1].copy(), {"s": "10:00", "do": "13:00"})
    np.testing.assert_array_equal(poz, ya[0])
    np.testing.assert_array_equal(kod, ya[1])
    # Исполнение выхода в 11:50 (e+1 = idx 13, e = 12) — правило действует: решение на растущем 10:10 (idx 3), выход по открытию idx 4.
    ya = yadro(len(b), 12)
    poz, kod = VR.primenit(b, ya[0].copy(), ya[1].copy(), {"s": "10:00", "do": "13:00"})
    ozid = np.zeros(len(b))
    ozid[:4] = 1.0
    np.testing.assert_array_equal(poz, ozid)
    assert kod[3] == ROST and kod[12] == 0


def test_poryadok_poldnya_12_00_ne_trogaetsya_11_50_trogaetsya():
    prov_poldnya(T.zagruzit())


@pytest.mark.parametrize("zamena", [M_POLDEN, M_POLDEN_GT], ids=["porog_24_00", "strogo_bolshe"])
def test_mutant_poldnya_lovitsya(zamena):
    with pytest.raises(AssertionError):
        prov_poldnya(mut(zamena))


# ---------- 4. последний бар перед do ----------

M_POSL = ("for i in range(a, posl + 1):", "for i in range(a, posl):")


def prov_poslednij_bar_rastet(VR):
    # do = 10:40 (idx 6); последний бар до do — 10:30 (idx 5) — единственный растущий. Решение на нём, исполнение на открытии бара do (idx 6),
    # причина rost (не vremya).
    b = lenta_dnya(6, {3})
    poz, kod = prim(VR, b, 6, do="10:40")
    np.testing.assert_array_equal(poz, [1, 1, 1, 1, 1, 1, 0, 0])
    assert kod[5] == ROST and (kod != VREMYA).all()


def test_poslednij_bar_pered_do_rastet_prichina_rost():
    prov_poslednij_bar_rastet(T.zagruzit())


def test_mutant_poslednij_bar_ne_proveryaetsya_lovitsya():
    with pytest.raises(AssertionError):
        prov_poslednij_bar_rastet(mut(M_POSL))


# ---------- 2. сквозной через движок: бумажный прогон с полем ----------

OTB = {"shag": "mesyac", "okno_mes": None, "min_mes": 1, "porog": 0.0}
OP = {**T.BAZA, "otbor_bumag": OTB}
VR_ = {"s": "10:00", "do": "10:50"}
M_BUMAGA = ("opb = _mod(\"c_variant\").normalizovat(ob.bumazhnoe(op))",
            "opb = _mod(\"c_variant\").normalizovat({k: v for k, v in ob.bumazhnoe(op).items() if k != \"vyhod_rost\"})")


def rynok_dvizhka():
    # Бумага A: дни 28.01 (вход 18:30/18:40), 29.01 (10:00…10:50), 01.03 (два бара, позиции нет). Ядро (заготовка): poz = 1 на барах 0…4, выход ядра
    # исполняется на idx 5 (open 110) → net без поля ≈ ln(1,10) > 0; растущий 10:10 (idx 3) → с полем выход на open idx 4 = 95 → net ≈ ln(0,95) < 0.
    t = pd.to_datetime(["2021-01-28 18:30", "2021-01-28 18:40"] + [f"2021-01-29 10:{m:02d}" for m in range(0, 60, 10)]
                       + ["2021-03-01 10:00", "2021-03-01 10:10"])
    o = np.array([100, 101, 103, 102, 95, 110, 108, 109, 100, 100], float)
    c = np.array([101, 102, 102, 104, 96, 111, 109, 109, 100, 100], float)
    b = pd.DataFrame({"vremya": t, "den": t.normalize(), "open": o, "close": c, "high": np.maximum(o, c), "low": np.minimum(o, c), "i_setki": np.arange(10),
                      "i_dnya": np.array([0, 0, 1, 1, 1, 1, 1, 1, 2, 2])})
    return {"bumagi": ["A"], "bary": {"A": b}, "setka": pd.DatetimeIndex(t), "dni": pd.DatetimeIndex(b["den"].unique()), "tf": "M10",
            "klyuch": "sintetika"}


@pytest.fixture
def jadro(monkeypatch):
    """Ядро — заготовка: и `c_posle._pravila`, и `_Raschet.schitat` (путь без полей «после ядра») отдают одни позиции ядра."""
    poz, kod = yadro(10, 4)
    monkeypatch.setattr(P, "_pravila", lambda rynok, op, zapret=None: [{"op": op, "poz": {"A": poz.copy()}, "kod": {"A": kod.copy()}, "sob": None}])
    monkeypatch.setattr(D._Raschet, "schitat", lambda self: ({"A": poz.copy()}, D._pustye_sdelki()))
    return poz


def dopusk_marta(modul, op):
    tab = modul.poschitat(rynok_dvizhka(), op)["sluzhebnoe"]["otbor_bumag"]
    return bool(tab[(tab["ticker"] == "A") & (tab["period_s"] == pd.Timestamp("2021-03-01"))]["dopushchena"].iloc[0]), tab


def prov_bumaga_s_polem(modul):
    s_polem, tab = dopusk_marta(modul, V.normalizovat({**OP, "vyhod_rost": VR_}))
    bez_polya, _ = dopusk_marta(modul, V.normalizovat(OP))
    # с полем: сумма net января < 0 → бумага A в марте не допущена; без поля: > 0 → допущена
    summa = tab[(tab["ticker"] == "A") & (tab["period_s"] == pd.Timestamp("2021-03-01"))]["summa"].iloc[0]
    assert summa == pytest.approx(np.log(0.95) - 0.001, abs=0.02), summa
    assert s_polem is False and bez_polya is True


def test_bumazhnyj_progon_schitaetsya_s_polem(jadro):
    prov_bumaga_s_polem(D)


def test_mutant_bumazhnyj_progon_bez_polya_lovitsya(jadro):
    import types
    src = Path(D.__file__).read_text(encoding="utf-8")
    assert src.count(M_BUMAGA[0]) == 1
    m = types.ModuleType("c_dvizhok_mut")
    exec(compile(src.replace(*M_BUMAGA), "c_dvizhok_mut", "exec"), m.__dict__)
    m._Raschet.schitat = lambda self: ({"A": jadro.copy()}, m._pustye_sdelki())
    with pytest.raises(AssertionError):
        prov_bumaga_s_polem(m)


# ---------- 5. реестр C14: подложенная строка до C14 ----------

def _podmenit_reestr(monkeypatch, tmp_path, krug, kartochka):
    (tmp_path / "cel").mkdir()
    isx = C14.PLAN / "cel/reestr.csv"
    with open(isx, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        polya, stroki = rd.fieldnames, list(rd)
    nov = dict(stroki[0], krug=str(krug), kartochka=kartochka, hash=C14.HESH[1402])  # хэш варианта № 1402 карточки C14
    with open(tmp_path / "cel/reestr.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, polya)
        w.writeheader()
        w.writerows(stroki + [nov])
    monkeypatch.setattr(C14, "PLAN", tmp_path)


def test_reestr_c14_ostalnye_zelenyj_na_nastoyashchem():
    C14.test_ostalnye_ne_sovpadayut_s_prezhnim_reestrom()


def test_reestr_c14_lovit_stroku_do_c14_s_hashem_1402(monkeypatch, tmp_path):
    _podmenit_reestr(monkeypatch, tmp_path, 13, "C13")
    with pytest.raises(AssertionError):
        C14.test_ostalnye_ne_sovpadayut_s_prezhnim_reestrom()


def test_reestr_c14_ne_vidit_stroku_posle_c14(monkeypatch, tmp_path):
    _podmenit_reestr(monkeypatch, tmp_path, 23, "C23")  # как контроль № 3204: поздний круг прежним не считается
    C14.test_ostalnye_ne_sovpadayut_s_prezhnim_reestrom()
