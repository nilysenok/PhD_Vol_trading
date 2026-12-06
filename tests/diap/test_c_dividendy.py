"""Ц11б: дивиденды (C_KONTRAKT_DOP3.md, раздел 1) — таблица и граница, столбцы баров, зачисление, запрет входа, лестница 7 столбцов.

Синтетика: бумага A, дни Пн–Чт 01–04.03.2021 по 5 часовых баров (10…14; индексы 0…4, 5…9, 10…14, 15…19); последний день с дивидендом D1 = 02.03
(бары 5…9, запретный день), бар отсечки g = 10, дивиденд 10 при закрытии 100 (доля 0,1).
Мутации (временной правкой, вывод — в GATES_C11b.md): налог 1,0 у длинной; запрет на день отсечки вместо последнего дня; зачисление в день
запрета (бар g−1); столбец `dps_rub` вместо `dps_v_cenah`; запрет по бару решения вместо бара исполнения; граница `last_cum_date` строгая.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dannye as DN  # noqa: E402
import c_dividendy as DV  # noqa: E402
import c_ispolnenie as E  # noqa: E402
import c_signaly as S  # noqa: E402
import c_variant as V  # noqa: E402
import test_c_c4 as C4  # noqa: E402  (кадры, рынок, события)
import test_c_dannye as TD  # noqa: E402  (длинная таблица баров, ряд IMOEX)

DNI = ["2021-03-01", "2021-03-02", "2021-03-03", "2021-03-04"]
TAB = pd.DataFrame({"ticker": ["A"], "last_cum": pd.to_datetime(["2021-03-02"]), "dps": [10.0]})
OP = C4.op6(maks_barov=8)
G = 10  # бар отсечки: первый бар 03.03


@pytest.fixture(autouse=True)
def _svoi_moduli(monkeypatch):
    for imya, m in (("c_variant", V), ("c_signaly", S), ("c_ispolnenie", E), ("c_dannye", DN), ("c_dividendy", DV)):
        monkeypatch.setitem(sys.modules, imya, m)


def lenta(tab=TAB, dni=DNI):
    vr = [f"{d} {h:02d}:00" for d in dni for h in range(10, 15)]
    c = np.full(len(vr), 100.0)
    c[G:] = 95.0
    o = np.r_[c[0], c[:-1]]
    o[G:G + 1] = 95.0
    b = C4.kadry(vr, o, c)
    return b if tab is None else DV.dobavit_stolbcy(b, tab)


def schet(spec, tab=TAB, op=OP):
    b = lenta(tab)
    r = C4.rynok_iz({"A": b})
    poz, sd = E.pozicii(r, op, {"A": C4.ev(len(b), spec)})
    return r["bary"]["A"], poz["A"], sd


def net_d2(b, poz):
    d = E.v_dni(b, poz)
    return float(d.set_index("den").loc[pd.Timestamp(DNI[2]), "net"]), d


# ---------- зачисление ----------

def test_dlinnaya_cherez_otsechku_net_dnya_otsechki_razryv_plyus_087_dividenda():
    b, poz, sd = schet({2: (1, 1.0)})                           # вход на баре 3 (03.01), выход после бара 10
    assert poz[3] == 1 and poz[G - 1] == 1 and poz[G] == 1
    n, d = net_d2(b, poz)
    n0, d0 = net_d2(b.drop(columns=["div", "zapret_div"]), poz)
    assert n - n0 == pytest.approx(0.87 * 10.0 / 100.0, abs=1e-12)
    assert d["net"].sum() - d0["net"].sum() == pytest.approx(0.087, abs=1e-12)
    assert sd["rezultat"].sum() == pytest.approx(d["net"].sum(), abs=1e-12)      # тождество Σ rezultat = Σ net
    assert list(d["komissiya"]) == list(d0["komissiya"]) and list(d["eksp"]) == list(d0["eksp"])


def test_korotkaya_platit_polnyj_dividend():
    b, poz, sd = schet({2: (-1, 1.0)})
    assert poz[G - 1] == -1
    n, d = net_d2(b, poz)
    n0, d0 = net_d2(b.drop(columns=["div", "zapret_div"]), poz)
    assert n - n0 == pytest.approx(-0.10, abs=1e-12)
    assert sd["rezultat"].sum() == pytest.approx(d["net"].sum(), abs=1e-12)


def test_dividend_poluchaet_pozitsiya_na_zakrytii_bara_pered_otsechkoj():
    """Позиция, открытая на самом баре отсечки, дивиденда не получает; зачисление идёт в бар g, не в g−1."""
    b, poz, _ = schet({G - 1: (1, 1.0)})                         # решение на последнем баре запретного дня, вход на баре g
    assert poz[G] == 1 and poz[G - 1] == 0
    assert b["div"].iloc[G] == pytest.approx(0.1) and b["div"].iloc[G - 1] == 0
    n, _ = net_d2(b, poz)
    n0, _ = net_d2(b.drop(columns=["div", "zapret_div"]), poz)
    assert n == pytest.approx(n0, abs=1e-15)


# ---------- запрет входа ----------

def test_zapret_vhoda_v_den_last_cum_obychnyj_vhod():
    for i in (4, 5, 7, 8):                                      # исполнение на барах 5…9 дня D1
        _, poz, sd = schet({i: (1, 1.0)})
        assert not poz.any() and len(sd) == 0, i


def test_vhod_pered_zapretnym_dnem_derzhitsya_i_pervyj_bar_otsechki_razreshen():
    _, poz, _ = schet({2: (1, 1.0)})
    assert poz[3] == 1 and poz[5] == 1                           # открытая раньше держится по своим правилам
    _, poz2, _ = schet({G - 1: (1, 1.0)})                        # решение на последнем баре D1 с исполнением на g — разрешено
    assert poz2[G] == 1


OP_VS = {"strategiya": "S6", "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "11:00", "vyhod_uroven": False}


def test_zapret_pri_vhod_s_otlozhennyj_vhod_v_den_zapreta():
    op = dict(OP_VS, vhod_s="13:00")
    _, poz, _ = schet({5: (1, 1.0)}, op=op)                     # 10:00 D1, вход отложен до 13:00 D1 (бар 8) — внутри запретного дня
    assert not poz.any()
    _, poz0, _ = schet({0: (1, 1.0)}, op=op)                     # 10:00 D0 -> 13:00 D0 (бар 3): день до запрета, разрешён
    assert poz0[3] == 1


def test_zapret_pri_vhod_s_bez_bara_v_dne_vhod_na_pervyj_bar_sleduyushchego_dnya():
    op = dict(OP_VS, vhod_s="15:00")                             # в дне баров ≥ 15:00 нет
    _, poz, _ = schet({0: (1, 1.0)}, op=op)                     # D0 -> первый бар D1 (бар 5, запретный день)
    assert not poz.any()
    _, kontrol, _ = schet({0: (1, 1.0)}, tab=None, op=op)        # контроль: без дивидендов вход на баре 5
    assert kontrol[5] == 1


def test_invariant_zapret_poziciya_na_zapretnyh_barah_ne_rastet():
    for i in range(0, 19):
        for napr in (1, -1):
            b, poz, _ = schet({i: (napr, 1.0)})
            zd = b["zapret_div"].to_numpy()
            p = np.r_[0.0, poz[:-1]]
            assert (np.abs(poz[zd]) <= np.abs(p[zd]) + 1e-12).all(), (i, napr)


# ---------- столбцы баров ----------

def test_last_cum_v_vyhodnoj_zapret_na_predydushchem_dne_otsechka_na_pervom_bare_posle():
    dni = ["2021-03-05", "2021-03-08"]                           # пятница, понедельник; last_cum — суббота
    tab = TAB.assign(last_cum=pd.to_datetime(["2021-03-06"]))
    b = lenta(tab, dni)
    assert b["zapret_div"].tolist() == [True] * 5 + [False] * 5
    assert b["div"].iloc[5] == pytest.approx(10.0 / b["close"].iloc[4]) and b["div"].sum() == b["div"].iloc[5]


def test_vyplata_do_pervogo_bara_propuskena_i_bez_bara_posle_tolko_zapret():
    do = lenta(TAB.assign(last_cum=pd.to_datetime(["2021-02-01"])))
    assert not do["div"].any() and not do["zapret_div"].any()
    posle = lenta(TAB.assign(last_cum=pd.to_datetime(["2021-03-04"])))
    assert not posle["div"].any() and posle["zapret_div"].tolist() == [False] * 15 + [True] * 5


def test_dolya_dividenda_vne_diapazona_otkaz():
    with pytest.raises(DN.Otkaz):
        lenta(TAB.assign(dps=50.0))
    with pytest.raises(DN.Otkaz):
        lenta(TAB.assign(dps=0.0))


# ---------- таблица ----------

def tablica_csv(tmp_path, strok=None, **kw):
    s = strok or [("A", "2021-12-29", 5.0, 1.0), ("A", "2021-12-30", 6.0, 1.0), ("A", "2021-12-31", 7.0, 1.0), ("A", "2021-06-01", 8.0, 0.0)]
    f = pd.DataFrame(s, columns=["ticker", "last_cum_date", "dps_v_cenah", "godna_korr"])
    f["dps_rub"] = 1e-9
    f["record_date"], f["mnozhitel_ceny"], f["last_cum_istochnik"] = "", 1, ""
    p = tmp_path / "t.csv"
    f.to_csv(p, index=False)
    return p, DV._sha(p)


def test_sha_faila_i_granica_30_12_2021_nestrogo(tmp_path):
    p, sha = tablica_csv(tmp_path)
    with pytest.raises(DN.Otkaz):
        DV.zagruzit("2021-12-30", p)                             # sha реальной таблицы, файл другой
    t = DV.zagruzit("2021-12-30", p, sha=sha)
    assert t["last_cum"].dt.strftime("%Y-%m-%d").tolist() == ["2021-12-29", "2021-12-30"]    # 30.12 входит, 31.12 и godna_korr=0 — нет
    assert t["dps"].tolist() == [5.0, 6.0] and list(t.columns) == ["ticker", "last_cum", "dps"]    # dps_v_cenah, не dps_rub


def test_granica_proverki_i_nastoyashchaya_tablica():
    with pytest.raises(DN.Otkaz):
        DV.zagruzit("2026-02-04")
    t = DV.zagruzit("2021-12-30")
    assert len(t) and t["last_cum"].max() <= pd.Timestamp("2021-12-30") and t["ticker"].nunique() <= 16


# ---------- сборка рынка и ключ ----------

def _rynok(dividendy):
    b = TD._dlinnaya(TD.TK, TD.DNI_R[:5], seed=3)
    st = pd.Series(0.07, index=pd.date_range("2021-12-01", "2022-03-01"))
    return DN.sobrat_rynok(b, TD._imoex_ryad(TD.DNI_R[:5]), st, "H1", "razrabotka", DN.GRANICA_RAZRABOTKI, dividendy=dividendy)


def test_sobrat_rynok_stolbcy_format_v2_i_klyuch_zavisit_ot_tablicy():
    t = pd.DataFrame({"ticker": ["AAA"], "last_cum": pd.to_datetime(["2021-12-21"]), "dps": [1.0]})
    r, r2, r0 = _rynok(t), _rynok(t.assign(dps=2.0)), _rynok(None)
    assert r["v"] == 2
    a, bb = r["bary"]["AAA"], r["bary"]["BBB"]
    assert a["div"].sum() > 0 and a["zapret_div"].sum() == 9 and not bb["div"].any() and not bb["zapret_div"].any()
    assert a["div"].dtype == np.float64 and a["zapret_div"].dtype == bool
    assert len({r["klyuch"], r2["klyuch"], r0["klyuch"]}) == 3          # подмена таблицы при тех же барах — промах кэша
    assert not r0["bary"]["AAA"]["div"].any()


# ---------- лестница уровней ----------

def test_stolbec_lestnicy_i_uroven_s3_r3():
    assert E._stolbec_lestnicy([-1, 0, 1, 4, 5, 6]).tolist() == [-1, 1, 2, 5, 0, 6]
    lev = np.array([[70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0]])
    assert E._uroven(0, 0, 1, 0, 80.0, lev) and not E._uroven(0, 0, 1, 0, 79.0, lev)          # S3 -> сосед S2
    assert E._uroven(0, 0, -1, 6, 120.0, lev) and not E._uroven(0, 0, -1, 6, 121.0, lev)      # R3 -> сосед R2
    assert not E._uroven(0, 0, 1, 6, 1e9, lev) and not E._uroven(0, 0, -1, 0, -1e9, lev)      # за краем лестницы соседа нет
    assert E._uroven(1, 0, 1, 6, 129.0, lev) and not E._uroven(1, 0, 1, 6, 130.0, lev)        # пробой R3: возврат ниже 130


def test_prezhnie_varianty_s5_stolbcy_s3_r3_nan():
    b = lenta(None)
    op = {"strategiya": "S5", "rezhim": "otskok", "urovni": ["S1", "P"]}
    m = E._urovni_bumagi(b, V.normalizovat(dict(C4.op6(), **op)))
    assert m.shape == (len(b), 7) and np.isnan(m[:, 0]).all() and np.isnan(m[:, 6]).all()
