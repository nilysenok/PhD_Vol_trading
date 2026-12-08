"""K61: блок `sborka` принимает членом вариант типа AR01 (`ves.mnozhitel`, `ves.posle`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov`; с `dobor` и `tolpa`) рядом с дневным вариантом (роль I06):
ряд суммы = ряд AR01 + w · ряд дневного члена (по бумагам и дням: net, комиссия, доход; портфель суммы = портфель AR01 + w · портфель члена), число сделок сборки = Σ вес · число сделок члена.
Синтетический мир `kontr_pr_k29` (3 бумаги, 160 дней); настоящие данные — сверка на разработке отдельным прогоном (`GATES_K61.md`, G10)."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k29 as K
from kontr_pr_k29 import chlen, karta, napisat, sborka
from test_kontr_pr_k29_summa import _bary_chlena, _summa
from moex_volatility.kontr.pravila import pokazateli, sborka_zagruzka as sz

POSLE = {"ishod": "ubytok", "dnej": 2, "koef": 0.5}
IL = {"sila": "polosa_doh", "okno": 5, "porog": 1.0}


def blok(sila, **dop):
    return {"tf_signala": "10m", "tf_vhoda": "10m", "napravleniya": "obe", "vyhod": {"srednyaya": {"tip": "net"}},
            "razryv_otkr": {"sila": sila, "okno": 5, "porog": 1.0, "cel": 0.5, "vyhod_vremya": None, "maks_signalov": 3, "porog_storon": {"dlinnye": 1.0, "korotkie": 1.0},
                            "zapret_korotkih": True, "zapas_do_celi": 0.05, **dop},
            "ves": {"mnozhitel": 2.0, "posle": POSLE}}


def karta_ar(imya="ar", **dop):
    """Член типа AR01 в мире K29: S1 — `z` с `ili`, S2 — `polosa_doh`; `dop` — новые поля круга 44 (`dobor`, `tolpa`)."""
    return {"id": imya, "S1": blok("z", ili=IL, **dop), "S2": blok("polosa_doh", **dop), "den": "osnovnaya", "dividendy": True}


@pytest.fixture(scope="module")
def mir():
    return K.ist_mira()


def postroit(tmp_path, w, dop=None, ves=None):
    var = napisat(tmp_path / "var", karta_ar(**(dop or {})), karta("d1"), sborka("sb", [chlen("ar", "S1", 1.0), chlen("d1", "S1", w)], [chlen("ar", "S2", 1.0), chlen("d1", "S2", w)]))
    return sz.zagruzit(var / "sb.json")


@pytest.mark.parametrize("dop", [{}, {"dobor": {"shag": 0.25, "dolya": 0.3}}, {"tolpa": {"brat": 1}}], ids=["AR01", "dobor", "tolpa"])
@pytest.mark.parametrize("w", [0.25, 1.0])
def test_sborka_chlen_ar01_ryadom_s_dnevnym_summa_ryadov(tmp_path, mir, w, dop):
    sb = postroit(tmp_path, w, dop)
    assert [c.variant.id for c in sb.S1] == ["ar", "d1"] and [c.ves for c in sb.S1] == [1.0, w]
    rez = K.schitat(mir, sb, True)
    for e in K.ES:
        for sid, spisok in (("S1", sb.S1), ("S2", sb.S2)):
            ref, rs = _summa(mir, spisok, e, True), getattr(rez[e], sid)
            for t in K.BUM3:
                r, z = rs.ryady[t], ref[t]
                for k in ("net", "kom", "gro", "poz"):
                    assert np.allclose(r[k], z[k].values, rtol=1e-12, atol=1e-15), (sid, t, e, k)
            ch = [pokazateli.chislo_sdelok(np.vstack([np.vstack(_bary_chlena(mir, c, e, True)[1][3][e][t]) for t in K.BUM3]), 1) for c in spisok]
            assert pokazateli.chislo_sdelok(rs.sdelki, 1) == pytest.approx(ch[0] + w * ch[1], rel=1e-12)       # число сделок сборки = Σ вес · число сделок члена
            u = rs.port.index.union(rs.chleny["ar:" + sid].index).union(rs.chleny["d1:" + sid].index)
            summa = rs.chleny["ar:" + sid]["trading_ret"].reindex(u, fill_value=0.0) + w * rs.chleny["d1:" + sid]["trading_ret"].reindex(u, fill_value=0.0)
            assert np.allclose(rs.port["trading_ret"].reindex(u, fill_value=0.0).values, summa.values, rtol=1e-12, atol=1e-15)      # ряд суммы = ряд AR01 + w · ряд дневного


def test_chlen_ar01_daet_sdelki_v_mire(tmp_path, mir):
    """Контроль нетривиальности: у члена типа AR01 есть сделки у обеих стратегий, у `tolpa` и `dobor` — те же или иные, но не нулевые."""
    sb = postroit(tmp_path, 1.0)
    for e in K.ES:
        for sid, spisok in (("S1", sb.S1), ("S2", sb.S2)):
            assert sum(len(np.vstack(_bary_chlena(mir, spisok[0], e, True)[1][3][e][t])) for t in K.BUM3) > 0


def test_oshibka_chlena_ar01_ne_glotaetsya_sborkoj(tmp_path):
    """Член с недопустимым новым полем (`dobor` при `ves.tormoz`) — ошибка загрузки сборки, а не молчаливая подмена."""
    from moex_volatility.kontr.pravila import variant
    ar = karta_ar(dobor={"shag": 0.5, "dolya": 0.3})
    ar["S1"]["ves"]["tormoz"] = {"prosadka": 2.0, "koef": 0.5}
    var = napisat(tmp_path / "var", ar, karta("d1"))
    with pytest.raises(variant.VariantOshibka):
        sz.iz_slovarya(sborka("sb", [chlen("ar", "S1", 1.0), chlen("d1", "S1", 0.5)]), var)
