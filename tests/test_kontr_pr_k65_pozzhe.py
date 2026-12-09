"""K65: `vhod_pozzhe` — сдвиг на 0 баров побитно равен основному исполнению; сдвиг на 1 бар берёт открытие следующего бара; поведение по умолчанию не меняется; мутанты. Синтетический мир."""
import numpy as np
import pytest

import kontr_pr_k65 as K
from moex_volatility.kontr.pravila import para_paket_pozzhe as ppz, razryv_otkr as ro, variant, vnutridnevnye as vn

DEN = "osnovnaya"


def _karta(zapas=None):
    r = {"sila": "z", "okno": 5, "porog": 0.8, "cel": 0.5, "vyhod_vremya": "14:00", "zapas_do_celi": zapas}
    s = {"tf_signala": "10m", "tf_vhoda": "10m", "napravleniya": "obe", "vyhod": {"srednyaya": {"tip": "net"}}, "razryv_otkr": r}
    return variant.iz_slovarya({"id": "T65", "den": DEN, "S1": s, "S2": {**s, "razryv_otkr": {**r, "sila": "polosa_doh"}}})


def _dannye(zapas=None):
    """[(vh, d, dop, p)] по бумагам мира."""
    ist, p = K.ist_mira(), _karta(zapas).S1
    out = []
    for t in K.BUM3:
        vh = ist.ryad("10m", "osnovnaya", t, False, DEN)
        out.append((vh, vn.Dni(vh), vn.dopusk(ist, vh, t, p, False, DEN), p))
    return out


def _spisok(f, zapas=None):
    return [f(*x) for x in _dannye(zapas)]


def test_sdvig_0_pobitno_raven_osnovnomu():
    for zapas in (None, 0.05):
        osn = _spisok(lambda vh, d, dop, p: ro.sdelki(vh, d, dop, p, 1, 0), zapas)
        nul = _spisok(lambda vh, d, dop, p: ppz.sdelki_so_sdvigom(vh, d, dop, p, 1, 0, bary=0), zapas)
        assert sum(len(x) for x in osn) > 5 and osn == nul                      # на синтетике есть сделки; списки равны побитно (кортежи чисел)


def proverit_sdvig_1(zapas=None, bary=1):
    """Сделки со сдвигом: бар входа = бар входа основного + 1, цена входа = открытие этого бара; выход не раньше входа."""
    for (vh, d, dop, p), osn, sdv in zip(_dannye(zapas), _spisok(lambda vh, d, dop, p: ro.sdelki(vh, d, dop, p, 1, 0), zapas),
                                         _spisok(lambda vh, d, dop, p: ppz.sdelki_so_sdvigom(vh, d, dop, p, 1, 0, bary=bary), zapas)):
        ie_osn = {x[0] for x in osn}
        assert sdv, "на синтетике сдвинутых сделок нет"
        for ie, pe, ix, px, s in sdv:
            assert ie - 1 in ie_osn and pe == vh.o[ie] and ix >= ie
            assert pe != vh.o[ie - 1] or vh.o[ie] == vh.o[ie - 1]               # не цена бара основного входа
            assert d.nach[np.searchsorted(d.nach, ie, side="right") - 1] <= ie - 1   # сдвинутый вход остаётся в том же дне


def test_sdvig_1_bar_otkrytie_sleduyushchego():
    proverit_sdvig_1()
    proverit_sdvig_1(zapas=0.05)


def test_mutant_sdvig_ne_primenyaetsya():
    """Подложенная ошибка: сдвиг игнорируется (вход на том же баре) — проверка сдвига на 1 бар обязана упасть."""
    with pytest.raises(AssertionError):
        proverit_sdvig_1(bary=0)


def test_po_umolchaniyu_ne_menyaetsya_i_kontekst_snimaetsya():
    ishod = ro.sdelki
    assert ishod is ppz.SDELKI
    with ppz.vhod_pozzhe(1):
        assert ro.sdelki is not ishod
    assert ro.sdelki is ishod
    with pytest.raises(RuntimeError):
        with ppz.vhod_pozzhe(1):
            raise RuntimeError("снять подмену и при ошибке")
    assert ro.sdelki is ishod
    with pytest.raises(ValueError):
        ppz.vhod_pozzhe(-1).__enter__()


def test_ryady_v_kontekste_0_ravny_osnovnym_i_1_otlichayutsya(tmp_path):
    """Сквозной счёт сборки: контекст с 0 даёт те же дневные ряды побитно, с 1 — другие."""
    from moex_volatility.kontr.pravila import para_paket as pa, para_paket_stroki as pst
    vd = K.napisat_karty(tmp_path)
    baza = pst.para_sborka(vd, "BG11", "BI03")
    r0 = K.schitat65(baza)[1].S1
    with ppz.vhod_pozzhe(0):
        r00 = K.schitat65(baza)[1].S1
    r1 = pa.raschitat(K.schitat65, baza, 1)[1].S1
    assert all((r0.ryady[t]["net"] == r00.ryady[t]["net"]).all() for t in K.BUM3)
    assert any(len(r0.ryady[t]["net"]) != len(r1.ryady[t]["net"]) or (r0.ryady[t]["net"] != r1.ryady[t]["net"]).any() for t in K.BUM3)
