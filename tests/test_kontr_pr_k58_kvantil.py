"""K58: `ili` с `sila = kvantil` {okno, porog_storon {dlinnye q_l, korotkie q_s}} — условие стороны: доля p значений |g| за `okno` предыдущих дней, строго меньших |g(D)|, не меньше q (длинная — разрыв вниз, короткая — вверх).
Известные ответы считаются независимо (`kontr_pr_k58.doli`: цикл по окну). Основное условие в примерах не выполняется (пороги 50): сделку даёт только `kvantil`."""
import pytest

import kontr_pr_k58 as H

C = H.CENY                      # цены дней 0…7; |g| дней 3…7: 0,01 · 0,0099 · 0,02 · 0,0196 · 0
VNIZ, VVERH = 98.5, 101.5       # |g(D)| = 0,015: строго меньших в окне 3 (0,01; 0,0099; 0) → p = 0,6
NICHYA = 101.0                  # |g(D)| равен |g| дня 3 (одно число): строго меньших 2 (0,0099; 0) → p = 0,4; «не больше» дало бы 0,6


def test_izvestnye_doli_okna():
    assert H.doli(C + [VVERH], 5, 8) == 0.6 and H.doli(C + [NICHYA], 5, 8) == 0.4 and H.doli(C + [VNIZ], 5, 8) == 0.6


@pytest.mark.parametrize("e", [0, 1])
def test_storona_po_znaku_razryva_i_svoemu_porogu(e):
    """Разрыв вверх при p = 0,6: короткая при q_s ≤ 0,6, длинной нет; разрыв вниз: длинная при q_l ≤ 0,6, короткой нет; пороги сторон независимы."""
    assert H.storona(C + [VVERH], 0.99, 0.6, e=e) == -1 and H.storona(C + [VVERH], 0.6, 0.99, e=e) is None
    assert H.storona(C + [VNIZ], 0.6, 0.99, e=e) == 1 and H.storona(C + [VNIZ], 0.99, 0.6, e=e) is None


@pytest.mark.parametrize("e", [0, 1])
def test_granica_p_ravno_q_vklyuchena_i_strogo_men_shie(e):
    """p = 0,4 при ничьей: q = 0,4 — сделка (граница включена), q = 0,41 — нет."""
    assert H.storona(C + [NICHYA], 0.99, 0.4, e=e) == -1
    assert H.storona(C + [NICHYA], 0.99, 0.41, e=e) is None


@pytest.mark.parametrize("q", [0.2, 0.4, 0.6, 0.8, 0.999])
def test_reshenie_ravno_nezavisimomu_perebory(q):
    for ceny in (C + [VVERH], C + [VNIZ], C + [NICHYA], C + [100.0]):
        sig = 0 if ceny[-1] == 100.0 else (-1 if ceny[-1] > 100.0 else 1)       # сторона по знаку разрыва: вверх — короткая
        ozh = sig if sig and H.doli(ceny, 5, 8) >= q else None
        assert H.storona(ceny, q, q) == (ozh or None)


def test_menshe_okno_znachenij_uslovie_lozhno():
    """День D = 5 при окне 5: в окне (дни 0…4) день 0 без g — значений 4 < 5: условие ложно, хотя доля по четырём равна 1 (разрыв 10 % больше всех)."""
    ceny = [100.0, 100.5, 100.0, 100.5, 100.0, 110.0]
    assert H.doli(ceny, 5, 5) is None and H.storona(ceny, 0.5, 0.5) is None
    pervyj = [100.0, 100.5, 100.0, 100.5, 100.0, 100.5]                                                   # день 6 — первый с полным окном (дни 1…5)
    assert H.doli(pervyj + [110.0], 5, 6) == 1.0 and H.storona(pervyj + [110.0], 0.5, 0.5) == -1


def test_okno_dlinnee_istorii_bez_oshibki_i_bez_signala():
    assert H.storona(C + [VVERH], 0.5, 0.5, okno=500) is None


def test_den_D_ne_vhodit_v_istoriyu():
    """Окно D−5…D−1 (3 строго меньших из 5 → p = 0,6); с днём D окно было бы дни D−4…D (меньших 2 → 0,4) — сделки не было бы."""
    assert H.storona(C + [VVERH], 0.99, 0.6) == -1 and H.storona(C + [VVERH], 0.99, 0.61) is None


def test_nulevoj_razryv_i_ploskaya_istoriya_signala_net():
    assert H.storona([100.0] * 9, 0.01, 0.01) is None
    assert H.storona(C + [100.0], 0.01, 0.01) is None                                                    # g = 0: сторона не определена
