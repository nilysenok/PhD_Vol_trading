"""K10: счёт круга 4 — известный ответ для сборки (усреднение набора по годам) и для раздачи задач выбора (общий вид — одна задача на стратегию и год, «один раз» — по окну первого
года использования). Куб не нужен: подставляются маленькие заменители куба и выбора."""
from unittest import mock

import numpy as np

from moex_volatility.kontr.chestnyj import dvizhok, krug4_schet as ks, krug4_varianty as kv


class FakeKub:
    """Куб из 5 комбинаций × 8 строк (годы 2022–2025 по 2 строки), две бумаги."""

    P = np.array([[1, 1, -1, 0, 1, 1, 0, 0], [1, -1, -1, 0, 1, 0, 0, 0], [0, 1, 1, 1, -1, -1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1], [-1, -1, 0, 0, 0, 0, 0, 0]], np.int8)

    def bumagi(self):
        return ["A", "B"]

    def granicy_goda(self, t, g):
        a = (g - 2022) * 2
        return a, a + 2

    def poz(self, sid, t):
        return self.P


def vybory(naborov):
    return {(sid, t, g): {"ks": np.array(naborov[g]), "ocenki": np.zeros(len(naborov[g]))} for sid in dvizhok.STRATEGII for t in ("A", "B") for g in ks.GODY}


def test_pozicii_srednee_nabora_po_godam_izvestnyj_otvet():
    nab = {2022: [0, 1], 2023: [2], 2024: [0, 1, 2, 3], 2025: [3, 4]}
    p = ks.pozicii_varianta(FakeKub(), vybory(nab))
    ozhid = np.array([(1 + 1) / 2, (1 - 1) / 2,                                    # 2022: среднее комбинаций 0 и 1 на строках 0–1
                      1, 1,                                                        # 2023: комбинация 2 на строках 2–3
                      (1 + 1 - 1 + 1) / 4, (1 + 0 - 1 + 1) / 4,                    # 2024: среднее четырёх на строках 4–5
                      (1 + 0) / 2, (1 + 0) / 2], float)                            # 2025: комбинации 3 и 4 на строках 6–7
    assert np.allclose(p["S1"]["A"], ozhid) and np.allclose(p["S2"]["B"], ozhid) and p["S1"]["A"].dtype == float


def test_pozicii_nabor_iz_odnoj_kombinacii_raven_ee_stroke_a_pustoj_nabor_nol():
    p = ks.pozicii_varianta(FakeKub(), vybory({2022: [3], 2023: [3], 2024: [3], 2025: []}))
    assert p["S1"]["A"].tolist() == [1, 1, 1, 1, 1, 1, 0, 0]                       # 2025: пустой набор — позиция ровно 0, не NaN


def test_zadachi_obshchego_vida_na_strategiyu_i_god_ostalnyh_na_strategiyu_i_bumagu():
    with mock.patch.object(ks, "_KUB", FakeKub()):
        obsh = ks._zadachi((("rash",), "obshchie_n", "n50", 0, False), 0)
        odin = ks._zadachi((("rash",), "top_n", "n50", 0, False), 0)
    assert len(obsh) == 2 * 4 and all(z[3] is None for z in obsh) and len(odin) == 2 * 2 and {z[3] for z in odin} == {"A", "B"}


def test_zadacha_fiks_schitaetsya_odin_raz_po_oknu_pervogo_goda_a_obshchij_poluchaet_vse_bumagi():
    vyzovy = []

    def fake(kub, klyuch, sid, t, god, e, bumagi=None):
        vyzovy.append((god, bumagi))
        return {"ks": np.array([god]), "ocenki": np.zeros(1), "rezerv": None}

    with mock.patch.object(ks, "_KUB", FakeKub()), mock.patch.object(ks.krug4_vybor, "vybor", fake):
        sid, t, res = ks._zadacha(((("fiks", 2021), "top_n", "n50", 0, False), 0, "S1", "A", ks.GODY))
        assert sorted(res) == list(ks.GODY) and {int(r["ks"][0]) for r in res.values()} == {2022} and [c[0] for c in vyzovy] == [2022]   # один счёт на все четыре года
        vyzovy.clear()
        sid, t, res = ks._zadacha(((("rash",), "obshchie_n", "n50", 0, False), 0, "S2", None, (2024,)))
        assert t is None and list(res) == [2024] and vyzovy == [(2024, ["A", "B"])]
    assert kv.KARTA_4[6].okno == ("fiks", 2021) and kv.KARTA_4[7].poisk == "obshchie_n"
