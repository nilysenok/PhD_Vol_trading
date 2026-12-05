"""K11: якорь круга 7 — «50 лучших по t, усреднение, ничьи по меньшему индексу» через код круга 7 даёт строки Z03 из KRUG_5.csv (все три исполнения), долю ничьих из KRUG_5_nichi.csv
и выбор Z03 из кэша круга 5. Живые проверки на настоящем кубе (клетки) не требуют счёта; проверка готовой таблицы KRUG_7_yakor.csv — после счёта. Без сети."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.chestnyj import krug5_vybor as kv5, krug7_karta as k7, krug7_vybor as kv7, krug7_yakor as ya
from moex_volatility.kontr.chestnyj.kub_chtenie import Kub

DOCS = Path(__file__).resolve().parents[1] / "docs/plany/kontr/chestnyj"
KUB = Path(__file__).resolve().parents[1] / "moex_volatility/kontr/out/kub/k6_2026-12-04"
POKAZATELI = ya.POKAZATELI


def test_yakor_ne_variant_karty_i_ravnyaetsya_Z03_po_opredeleniyu():
    assert k7.YAKOR not in k7.KARTA_7 and k7.YAKOR.n == 50 and k7.YAKOR.okno == ("rash",) and k7.YAKOR.ic == 0 and k7.YAKOR.nichya == "indeks" and k7.YAKOR.sborka == "usr" and not k7.YAKOR.obshchie


@pytest.mark.parametrize("sid,t,god,e", [("S1", "SBER", 2022, 0), ("S2", "LKOH", 2023, 1), ("S1", "MOEX", 2025, 2)])
def test_vybor_yakorya_na_nastoyashchem_kube_raven_kodu_Z03_kruga_5(sid, t, god, e):
    if not KUB.exists():
        pytest.skip("куб не найден")
    kub = Kub(KUB)
    z, y = kv5.vybor(kub, sid, t, god, e, "t_godov"), kv7.vybor(kub, sid, t, god, e, k7.YAKOR.klyuch, 50)
    assert list(z["ks"]) == list(y["ks"]) and np.array_equal(z["ocenki"], y["ocenki"]) and len(y["ks"]) == 50


def test_nabory_z03_sravnenie_s_keshem_lovit_raznicu(tmp_path):
    """Известный ответ сверки с кэшем: совпавший набор считается, изменённый — нет, нет файла — не сравнивается."""
    import pickle
    r = {"ks": np.array([3, 1, 2]), "ocenki": np.zeros(3)}
    res = {("ЯКОРЬ", 0): {"vybory": {("S1", "A", 2022): r, ("S1", "B", 2022): r, ("S1", "C", 2022): r}}}
    (tmp_path / "z5_S1_A_e0_9.pkl").write_bytes(pickle.dumps({2022: {"t_godov": {"ks": np.array([3, 1, 2])}}}))
    (tmp_path / "z5_S1_B_e0_9.pkl").write_bytes(pickle.dumps({2022: {"t_godov": {"ks": np.array([1, 3, 2])}}}))
    assert ya.nabory_z03(res, 0, tmp_path) == (2, 1)
    assert ya.nabory_z03(res, 0, tmp_path / "net") == (0, 0)


# ---- готовая таблица якоря (после счёта) ----------------------------------------------------------------------------------------------------------------
def _gotov(imya):
    f = DOCS / imya
    if not f.exists():
        pytest.skip(f"{imya} ещё не посчитан")
    return pd.read_csv(f)


def test_KRUG_7_yakor_raven_Z03_iz_KRUG_5_vo_vseh_trekh_ispolneniyah():
    y, d5, n5 = _gotov("KRUG_7_yakor.csv"), pd.read_csv(DOCS / "KRUG_5.csv"), pd.read_csv(DOCS / "KRUG_5_nichi.csv")
    assert len(y) == 3 and list(y.ispolnenie) == ["zakrytie_d", "otkrytie_d1", "zakrytie_d1"] and list(y.popytka) == [166, 167, 168]
    for r in y.itertuples():
        z = d5[(d5.variant == "Z03") & (d5.ispolnenie == r.ispolnenie)].iloc[0]
        for c in POKAZATELI:
            assert abs(getattr(r, c) - z[c]) < 1e-9, (r.ispolnenie, c)
        assert r.planka == z.planka and r.vyrozhdennyj == z.vyrozhdennyj and r.maks_raznica_s_Z03 < 1e-9
        n = n5[(n5.variant == "Z03") & (n5.ispolnenie == r.ispolnenie)].iloc[0]
        assert abs(r.dolya_nichej - n.dolya_kletok_vse_50_ocenok_ravny) < 1e-12 and abs(r.dolya_nichej_krug5 - n.dolya_kletok_vse_50_ocenok_ravny) < 1e-12
        assert r.nabory_sravneno_s_keshem_Z03 in (0, 136) and r.nabory_ravny_keshu_Z03 == r.nabory_sravneno_s_keshem_Z03


def test_KRUG_7_yakor_nabory_sravneny_s_keshem_Z03():
    y = _gotov("KRUG_7_yakor.csv")
    if (y.nabory_sravneno_s_keshem_Z03 == 0).all():
        pytest.skip("кэша Z03 круга 5 нет — выбор не сверялся")
    assert (y.nabory_sravneno_s_keshem_Z03 == 136).all() and (y.nabory_ravny_keshu_Z03 == 136).all()
