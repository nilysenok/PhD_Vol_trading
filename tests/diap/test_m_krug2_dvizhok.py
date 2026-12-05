"""M3, раздел Б: новые поля движка круга 2 (карточка K2) — известный ответ на синтетическом кэше против независимого эталона
(test_m_sintez.otbor_etalon), честность (подмена цен с даты T), общие параметры с «разными рядами» (вариант 213), состав по
среднему сетки (8 бумаг из 17, делитель 17). Мутации: блок не сужает выбор; порядок «сначала сигнальная точка»; состав «ниже
медианы»."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_blok as B  # noqa: E402
import m_otbor as M  # noqa: E402
import test_m_chestnost as CH  # noqa: E402
import test_m_sintez as S  # noqa: E402
from m_chtenie import data_v_indeks  # noqa: E402

KOM = 0.0005
N_RM, N_EX = 2, 2  # сетка игрушечной стратегии S5: (3, 2, 2); номер конфигурации (i_sig·2 + i_rm)·2 + i_ex


@pytest.fixture(scope="module")
def kesh():
    return S.kesh_iz_cen({t: S.ceny(300 + i) for i, t in enumerate(("AAA", "BBB", "CCC"))})


def _karta(k, v, tikery=None):
    karta = []
    M.pozicii_strategii(k, "S5", M.normirovat(v), tikery=tikery, karta=karta)
    return karta


def _etalon_vybor(k, t, T, v, vybor_ex, vybor_sig, kk):
    """Независимый эталон выбора: средний критерий по конфигурациям каждой точки (ex, затем sig внутри), K лучших внутри."""
    sc = S.otbor_etalon(k, t, data_v_indeks(k.daty(t), T), v)  # (−критерий, −вторичный, номер, входы)
    dop = list(sc)
    for flag, tochka in ((vybor_ex, lambda c: c % N_EX), (vybor_sig, lambda c: c // (N_RM * N_EX))):
        if flag:
            sred = {}
            for x in dop:
                sred.setdefault(tochka(x[2]), []).append(-x[0])
            luchshaya = max(sorted(sred), key=lambda p: (np.mean(sred[p]), -p))
            dop = [x for x in dop if tochka(x[2]) == luchshaya]
    return [c for _, _, c, _ in sorted(dop)[:kk]]


def narushenie_bloka(k, vybor_ex, vybor_sig, kk, kriterij="sharp"):
    """None, если выбор движка совпал с эталоном на всех бумагах и датах переотбора; иначе описание; plus — число случаев,
    где блок меняет выбор по сравнению с обычным (предпосылка осмысленности теста)."""
    v = {"ansambl": kk, "kriterij": kriterij, "komissiya_otbora": KOM}
    if vybor_ex:
        v["vybor_ex"] = "blok"
    if vybor_sig:
        v["vybor_sig"] = "blok"
    Ts = M.daty_pereotbora(M.normirovat(v))
    for (_, t, d, cfgs) in _karta(k, v):
        ozh = _etalon_vybor(k, t, pd.Timestamp(d), v, vybor_ex, vybor_sig, kk)
        if cfgs != ozh:
            return f"{t} {d}: движок {cfgs}, эталон {ozh}"
    assert len(Ts) == 5
    return None


def _chislo_otlichij_ot_obychnogo(k, vybor_ex, vybor_sig, kk):
    v = {"ansambl": kk, "komissiya_otbora": KOM}
    vb = dict(v, **({"vybor_ex": "blok"} if vybor_ex else {}), **({"vybor_sig": "blok"} if vybor_sig else {}))
    return sum(a[3] != b[3] for a, b in zip(_karta(k, v), _karta(k, vb)))


@pytest.mark.parametrize("ex,sig,kk", [(True, False, 5), (False, True, 5), (True, True, 1), (True, False, 1), (True, True, 5)])
def test_m_krug2_vybor_blok_izvestnyj_otvet(kesh, ex, sig, kk):
    assert narushenie_bloka(kesh, ex, sig, kk) is None


def test_m_krug2_vybor_blok_kriterij_dohodnost_k_prosadke(kesh):
    assert narushenie_bloka(kesh, True, False, 5, "dohodnost_k_prosadke") is None


def test_m_krug2_vybor_blok_menyaet_vybor_a_ne_toj_zhe_top(kesh):
    """Предпосылка: на синтетике блок действительно сужает выбор (иначе известный ответ ничего не доказывал бы)."""
    assert _chislo_otlichij_ot_obychnogo(kesh, True, False, 5) > 0
    assert _chislo_otlichij_ot_obychnogo(kesh, False, True, 5) > 0


def test_m_krug2_mutaciya_blok_ne_suzhaet_vybor_lovitsya(kesh, monkeypatch):
    assert narushenie_bloka(kesh, True, False, 5) is None
    monkeypatch.setattr(B, "suzit_blok", lambda dopustimo, *a: dopustimo)
    assert narushenie_bloka(kesh, True, False, 5) is not None, "тест не поймал выбор без сужения до лучшей точки"


def test_m_krug2_mutaciya_blok_poryadok_sig_potom_ex_lovitsya(kesh, monkeypatch):
    assert narushenie_bloka(kesh, True, True, 1) is None and narushenie_bloka(kesh, True, True, 5) is None
    nastoyashchaya = B._luchshaya_tochka

    def suzit(dopustimo, ocenka, razmer, vybor_ex, vybor_sig):
        n_sig, n_rm, n_ex = razmer
        c = np.arange(n_sig * n_rm * n_ex)
        dopustimo = nastoyashchaya(dopustimo, ocenka, c // (n_rm * n_ex), n_sig)  # сначала сигнальная точка — ошибка порядка
        return nastoyashchaya(dopustimo, ocenka, c % n_ex, n_ex)

    monkeypatch.setattr(B, "suzit_blok", suzit)
    assert narushenie_bloka(kesh, True, True, 5) is not None or narushenie_bloka(kesh, True, True, 1) is not None, \
        "тест не поймал порядок «сначала сигнальная точка, затем слой исполнения»"


def test_m_krug2_blok_trebuet_chislovoj_ansambl_i_otbor_po_bumage():
    for plokho in ({"vybor_ex": "blok", "ansambl": "vse"}, {"vybor_sig": "blok", "ob_ekt": "obshchie"}, {"vybor_ex": "tochka"}):
        with pytest.raises(ValueError):
            M.normirovat(plokho)
    assert M.hash_opisaniya(M.normirovat({"ansambl": 5})) == M.hash_opisaniya(M.normirovat({"ansambl": 5}))
    assert M.hash_opisaniya(M.normirovat({"vybor_ex": "blok"})) != M.hash_opisaniya(M.normirovat({}))


# --- состав по среднему сетки на окне ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def kesh17():
    return S.kesh_iz_cen({f"T{i:02d}": S.ceny(400 + i) for i in range(17)})


def _sredn_sharp_etalon(k, T):
    """Эталон: средний по всем конфигурациям сетки Шарп окна отбора при комиссии KOM, по каждой бумаге."""
    v = M.normirovat({"komissiya_otbora": KOM})
    return {t: float(np.mean([-x[0] for x in S.otbor_etalon(k, t, data_v_indeks(k.daty(t), T), v)])) for t in k.tikery}


def test_m_krug2_sostav_po_srednemu_torguyut_8_iz_17_delitel_17(kesh17):
    v = M.normirovat({"sostav": "po_srednemu_setki_okna", "komissiya_otbora": KOM, "strategiya": "S5"})
    karta = []
    itog = M.pozicii_strategii(kesh17, "S5", v, karta=karta)
    Ts = M.daty_pereotbora(v)
    for T in Ts[:-1]:  # 2026-01-01 — хвост
        sr = _sredn_sharp_etalon(kesh17, T)
        med = float(np.median(list(sr.values())))
        ozhidaemye = {t for t, x in sr.items() if x > med}
        torguyut = {t for (_, t, d, cfgs) in karta if d == str(T.date()) and cfgs}
        assert len(ozhidaemye) == 8 and torguyut == ozhidaemye, (T, torguyut ^ ozhidaemye)
        for t in kesh17.tikery:  # не из состава — позиция 0 весь период
            i0 = data_v_indeks(kesh17.daty(t), T)
            i1 = data_v_indeks(kesh17.daty(t), T + pd.DateOffset(years=1))
            if t not in ozhidaemye:
                assert not itog[t][1][i0 - itog[t][0]:i1 - itog[t][0]].any(), (t, T)
    fr = M.vychislit(kesh17, v)["S5"]
    assert fr["ticker"].nunique() == 17  # делитель портфеля остаётся 17 (не число торгующих)


def test_m_krug2_sostav_deliteli_17_v_sharpe(kesh17):
    """Шарп варианта по таблице позиций = Шарп портфеля, где все 17 бумаг входят в делитель (неторгующие — нулями)."""
    import l2_vesa as V
    v = M.normirovat({"sostav": "po_srednemu_setki_okna", "komissiya_otbora": KOM, "strategiya": "S5"})
    fr = M.vychislit(kesh17, v)["S5"]
    net, _ = V.wide_net(fr[fr["date"] <= pd.Timestamp("2025-12-30")])
    assert net.shape[1] == 17 and (net.abs().sum() == 0).sum() < 17


def test_m_krug2_vyshe_mediany_strogo_i_chetnoe_chislo():
    assert B.vyshe_mediany({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}) == {"c", "d"}
    assert B.vyshe_mediany({"a": 1.0, "b": 1.0, "c": 1.0}) == set()  # равные — не выше медианы
    assert B.vyshe_mediany({"a": 1.0, "b": 2.0, "c": 3.0}) == {"c"} and B.vyshe_mediany({}) == set()


def test_m_krug2_mutaciya_sostav_nizhe_mediany_lovitsya(kesh17, monkeypatch):
    def vybor():
        v = M.normirovat({"sostav": "po_srednemu_setki_okna", "komissiya_otbora": KOM})
        karta = []
        M.pozicii_strategii(kesh17, "S5", v, karta=karta, tikery=kesh17.tikery[:4])
        T = M.daty_pereotbora(v)[0]
        sr = _sredn_sharp_etalon(kesh17, T)
        med = float(np.median(list(sr.values())))
        return {t for (_, t, d, c) in karta if d == str(T.date()) and c}, {t for t in kesh17.tikery[:4] if sr[t] > med}

    a, b = vybor()
    assert a == b
    monkeypatch.setattr(B, "vyshe_mediany", lambda sr: {t for t, x in sr.items() if x < float(np.median(list(sr.values())))})
    a2, b2 = vybor()
    assert a2 != b2, "тест не поймал состав «ниже медианы»"


def test_m_krug2_sostav_ne_zavisit_ot_nabora_tikerov_zadachi(kesh17):
    """Медиана — по всем бумагам кэша, даже если задача считает одну бумагу."""
    v = {"sostav": "po_srednemu_setki_okna", "komissiya_otbora": KOM}
    polnyj = {(t, d): c for (_, t, d, c) in _karta(kesh17, v)}
    odna = {(t, d): c for (_, t, d, c) in _karta(kesh17, v, tikery=["T03"])}
    assert odna and all(polnyj[k] == c for k, c in odna.items())


# --- общие параметры + «разные ряды» (вариант 213) -------------------------------------------------------------------------
def _kesh_obshchie_dubli():
    lr = np.where(np.arange(len(S.DNI)) % 3 == 0, -1.0, 1.0) * 0.01 * (1.5 + np.sin(np.arange(len(S.DNI))))
    ideal = np.sign(lr).astype(np.int8)
    slabaya = np.where(np.arange(len(lr)) % 5 == 0, ideal, 0).astype(np.int8)
    nul = np.zeros_like(ideal)
    rows = np.array([ideal, ideal.copy(), slabaya, nul])  # строки 0 и 1 — один ряд на обеих бумагах
    return S.kesh_iz_rjadov({"AAA": rows, "BBB": rows.copy()}, {"AAA": lr, "BBB": lr})


def test_m_krug2_obshchie_raznye_ryady_ubiraet_dubli_na_vseh_bumagah():
    k = _kesh_obshchie_dubli()
    c = {"ob_ekt": "obshchie", "ansambl": 5, "komissiya_otbora": KOM}
    assert sorted(_karta(k, c)[0][3]) == [0, 1, 2, 3]  # без флага дубль берётся (все четыре строки)
    assert all(sorted(x[3]) == [0, 2, 3] for x in _karta(k, {**c, "ansambl_po_raznym_ryadam": True}))  # с флагом R1 — дубль R0
    with pytest.raises(ValueError):
        M.normirovat({"ansambl": "vse", "ansambl_po_raznym_ryadam": True})


def test_m_krug2_obshchie_raznye_ryady_dolya_pribylnyh_bumag():
    k = _kesh_obshchie_dubli()
    v = {"ob_ekt": "obshchie", "kriterij": "dolya_pribylnyh_bumag", "ansambl": 5, "komissiya_otbora": KOM,
         "ansambl_po_raznym_ryadam": True}
    for x in _karta(k, v):
        assert len(x[3]) == 3 and not {0, 1} <= set(x[3]), x  # из дублей 0 и 1 остаётся один


# --- честность новых полей: подмена цен с даты T -----------------------------------------------------------------------------
@pytest.mark.parametrize("v", [{"vybor_ex": "blok", "ansambl": 5}, {"vybor_ex": "blok", "vybor_sig": "blok", "ansambl": 5},
                               {"vybor_ex": "blok", "kriterij": "dohodnost_k_prosadke", "ansambl_po_raznym_ryadam": True},
                               {"sostav": "po_srednemu_setki_okna"},
                               {"sostav": "po_srednemu_setki_okna", "kriterij": "dohodnost_k_prosadke", "ansambl_po_raznym_ryadam": True},
                               {"ob_ekt": "obshchie", "kriterij": "dolya_pribylnyh_bumag", "ansambl_po_raznym_ryadam": True},
                               {"ob_ekt": "obshchie", "kriterij": "dohodnost_k_prosadke"}])
def test_m_krug2_chestnost_novyh_polej_podmena_cen(v):
    for T in CH._daty_proverki(v):
        assert CH.narushenie(v, T) is None, (v, T)
