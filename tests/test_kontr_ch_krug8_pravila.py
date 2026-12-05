"""K11: правила отбора круга 8 (U01–U08) на известном ответе (синтетика, независимый расчёт), ничьи по меньшему индексу, мутанты главных правил пойманы.

Мутант «пойман» = функция проверки известного ответа на мутанте возвращает False, на настоящем коде — True. Определения — KRUG_8_opredeleniya.md.
"""
from unittest import mock

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import krug8_karta as k8, krug8_pravila as pr

INF = np.inf
ravno = lambda a, b: list(map(int, a)) == list(b)


# ---- порядковый ранг ---------------------------------------------------------------------------------------------------------------------------------
def test_ranki_nichi_po_menshemu_indeksu_i_hvost_v_konce():
    assert ravno(pr.ranki(np.array([1.0, 3.0, 3.0, -INF, 2.0])), [3, 0, 1, 4, 2])
    assert ravno(pr.ranki(np.array([-INF, -INF, 0.0])), [1, 2, 0]), "хвост: ничья между −∞ — по индексу, после конечных"
    assert ravno(pr.ranki(np.array([INF, 5.0, INF])), [0, 2, 1]), "+∞ (Сортино без минусов) — впереди, ничья по индексу"
    with pytest.raises(ValueError):
        pr.ranki(np.array([np.nan, 1.0]))


# ---- U02 сумма рангов --------------------------------------------------------------------------------------------------------------------------------
SH = np.array([100.0, 5, 4, 3, 2, 1])             # ранги 0 1 2 3 4 5 (выброс у комбинации 0: сумма ЗНАЧЕНИЙ поставила бы её первой)
T = np.array([1.0, 6, 5, 4, 3, 2])                # ранги 5 0 1 2 3 4
SOR = np.array([3.0, 2, 1, 6, 5, 4])              # ранги 3 4 5 0 1 2
SUMMY = [8, 5, 8, 5, 8, 11]                       # суммы рангов; порядок: 1, 3 (ничья 5 — меньший индекс), 0, 2, 4 (ничья 8), 5


def znaet_u02(f):
    with mock.patch.object(pr, "TOP", 3):
        r = f(SH, T, SOR)
    return list(map(int, r["ks"])) == [1, 3, 0] and np.allclose(r["ocenki"], [5, 5, 8])


def test_U02_summa_rangov_izvestnyj_otvet():
    assert znaet_u02(pr.u02)
    assert ravno(pr.ranki(SH) + pr.ranki(T) + pr.ranki(SOR), SUMMY)
    with mock.patch.object(pr, "TOP", 6):
        assert ravno(pr.u02(SH, T, SOR)["ks"], [1, 3, 0, 2, 4, 5])


def test_U02_mutanty_pojmany():
    def mk(chto):
        def f(sh, t, sor):
            if chto == "znacheniya":
                s = -(sh + t + sor)                                                   # сумма значений вместо рангов
            elif chto == "bez_sortino":
                s = (pr.ranki(sh) + pr.ranki(t)).astype(float)
            elif chto == "bez_t":
                s = (pr.ranki(sh) + pr.ranki(sor)).astype(float)
            else:
                s = (pr.ranki(sh) + pr.ranki(t) + pr.ranki(sor)).astype(float)
            top = np.lexsort((-np.arange(len(s)) if chto == "indeks_naoborot" else np.arange(len(s)), s))[:pr.TOP]
            return {"ks": top, "ocenki": s[top]}
        return f
    assert znaet_u02(mk("verno"))
    for m in ("znacheniya", "bez_sortino", "bez_t", "indeks_naoborot"):
        assert not znaet_u02(mk(m)), m


# ---- U03 пересечение ---------------------------------------------------------------------------------------------------------------------------------
def u03_vhod():
    """K = 20: Шарп лучший у 0, 1, 2, …; t лучший у 3, затем 0, 1, затем остальные."""
    sh = 20.0 - np.arange(20)
    t = 1 - 0.01 * np.arange(20)
    t[[3, 0, 1]] = [10, 9, 8]
    return sh, t


def ref_u03(sh, t, min_n, p0=5, shag=5):
    """Независимый расчёт на списках: ранги — сортировкой (−оценка, индекс), пересечение — множествами."""
    K = len(sh)
    ord_sh, ord_t = sorted(range(K), key=lambda k: (-sh[k], k)), sorted(range(K), key=lambda k: (-t[k], k))
    for p in range(p0, 101, shag):
        n = int(np.ceil(K * p / 100 - 1e-12))
        s = sorted(set(ord_sh[:n]) & set(ord_t[:n]))
        if len(s) >= min_n:
            return s, p
    raise AssertionError


def test_U03_izvestnyj_otvet_rasshirenie_porogov():
    sh, t = u03_vhod()
    r = pr.u03(sh, t, min_n=2)
    assert ravno(r["ks"], [0, 1]) and r["procent"] == 15, "5 %: пусто; 10 %: {0}; 15 %: {0, 1} — набралось 2"
    assert ravno(pr.u03(sh, t, min_n=1)["ks"], [0]) and pr.u03(sh, t, min_n=1)["procent"] == 10
    r0 = pr.u03(sh, t, min_n=0)
    assert r0["procent"] == 5 and len(r0["ks"]) == 0, "при min_n = 0 уже пустое пересечение на 5 % удовлетворяет (граница «меньше» строгая)"


def test_U03_vsya_setka_pri_polnom_rashozhdenii_i_prochnost_konstant():
    sh, t = np.arange(12.0), np.arange(12.0)[::-1]                          # Шарп лучший у 11, t лучший у 0: пересечение растёт к середине
    r = pr.u03(sh, t)
    assert (pr.PROC0, pr.PROC_SHAG, pr.MIN_U03) == (5, 5, 10)
    assert ravno(r["ks"], list(range(1, 11))) and r["procent"] == 85
    assert ref_u03(sh, t, 10) == (list(range(1, 11)), 85)


@pytest.mark.parametrize("zerno", range(6))
def test_U03_ravno_nezavisimomu_raschetu_i_nichi_po_indeksu(zerno):
    rng = np.random.default_rng(zerno)
    sh, t = np.round(rng.integers(0, 6, 400) / 5.0, 9), np.round(rng.integers(0, 8, 400) / 7.0, 9)     # много ничьих
    t[rng.random(400) < 0.2] = -INF
    ks, p = ref_u03(sh, t, 10)
    r = pr.u03(sh, t)
    assert list(map(int, r["ks"])) == ks and r["procent"] == p and len(ks) >= 10
    assert np.allclose(r["gruppy"][0], sh[ks]) and np.allclose(r["gruppy"][1], t[ks])


def test_U03_mutanty_pojmany():
    sh, t = u03_vhod()
    znaet = lambda f: (lambda r: list(map(int, r[0])) == [0, 1] and r[1] == 15)(f(sh, t))

    def mk(sdvig=5, objedinenie=False, strogo=False, tolko_sh=False, min_n=2):
        def f(sh, t):
            K = len(sh)
            rs, rt = pr.ranki(sh), pr.ranki(sh if tolko_sh else t)
            for p in range(5, 101, sdvig):
                n = -(-K * p // 100)
                ks = np.flatnonzero(((rs < n) | (rt < n)) if objedinenie else ((rs < n) & (rt < n)))
                if (len(ks) > min_n) if strogo else (len(ks) >= min_n):
                    return ks, p
        return f
    assert znaet(mk())
    assert not znaet(mk(sdvig=20)) and not znaet(mk(objedinenie=True)) and not znaet(mk(strogo=True)) and not znaet(mk(tolko_sh=True))
    assert not znaet(lambda s, t: ((lambda r: (r["ks"], r["procent"]))(pr.u03(s, t, min_n=3))))


# ---- U04 / U05 две ступени ---------------------------------------------------------------------------------------------------------------------------
X1 = np.array([9.0, 8, 7, 6, 5, 4, 3, 2, 1, 0])
X2 = np.array([1.0, 5, 9, 2, 100, 100, 100, 100, 100, 100])


def znaet_stupeni(f):
    return list(map(int, f(X1, X2, 4, 2))) == [2, 1]


def test_dve_stupeni_izvestnyj_otvet_i_mutanty():
    assert znaet_stupeni(pr.dve_stupeni)
    assert not znaet_stupeni(lambda a, b, n1, n2: pr.luchshie(b, n2)), "вторая ступень по всей сетке"
    assert not znaet_stupeni(lambda a, b, n1, n2: pr.dve_stupeni(b, a, n1, n2)), "ступени переставлены (U04 вместо U05)"
    assert not znaet_stupeni(lambda a, b, n1, n2: pr.dve_stupeni(a, b, n1 + 1, n2)[:n2]), "кандидатов 5 вместо 4"
    assert not znaet_stupeni(lambda a, b, n1, n2: pr.luchshie(a, n2)), "одна ступень"
    assert ravno(pr.dve_stupeni(X1, X2, 4, 2)[::-1], [1, 2])


def test_dve_stupeni_nichi_vtoroj_stupeni_po_menshemu_indeksu():
    x2 = np.ones(10)
    assert ravno(pr.dve_stupeni(X1, x2, 4, 2), [0, 1]) and ravno(pr.dve_stupeni(X1, x2, 4, 3), [0, 1, 2])
    assert ravno(pr.dve_stupeni(np.ones(10), x2, 4, 2), [0, 1]), "первая ступень при ничьей — меньший индекс"


def test_dve_stupeni_hvost_t_vtoroj_stupeni_posle_konechnyh():
    x2 = np.array([-INF, 3.0, -INF, 2.0, 1.0, 0.0])
    assert ravno(pr.dve_stupeni(np.arange(6.0)[::-1], x2, 4, 3), [1, 3, 0]), "кандидаты 0–3; t конечны у 1, 3; хвост — по индексу (0)"


def test_U04_U05_ocenki_i_gruppy():
    sh, t = np.array([9.0, 8, 7, 6, 5, 4]), np.array([1.0, 5, 9, 2, 100, 100])
    with mock.patch.object(pr, "KANDIDATY", 4), mock.patch.object(pr, "TOP", 2):
        a = pr.u04(sh, t)
    assert ravno(a["ks"], [2, 1]) and np.allclose(a["ocenki"], [9, 5]) and np.allclose(a["gruppy"][0], [9, 5]), "U04: по Шарпу 4 кандидата (0–3), из них 2 по t — 2 (9) и 1 (5)"


def test_U05_izvestnyj_otvet():
    sh, t = np.array([9.0, 8, 7, 6, 5, 4]), np.array([1.0, 5, 9, 2, 100, 100])
    with mock.patch.object(pr, "KANDIDATY", 4), mock.patch.object(pr, "TOP", 2):
        r = pr.u05(sh, t)
    assert ravno(r["ks"], [1, 2]) and np.allclose(r["ocenki"], [8, 7]), "кандидаты по t: 4, 5, 2, 1; из них по Шарпу лучшие 1 (8) и 2 (7)"


# ---- U01 / U06 множества с повторами -----------------------------------------------------------------------------------------------------------------
def test_U01_tri_mnozhestva_s_povtorami_i_poryadok():
    sh, t, sor = np.array([5.0, 4, 3, 2, 1, 0]), np.array([0.0, 1, 5, 4, 3, 2]), np.array([5.0, 0, 1, 2, 3, 4])
    with mock.patch.object(pr, "TOP", 2):
        r = pr.u01(sh, t, sor)
    assert ravno(r["ks"], [0, 1, 2, 3, 0, 5]), "по Шарпу [0, 1]; по t [2, 3]; по Сортино [0, 5]"
    assert r["top10"] is None and len(r["gruppy"]) == 3 and np.allclose(r["ocenki"], [5, 4, 5, 4, 5, 4])
    assert np.bincount(r["ks"].astype(int))[0] == 2, "комбинация в двух множествах входит дважды (вес — число множеств)"


def test_U06_chetyre_okna_s_povtorami():
    shs = [np.array([5.0, 4, 3, 2, 1, 0]), np.array([0.0, 1, 2, 3, 4, 5]), np.array([1.0, 5, 1, 5, 1, 5]), np.array([5.0, 0, 0, 0, 0, 0])]
    with mock.patch.object(pr, "TOP", 2):
        r = pr.u06(shs)
    assert ravno(r["ks"], [0, 1, 5, 4, 1, 3, 0, 1]) and len(r["gruppy"]) == 4
    assert np.bincount(r["ks"].astype(int), minlength=6)[1] == 3 and len(set(r["ks"].tolist())) == 5 < len(r["ks"]), "повторы остаются (8 строк, 5 различных)"
    with mock.patch.object(pr, "TOP", 2):
        assert not ravno(pr.u06(shs[:1])["ks"], [0, 1, 5, 4, 1, 3, 0, 1])


# ---- U07 розыгрыш ничьих -----------------------------------------------------------------------------------------------------------------------------
def test_U07_izvestnyj_otvet_rozygrysh_tolko_pri_nichje():
    t = np.array([1.0, 1, 1, 1, 0.5, 3.0, 2.0, 2.0])
    u = np.array([0.9, 0.1, 0.5, 0.3, 0.0, 0.7, 0.8, 0.2])
    with mock.patch.object(pr, "TOP", 4):
        ks = pr.z03_sluchajno(t, u)
    assert ravno(ks, [5, 7, 6, 1]), "t: 5 (3,0); ничья 2,0 у 6 и 7 — по u: 7 (0,2), 6 (0,8); затем ничья 1,0 — по u: 1 (0,1)"
    with mock.patch.object(pr, "TOP", 4):
        assert not ravno(np.lexsort((-t, u))[:4], [5, 7, 6, 1]), "случайное число главным ключом — мутант"
        assert not ravno(pr.luchshie(t, 4), [5, 7, 6, 1]), "ничьи по индексу вместо розыгрыша — мутант"


def test_U07_zerno_i_povtory_vosproizvodimy_i_zavisyat_tolko_ot_nomera_kletki():
    a = pr.sluchajnyj_poryadok(100, "S1", "SBER", 2022, 0, 3)
    assert np.array_equal(a, pr.sluchajnyj_poryadok(100, "S1", "SBER", 2022, 0, 3))
    for kw in ({"povtor": 4}, {"sid": "S2"}, {"bumaga": "GAZP"}, {"god": 2023}, {"e": 1}):
        p = dict(sid="S1", bumaga="SBER", god=2022, e=0, povtor=3, **{})
        p.update(kw)
        assert not np.array_equal(a, pr.sluchajnyj_poryadok(100, p["sid"], p["bumaga"], p["god"], p["e"], p["povtor"])), kw
    assert pr.ZERNO_U07 == 20261207 and pr.POVTOROV_U07 == 50


def test_U07_nabory_menyayutsya_po_povtoram_lish_vnutri_gruppy_nichej_i_chastoty_blizki_k_ozhidaemym():
    t = np.concatenate([[5.0, 5.0, 5.0], np.ones(100), np.zeros(20)])
    r = pr.u07(t, "S1", "X", 2022, 0, povtorov=400)
    kp = r["ks_povtorov"]
    assert kp.shape == (400, 50) and all(len(set(x)) == 50 for x in kp.tolist())
    assert all(set([0, 1, 2]) <= set(x) and max(x) < 103 for x in kp.tolist()), "три строго лучших всегда внутри, нулевые — никогда"
    assert len({tuple(sorted(x)) for x in kp.tolist()}) > 300, "наборы разные: ничья на границе действительно разыгрывается"
    chastota = np.bincount(kp[:, 3:].ravel(), minlength=103)[3:] / 400
    assert np.all(np.abs(chastota - 47 / 100) < 0.12), "каждый из 100 равных входит в набор с частотой ≈ 47/100"
    assert ravno(r["ks"], kp[0]) and np.allclose(r["ocenki"], t[kp[0]])
    assert not np.array_equal(pr.u07(t, "S1", "X", 2023, 0, 5)["ks_povtorov"], pr.u07(t, "S1", "X", 2022, 0, 5)["ks_povtorov"])


def test_U07_bez_nichej_sovpadaet_s_Z03():
    t = np.round(np.random.default_rng(1).normal(size=300), 9)
    assert len(set(t.tolist())) == 300
    assert ravno(pr.u07(t, "S2", "Y", 2024, 2, 3)["ks_povtorov"][2], pr.yakor(t)["ks"]) and ravno(pr.u07(t, "S2", "Y", 2024, 2, 3)["ks_povtorov"][0], pr.yakor(t)["ks"])


# ---- U08 ≥ 5 входов и добор --------------------------------------------------------------------------------------------------------------------------
SH8 = np.array([5.0, 4, 3, 2, 1, 0])
VH8 = np.array([4, 5, 5, 1, 9, 5])               # допущены (≥ 5): 1, 2, 4, 5


def test_U08_izvestnyj_otvet_poroh_5_vklyuchitelno_i_dobor():
    with mock.patch.object(pr, "TOP", 3):
        r = pr.u08(SH8, VH8)
    assert ravno(r["ks"], [1, 2, 4]) and r["rezerv"] is False and np.allclose(r["ocenki"], [4, 3, 1]), "допущенных 4 ≥ 3: по Шарпу 1, 2, 4"
    with mock.patch.object(pr, "TOP", 5):
        r = pr.u08(SH8, VH8)
    assert ravno(r["ks"], [1, 2, 4, 5, 0]) and r["rezerv"] is True, "допущенных 4 < 5: все допущенные по Шарпу и добор лучшей из недопущенных (0)"
    with mock.patch.object(pr, "TOP", 6):
        assert ravno(pr.u08(SH8, VH8)["ks"], [1, 2, 4, 5, 0, 3]) and pr.MIN_VHODOV == 5


def test_U08_mutanty_pojmany():
    def mk(porog=5, strogo=False, dobor=True, shag=0):
        def f(sh, vh):
            adm = (vh > porog) if strogo else (vh >= porog + shag)
            ks = sorted(np.flatnonzero(adm).tolist(), key=lambda k: (-sh[k], k))
            if dobor:
                ks += sorted(np.flatnonzero(~adm).tolist(), key=lambda k: (-sh[k], k))
            return ks[:5]
        return f
    ok = [1, 2, 4, 5, 0]
    assert mk()(SH8, VH8) == ok
    assert mk(strogo=True)(SH8, VH8) != ok and mk(dobor=False)(SH8, VH8) != ok and mk(shag=1)(SH8, VH8) != ok
    assert [k for k in sorted(range(6), key=lambda k: (-SH8[k], k))][:5] != ok, "без допуска"


def test_yakor_i_Z03_odno_i_to_zhe():
    from moex_volatility.kontr.chestnyj import krug5_kriterii as kr
    t = np.round(np.random.default_rng(2).integers(0, 5, 500) / 4.0, 9)
    t[::7] = -INF
    assert ravno(pr.yakor(t)["ks"], kr.top([-t], 50))
    assert ravno(pr.yakor(t)["ks"], np.argsort(-t, kind="stable")[:50])


def test_karta_8_vosem_variantov_popytki_235_258():
    assert [v.nomer for v in k8.KARTA_8] == [f"U{i:02d}" for i in range(1, 9)] and k8.KONTROL == "U07" and k8.POISKI == tuple(f"u{i:02d}" for i in range(1, 9))
    assert all(v.sborka == "usr" and not v.filtr and v.okno == ("rash",) for v in k8.KARTA_8)
    assert k8.POPYTOK_PROSHLYH + 1 == 235 and k8.POPYTOK_PROSHLYH + 3 * 8 == k8.N_POPYTOK == 258
    assert [v.nomer for v in k8.KARTA_8 if v.imeet_rezerv] == ["U08"] and not k8.YAKOR.imeet_rezerv
