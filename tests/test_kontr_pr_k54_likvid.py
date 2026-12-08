"""K54: `razryv_otkr.porog_likvid` — известные ответы на 17 бумагах (ранг по обороту: независимая формула `T51.top`), пороги сторон ликвидных / остальных, ранг тем же кодом, что `oborot_rang`, окно оборота без дня D,
`ili` берёт пороги дня по рангу (сверка с прежним путём `porog_storon`), `maks_signalov` считает сигналы по действующим порогам, честность. Сети и настоящих данных нет.
17 бумаг: история `HIST20`, день D = 24, окно сигнала 20; бумага с `z` = −s открывается в `T49.otkr(s)`; объём — `obem(тикер, день, бар)`, по умолчанию 1e5·(номер бумаги + 1)."""
import kontr_pr_k51 as T
import kontr_pr_k49 as T49
import pytest

BUMAGI = T.BUMAGI


def BAZA(t, d, b):
    return 1e5 * (BUMAGI.index(t) + 1)


TOP8 = T.top(BAZA, 5, 8)


def P(ps=(2.0, 2.0), likvid=(1.0, 1.0), okno=5, luchshie=8, **kw):
    return T.pravila(porog_storon={"dlinnye": ps[0], "korotkie": ps[1]}, porog_likvid={"okno": okno, "luchshie": luchshie, "dlinnye": likvid[0], "korotkie": likvid[1]}, **kw)


def torguyut(z, p, obem=BAZA, e=0):
    return T.sd17(T.dni17({t: z for t in BUMAGI}), p, obem, e=e)


def test_likvidnye_torguyut_po_nizkomu_porogu_ostalnye_po_vysokomu():
    assert set(torguyut(-1.5, P())) == TOP8 and len(TOP8) == 8                      # |z| = 1,5: порог 1,0 (ликвидные) пройден, 2,0 (остальные) — нет
    assert set(torguyut(-2.5, P())) == set(BUMAGI)                                  # |z| = 2,5 выше обоих порогов
    assert torguyut(-0.5, P()) == {}                                                # ниже обоих


def test_pokupka_i_prodazha_po_svoim_porogam():
    assert set(torguyut(1.5, P())) == TOP8 and all(v == -1.0 for v in torguyut(1.5, P()).values())          # продажа: порог 1,0 у ликвидных
    assert torguyut(1.5, P(likvid=(1.0, 3.0))) == {} and set(torguyut(-1.5, P(likvid=(1.0, 3.0)))) == TOP8   # продажа ликвидных — порог 3,0; покупка — 1,0
    assert set(torguyut(1.5, P(likvid=(3.0, 1.0)))) == TOP8 and torguyut(-1.5, P(likvid=(3.0, 1.0))) == {}
    assert set(torguyut(-1.5, P(ps=(1.0, 5.0), likvid=(2.0, 2.0)))) == set(BUMAGI) - TOP8      # у остальных (покупка 1,0) торгуют остальные: ликвидные с порогом 2,0 — нет


@pytest.mark.parametrize("e", [0, 1])
def test_oba_ispolneniya_odinakovy_po_otboru(e):
    assert set(torguyut(-1.5, P(), e=e)) == TOP8


def test_rang_tem_zhe_kodom_chto_oborot_rang():
    assert set(torguyut(-3.0, T.pravila(oborot_rang={"okno": 5, "luchshie": 8}))) == TOP8 == set(torguyut(-1.5, P()))


@pytest.mark.parametrize("okno", [5, 10, 20])
def test_okno_oborota_i_nesimmetrichnaya_istoriya(okno):
    def obem(t, d, b):
        return BAZA(t, d, b) * (1 + (30 if t == "AFLT" and d < 15 else 0))              # AFLT был самой ликвидной бумагой раньше, не в последние дни
    et = T.top(obem, okno, 8)
    assert set(torguyut(-1.5, P(okno=okno), obem)) == et
    assert ("AFLT" in et) == (okno >= 20)                                                # контроль: окно 5 и 10 не видит старых дней, окно 20 — видит


def test_luchshie_chislo_bumag():
    for n in (1, 3, 12):
        assert set(torguyut(-1.5, P(luchshie=n))) == T.top(BAZA, 5, n)


def test_ranzhirovanie_pri_ravenstve_po_tikeru():
    assert set(torguyut(-1.5, P(), obem=lambda t, d, b: 1e6)) == T.top(lambda t, d, b: 1e6, 5, 8)


def test_den_D_ne_vhodit_v_okno_oborota():
    def obem(t, d, b):
        return BAZA(t, d, b) * (1000 if t == "AFLT" and d == 24 else 1)                  # у AFLT огромный оборот только в день D
    assert "AFLT" not in torguyut(-1.5, P(), obem) and "AFLT" in torguyut(-1.5, P(), lambda t, d, b: BAZA(t, d, b) * (1000 if t == "AFLT" and d == 23 else 1))     # контроль: день D − 1 входит


def test_ili_beryot_porogi_dnya_po_rangu():
    ili = {"sila": "polosa_doh", "okno": 20, "porog": 2.0}
    z = {t: -(0.4 + 0.15 * i) for i, t in enumerate(BUMAGI)} | {BUMAGI[3]: 1.4, BUMAGI[9]: 1.9}      # разные |z| у бумаг, две продажи

    def itog(p):
        return T.sd17(T.dni17(z), p, BAZA)
    s_l = itog(P(ili=ili))
    plain = lambda ps: itog(T.pravila(porog_storon={"dlinnye": ps, "korotkie": ps}, ili=ili))
    lik, ost = plain(1.0), plain(2.0)
    assert s_l == {t: (lik if t in TOP8 else ost)[t] for t in BUMAGI if t in (lik if t in TOP8 else ost)} and s_l


@pytest.mark.parametrize("maks,torguyut_", [(7, 0), (8, 8), (17, 8)])
def test_maks_signalov_schitaet_signaly_po_deystvuyuschim_porogam(maks, torguyut_):
    assert len(torguyut(-1.5, P(maks_signalov=maks))) == torguyut_                  # сигналов 8 (только ликвидные)
    assert len(torguyut(-2.5, P(maks_signalov=8))) == 0 and len(torguyut(-2.5, P(maks_signalov=17))) == 17      # при |z| = 2,5 сигналов 17


def test_chestnost_porcha_dnya_D_i_posle_ne_menyaet_rang():
    """Ранг оборота — по дням до D: объёмы дня D меняют не отбор (контроль: объёмы дня D − 1 — меняют)."""
    def obem(den):
        return lambda t, d, b: BAZA(t, d, b) * (500 if t == "AFLT" and d == den else 1)
    baza = set(torguyut(-1.5, P()))
    assert set(torguyut(-1.5, P(), obem(24))) == baza and set(torguyut(-1.5, P(), obem(23))) != baza
    assert baza == TOP8


def test_chestnost_bumaga_vne_17_ne_rangiruetsya():
    from moex_volatility.kontr.pravila import porog_likvid
    import kontr_pr_k28 as K
    ist = K.istochnik([K.pl(100.0)] * 3)
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    p = P()
    assert porog_likvid.dopusk_dnej(ist, vh, "XXXX", p, False, "osnovnaya").tolist() == [False, False, False]
