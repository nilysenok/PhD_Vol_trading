"""K39, честность: порча будущих баров (бары после бара решения B = 10:50 дня D и все следующие дни — у всех 17 бумаг, и сигнальных, и чужих) не меняет ни число сигналов дня,
ни набор торгующих бумаг, ни бар и сторону входа `impuls`; порча бара решения чужой бумаги (контроль значимости) число сигналов меняет. Для `ves` — набор входов разрыва не зависит от
баров после бара входа."""
import kontr_pr_k39 as T
import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import impuls, vnutridnevnye as vn

SIG = {"AFLT": T.LONG, "ALRS": T.SHORT, "HYDR": T.LONG}
D, B = 5, 6                                         # день D, бар решения B (10:50)


def porcha_budushchego(t, dni):
    dni = [list(x) for x in dni]
    dni[D] = dni[D][:B + 1] + [(70.0, 70.0, 70.0, 70.0)] * (len(dni[D]) - B - 1)      # бары после B дня D — другой уровень
    dni[D + 1] = K.pl(300.0)                                                              # следующий день — другой
    return dni


def porcha_bara_resheniya(t, dni):
    dni = [list(x) for x in dni]
    if t == "SBER":                                                                       # плоская бумага: на баре B закрытие 95 — теперь сигнал
        dni[D][B] = (100.0, 100.0, 95.0, 95.0)
    return dni


def itogi(porcha, m=3):
    ist, n = T.istochnik_i(SIG, porcha=porcha)
    p = T.variant_i(m)
    sd = T.sdelki_i(ist, p, n)
    chislo = impuls.chislo_signalov(ist, p, False, "osnovnaya")
    vhody = {t: [(r[0], r[1]) for r in sd[0][t]] for t in T.BUMAGI}
    return chislo, T.torgovali(sd, 0), {t: v for t, v in vhody.items() if v}


def test_porcha_budushchih_barov_ne_menyaet_signal():
    kont = itogi(None)
    assert kont[1] == ["AFLT", "ALRS", "HYDR"] and list(kont[0].values()) == [3]
    assert itogi(porcha_budushchego) == kont                                        # число сигналов, торгующие и бары / стороны входов — те же


def test_porcha_budushchih_barov_chuzhih_bumag_ne_menyaet_signal_svoej():
    def tolko_chuzhie(t, dni):
        return porcha_budushchego(t, dni) if t not in SIG else dni
    assert itogi(tolko_chuzhie) == itogi(None)


def test_kontrol_porcha_bara_resheniya_chuzhoj_bumagi_menyaet_chislo():
    chislo, torg, _ = itogi(porcha_bara_resheniya)
    assert list(chislo.values()) == [4] and torg == []                              # четвёртый сигнал: 4 > 3 — сделок нет нигде
    assert itogi(porcha_bara_resheniya, m=4)[1] == ["AFLT", "ALRS", "HYDR", "SBER"]


def test_ves_vhody_razryva_ne_zavisyat_ot_bar_posle_vhoda():
    def hvost(t, dni):
        dni = [list(x) for x in dni]
        dni[6] = dni[6][:1] + [(50.0, 50.0, 50.0, 50.0)] * (len(dni[6]) - 1)
        dni[7] = K.pl(10.0)
        return dni
    vh = []
    for por in (None, hvost):
        ist, _ = T.H.istochnik17({"AFLT": -5.0, "ALRS": 5.0}, porcha=por)
        pos, gro, kom, sdel = T.ryady(ist, T.variant_ves(2.0))
        vh.append({t: [(r[0], r[1]) for r in sdel[0][t][0]] for t in T.BUMAGI if len(sdel[0][t][0])})
    assert vh[0] == vh[1] and sorted(vh[0]) == ["AFLT", "ALRS"]
