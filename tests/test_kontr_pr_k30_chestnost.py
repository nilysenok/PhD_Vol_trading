"""K30, G3–G4: честность и кэш `razryv_otkr.sila = polosa_razryva`. Порча баров дня D после первого бара (O) и всех баров дней > D не меняет сигнала и входов дней ≤ D; контроль значимости —
порча самого первого бара (O) дня D и закрытия дня D−1 (C(D−1) входит в G(D) и в окно следующих дней) их меняет. Кэш: все упорядоченные пары вариантов (полоса разрывов, z, полоса закрытий,
дивиденды, рынок, исполнение выхода) на общем источнике = свежий; мутант «допуск кэшируется на источнике по тикеру» ловится."""
import itertools

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k30 as P
from moex_volatility.kontr.pravila import razryv_otkr as ro, signaly, vnutridnevnye as vn
from test_kontr_pr_k28_chestnost import portit, sluchajnyj_indeks

N = 60
BLOK = P.blok(okno=8, porog=1.0)


def schet(df, idf, e):
    """(длинная, короткая по дням; номера баров входа) S2 `polosa_razryva` на барах `df`."""
    ist = signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: idf, None)
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    sig = [s.copy() for s in ro.signal(vh, vn.Dni(vh), ro.RazryvOtkr(**BLOK))]
    x = K.baru(ist, P.pravila_s2(BLOK), ro, es=(e,))
    return sig, x[3][e]["AFLT"][0][:, 0].astype(int).tolist()


@pytest.mark.parametrize("e", [0, 1])
def test_porcha_barov_posle_otkrytiya_dnya_ne_menyaet_signala(e):
    dni, _, _, _ = P.sluchajnye_dni(11, N)
    df, idf = K.df_iz(dni), K.indeks_df(N)
    sig, vhody = schet(df, idf, e)
    dk = next(k for k in range(15, N) if (sig[0][k] or sig[1][k]) and any(v // K.NB == k for v in vhody))
    assert sum(int(s.sum()) for s in sig) >= 3
    sig2, vhody2 = schet(portit(df, dk * K.NB), idf, e)                              # испорчены все бары после первого бара дня D
    assert all(a[:dk + 1].tolist() == b[:dk + 1].tolist() for a, b in zip(sig, sig2))
    assert [v for v in vhody if v <= dk * K.NB + 1] == [v for v in vhody2 if v <= dk * K.NB + 1]
    kor = bool(sig[1][dk])                                                          # сигнал дня D — короткая (G(D) велик): O вниз / C(D−1) вверх убирают его; у длинной — наоборот
    sig3, _ = schet(portit(df, 0, umn=0.5 if kor else 1.5, tol=dk * K.NB), idf, e)   # контроль значимости: порча самого первого бара (O) дня D
    assert any(a[dk] != b[dk] for a, b in zip(sig, sig3))
    sig4, _ = schet(portit(df, 0, umn=1.5 if kor else 0.5, tol=dk * K.NB - 1), idf, e)   # контроль: порча закрытия дня D−1 (последний бар дня D−1)
    assert any(a[dk] != b[dk] for a, b in zip(sig, sig4))


def test_porcha_budushchih_dnej_ne_menyaet_signalov_proshlyh():
    """Порча всех баров дней > D (включая их открытия) не меняет сигналов дней ≤ D."""
    dni, _, _, _ = P.sluchajnye_dni(12, N)
    df, idf = K.df_iz(dni), K.indeks_df(N)
    sig, _ = schet(df, idf, 0)
    dk = 30
    sig2, _ = schet(portit(df, (dk + 1) * K.NB - 1), idf, 0)
    assert all(a[:dk + 1].tolist() == b[:dk + 1].tolist() for a, b in zip(sig, sig2))
    assert any(a[dk + 1:].tolist() != b[dk + 1:].tolist() for a, b in zip(sig, sig2))    # контроль: будущие дни порча меняет


TIK3 = ("AFLT", "ALRS", "HYDR")
DNI = {t: K.df_iz(P.sluchajnye_dni(20 + i, 50)[0]) for i, t in enumerate(TIK3)}
IND = K.indeks_df(50, sluchajnyj_indeks(7, 50))
SOB = {t: [(np.datetime64(d, "D"), 1.0) for d in ("2015-01-21", "2015-02-04", "2015-02-18")] for t in TIK3}
RYNOK = {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 3}}
VARIANTY = {                    # имя: (sila, блок, div, фильтры)
    "pr": ("polosa_razryva", P.blok(porog=0.5), False, {}),
    "pr_div": ("polosa_razryva", P.blok(porog=0.5), True, {}),
    "pr_cel_vremya": ("polosa_razryva", P.blok(porog=0.5, cel=0.5, vyhod_vremya="11:00"), False, {}),
    "pr_rynok": ("polosa_razryva", P.blok(porog=0.5), False, RYNOK),
    "z": ("z", K.ro("z", 5, 0.5), False, {}),
    "polosa_zakrytij": ("polosa", K.ro("polosa", 5, 0.5), False, {}),
}
PARY = list(itertools.permutations(sorted(VARIANTY), 2))


def ist_nov():
    return signaly.Istochnik(lambda tf: dict(DNI), lambda tf: IND, SOB)


def schet_v(ist, imya):
    sila, b, div, fil = VARIANTY[imya]
    sid = "S1" if sila == "z" else "S2"
    p = P.pravila_s2(b, **fil) if sila == "polosa_razryva" else K.pravila("razryv_otkr", b, sid, **fil)
    x = ro.baru(ist, sid, p, (0, 1), TIK3, K.COMM, 0, div, "osnovnaya", {t: (0, 600) for t in TIK3})
    return [(e, t, x[0][e][t].tolist(), x[1][e][t].tolist(), x[2][e][t].tolist()) for e in (0, 1) for t in TIK3]


def test_varianty_razlichayutsya_i_est_sdelki():
    s = {k: schet_v(ist_nov(), k) for k in VARIANTY}
    assert all(any(any(x != 0 for x in r[2]) for r in v) for v in s.values())
    for a, b in (("pr", "pr_div"), ("pr", "pr_rynok"), ("pr", "pr_cel_vremya"), ("pr", "z"), ("pr", "polosa_zakrytij")):
        assert s[a] != s[b], (a, b)


@pytest.mark.parametrize("pervyj,vtoroj", PARY)
def test_kesh_poryadok_ne_menyaet_rezultat_na_tom_zhe_istochnike(pervyj, vtoroj):
    ozh = schet_v(ist_nov(), vtoroj)
    ist = ist_nov()
    schet_v(ist, pervyj)
    assert schet_v(ist, vtoroj) == ozh


def test_kesh_mutant_dopuska_po_tikeru_lovitsya(monkeypatch):
    """Допуск, закэшированный на источнике по тикеру (без настроек фильтров): после варианта без фильтра вариант с рынком берёт чужую маску — результат расходится со свежим."""
    nast, kesh = vn.dopusk, {}

    def s_keshem(ist, vh, tiker, p, div, den):
        k = (id(ist), tiker)
        if k not in kesh:
            kesh[k] = nast(ist, vh, tiker, p, div, den)
        return kesh[k]
    svezhij = schet_v(ist_nov(), "pr_rynok")
    monkeypatch.setattr(vn, "dopusk", s_keshem)
    ist = ist_nov()
    schet_v(ist, "pr")
    assert schet_v(ist, "pr_rynok") != svezhij
