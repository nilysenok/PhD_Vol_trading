"""K63: `razryv_otkr.stop` совместно с `ili`, `porog_storon`, `zapret_korotkih`, `zapas_do_celi`, `ves.posle` — то же определение K36: W = O·(1 − s·stop·|g|), g = O / C(D−1) − 1, O — открытие первого бара
дня, s — сторона сделки; проверка с бара после бара входа. Сделка основной ветви и сделка ветви `ili` выходят по стопу на одном и том же баре по одной и той же цене. Сцены — как в K36 (`_stop.py`):
длинная O = 95, короткая O = 108, C(D−1) = 101. Мутанты — подмена текста `razryv_otkr` (замена обязана найтись ровно один раз). Сети и настоящих данных нет."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import test_kontr_pr_k36_stop as ST
from moex_volatility.kontr.pravila import razryv_otkr, variant

PUSTO = 50.0                                                  # порог, которого z никогда не достигает: условие молчит
ILI = {"sila": "z", "okno": 5, "porog": 1.5}
BEZ_ILI = {**ILI, "porog": PUSTO}
VET = {"main": ({"porog": 1.5}, {"ili": BEZ_ILI}), "ili": ({"porog": PUSTO}, {"ili": ILI})}      # ветвь: (поля основного условия, поле ili)
PS = {"main": ({"dlinnye": 1.5, "korotkie": 1.5}, {"dlinnye": PUSTO, "korotkie": PUSTO}), "ili": ({"dlinnye": PUSTO, "korotkie": PUSTO}, {"dlinnye": 1.5, "korotkie": 1.5})}


def S(blok, ves=None, sid="S1"):
    """Набор правил: S1 — `z`, S2 — `polosa_doh` (окно 5, порог 1,0), блок blok поверх `K.ro`; ves — поле набора правил."""
    b1 = {**K.ro("z", 5, 1.5, 0.5), **blok}
    b2 = {**K.ro("polosa_doh", 5, 1.0, 0.5), **{k: v for k, v in blok.items() if k not in ("ili", "porog")}}
    kw = {"ves": ves} if ves is not None else {}
    if ves is not None:
        b1["maks_signalov"] = b2["maks_signalov"] = 5
    v = K.variant_(K.pravila_d("razryv_otkr", b1, **kw), K.pravila_d("razryv_otkr", b2, **kw))
    return getattr(v, sid)


def schet(d6, p, e=0, modul=razryv_otkr):
    dni = [K.pl(c) for c in K.ISTORIYA] + [d6, K.pl(d6[-1][3])]
    x = K.baru(K.istochnik(dni), p, modul)
    tr = x[3][e]["AFLT"][0]
    return x, tr[tr[:, 0] < 84]


def zhdat(x, tr, e, bar_vyhoda, storona, vhod, vyhod):
    gross = storona * np.log(vyhod / vhod)
    assert tr.tolist() == [[72.0 + e, float(storona), pytest.approx(gross), 2 * K.COMM]]
    assert [b for b in np.flatnonzero(x[2][e]["AFLT"]) if b < 84] == [72 + e, bar_vyhoda]


def sceny(e):
    """[(сторона, день D, цена входа, W, бар выхода)] — сцена выхода по уровню для исполнения e: бар 2 (после бара входа при обоих исполнениях) задевает W."""
    Wl, Wk = ST.uroven(95.0, 0.5, 1), ST.uroven(108.0, 0.5, -1)
    # длинная: бар 2 low 92 ≤ W = 92,178; короткая: бар 2 high 125 ≥ W = 108·(1 + 0,5·|108/101 − 1|) = 111,737
    dl = ST.den(ST.B0L, (95.2, 95.5, 94.9, 95.0), (95.0, 95.3, 92.0, 93.0))
    kr = ST.den(ST.B0K, (107.5, 108.0, 107.0, 107.5), (107.5, 125.0, 107.0, 120.0), hvost=107.5)
    return [(1, dl, (95.0, 95.2)[e], Wl, 74), (-1, kr, (108.0, 107.5)[e], Wk, 74)]


def test_znachenie_urovnej():
    assert ST.uroven(95.0, 0.5, 1) == pytest.approx(92.1782178, rel=1e-6)
    assert ST.uroven(108.0, 0.5, -1) == pytest.approx(108.0 * (1 + 0.5 * (108 / 101 - 1)), rel=1e-12)


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("vetv", ["main", "ili"])
@pytest.mark.parametrize("stor", [0, 1])
def test_ili_stop_obe_vetvi(e, vetv, stor):
    """(а) Сделка основной ветви и сделка ветви `ili` (другое условие не срабатывает) выходят по стопу на одном баре по одной цене W; длинная и короткая."""
    s, d6, vhod, W, bar = sceny(e)[stor]
    ob, ili = VET[vetv]
    p = S({**ob, "stop": 0.5, **ili})
    x, tr = schet(d6, p, e)
    zhdat(x, tr, e, bar, s, vhod, W)
    _, tr0 = schet(d6, S({**ob, **ili}), e)               # без стопа — иная сделка (контроль значимости: стоп меняет выход)
    assert tr0.tolist() != tr.tolist()


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("vetv", ["main", "ili"])
@pytest.mark.parametrize("stor", [0, 1])
def test_porog_storon_zapret_korotkih_zapas_stop(e, vetv, stor):
    """(б) `porog_storon` (у `ili` — свои пороги), `zapret_korotkih` (в 2015 запрета нет), `zapas_do_celi` 0,3 % и `stop` вместе: то же, что (а)."""
    s, d6, vhod, W, bar = sceny(e)[stor]
    ob, ili = PS[vetv]
    p = S({"porog_storon": ob, "ili": {**ILI, "porog_storon": ili}, "zapret_korotkih": True, "zapas_do_celi": 0.3, "stop": 0.5})
    x, tr = schet(d6, p, e)
    zhdat(x, tr, e, bar, s, vhod, W)


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("stor", [0, 1])
def test_s2_porog_storon_zapret_stop(e, stor):
    """(б) S2 (`polosa_doh`): `porog_storon`, `zapret_korotkih`, `zapas_do_celi` и `stop` — выход по W."""
    s, d6, vhod, W, bar = sceny(e)[stor]
    p = S({"porog_storon": {"dlinnye": 1.0, "korotkie": 1.0}, "zapret_korotkih": True, "zapas_do_celi": 0.3, "stop": 0.5}, sid="S2")
    x, tr = schet(d6, p, e)
    zhdat(x, tr, e, bar, s, vhod, W)


@pytest.mark.parametrize("e", [0, 1])
def test_ves_posle_stop(e):
    """`ves.posle` вместе со `stop`: вес первого дня 1 (прошлых исходов нет) — выход по W, как без веса."""
    s, d6, vhod, W, bar = sceny(e)[0]
    p = S({"stop": 0.5, "ili": ILI}, ves={"mnozhitel": 1.0, "posle": {"ishod": "ubytok", "dnej": 2, "koef": 0.5}})
    x, tr = schet(d6, p, e)
    zhdat(x, tr, e, bar, s, vhod, W)


BAR_VHODA = {      # бар входа задевает W (long low 90 ≤ 92,178; short high 125 ≥ 111,737), дальше спокойно: выход по закрытию дня
    1: lambda e: ST.den((95.0, 95.5, 90.0, 95.2), (95.2, 96.0, 95.0, 95.8)) if e == 0 else ST.den(ST.B0L, (95.2, 96.0, 90.0, 95.8)),
    -1: lambda e: ST.den((108.0, 125.0, 107.0, 107.5), (107.5, 108.0, 107.0, 107.5), hvost=107.5) if e == 0 else ST.den(ST.B0K, (107.5, 125.0, 107.0, 107.5), hvost=107.5),
}


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("vetv", ["main", "ili"])
@pytest.mark.parametrize("s", [1, -1])
def test_v_bare_vhoda_stop_ne_proveryaetsya(e, vetv, s):
    """Стоп проверяется с бара ПОСЛЕ бара входа: бар входа задел W — сделка идёт до закрытия дня (96,0 / 96,0 у хвоста плоских баров), выход на баре 83."""
    ob, ili = VET[vetv]
    d6 = BAR_VHODA[s](e)
    x, tr = schet(d6, S({**ob, "stop": 0.5, **ili}), e)
    assert [b for b in np.flatnonzero(x[2][e]["AFLT"]) if b < 84] == [72 + e, 83] and tr.shape[0] == 1


def test_zagruzchik_prinimaet_stop_s_polyami_ar01():
    """AR01 со `stop` 1,0 и 2,0 у обоих стратегий загружается (у S1 есть `ili`)."""
    import json
    from pathlib import Path
    for stop in (1.0, 2.0):
        d = json.loads((Path(__file__).resolve().parents[1] / "docs/plany/kontr/pravila/varianty/AR01.json").read_text(encoding="utf-8"))
        for sid in ("S1", "S2"):
            d[sid]["razryv_otkr"]["stop"] = stop
        v = variant.iz_slovarya(d)
        assert v.S1.razryv_otkr.stop == stop == v.S2.razryv_otkr.stop and v.S1.razryv_otkr.ili is not None


def test_stop_null_pobajtno_prezhnij():
    """(г) `stop: null` и ключ без значения — результат побайтно равен прежнему (сцены выше без поля `stop`); хэш варианта не меняется."""
    _, d6, *_ = sceny(0)[0]
    a = schet(d6, S({"ili": ILI}), 0)
    b = schet(d6, S({"ili": ILI, "stop": None}), 0)
    assert a[1].tobytes() == b[1].tobytes() and all(np.array_equal(a[0][i][e]["AFLT"], b[0][i][e]["AFLT"]) for i in range(3) for e in (0, 1))
    va = K.variant_(K.pravila_d("razryv_otkr", K.ro("z", 5, 1.5, 0.5)), K.pravila_d("razryv_otkr", K.ro("polosa_doh", 5, 1.0, 0.5)))
    vb = K.variant_(K.pravila_d("razryv_otkr", {**K.ro("z", 5, 1.5, 0.5), "stop": None}), K.pravila_d("razryv_otkr", K.ro("polosa_doh", 5, 1.0, 0.5)))
    assert variant.hesh(va) == variant.hesh(vb)
    assert variant.hesh(K.variant_(K.pravila_d("razryv_otkr", {**K.ro("z", 5, 1.5, 0.5), "stop": 1.0}), K.pravila_d("razryv_otkr", K.ro("polosa_doh", 5, 1.0, 0.5)))) != variant.hesh(va)


MUTANTY = {      # имя: (было, стало)
    "stop_s_bara_vhoda": ("if W is not None and b > ie:", "if W is not None:"),
    "uroven_ot_ceny_vhoda": ("W = vh.o[f] * (1.0 - s * r.stop * abs(vh.o[f] / cp - 1.0))", "W = vh.o[ie] * (1.0 - s * r.stop * abs(vh.o[f] / cp - 1.0))"),
    "znak_korotkoj": ("W = vh.o[f] * (1.0 - s * r.stop * abs(vh.o[f] / cp - 1.0))", "W = vh.o[f] * (1.0 - r.stop * abs(vh.o[f] / cp - 1.0))"),
}


def vse_scheny():
    """Все сцены (а) и (б) в виде списка (набор правил, день D, исполнение) — мутант должен изменить результат хотя бы одной."""
    out = []
    for e in (0, 1):
        for st, d6, *_ in sceny(e):
            for vetv in ("main", "ili"):
                out.append((S({**VET[vetv][0], "stop": 0.5, **VET[vetv][1]}), d6, e))
        for s in (1, -1):
            out.append((S({"porog": 1.5, "stop": 0.5, "ili": BEZ_ILI}), BAR_VHODA[s](e), e))
    return out


@pytest.mark.parametrize("imya", sorted(MUTANTY))
def test_mutant_lovitsya(imya):
    """(в) Мутант `razryv_otkr` даёт другие сделки хотя бы в одной сцене: проверка стопа с бара входа; уровень от цены входа вместо O; знак короткой перепутан."""
    mod = K.mut(razryv_otkr, *MUTANTY[imya])
    otlichiya = [schet(d6, p, e, mod)[1].tolist() != schet(d6, p, e)[1].tolist() for p, d6, e in vse_scheny()]
    assert any(otlichiya), imya
