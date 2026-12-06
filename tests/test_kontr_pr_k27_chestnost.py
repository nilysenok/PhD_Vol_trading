"""K27, G6: честность. Решение бара t использует бары ≤ t: порча цен после t (бумаги, индекса) не меняет позиции, доход и комиссию до t включительно; даты и суммы выплат известны заранее,
но выплаты с отсечкой после t решений до t не меняют (при `dividendy = true` и `false`, оба исполнения). Контроль значимости: порча баров ≤ t меняет результат; мутант «решение смотрит на закрытие
следующего бара» ловится тем же тестом. На синтетике: S.bary_1d (случайное блуждание), выплата 3 руб. раз в 30 баров."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import razryv_div_schet as R, signaly
import kontr_pr_k27 as K

N = 420
T0 = 260                                              # граница t: после неё всё портится
BARY = S.bary_1d(N, 3, start="2015-01-05", bumagi=("AFLT",))["AFLT"]
IND = S.indeks_1d(N, start="2015-01-05")
DATY = pd.bdate_range("2015-01-05", periods=N)
VYPLATY = [(np.datetime64(DATY[i], "D"), 3.0) for i in range(20, N - 5, 12)]
FIL = {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 5}, "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 5}}


def isporchen(df, c0, c1, seed=1):
    """Копия df, где бары [c0, c1) заменены другим случайным блужданием (цены положительны, high/low согласованы)."""
    d = df.copy()
    r = np.random.default_rng(seed)
    c = float(d["close"].iloc[max(c0 - 1, 0)]) * np.exp(np.cumsum(r.normal(0, 0.03, c1 - c0)))
    o = np.r_[d["close"].iloc[max(c0 - 1, 0)], c[:-1]]
    d.iloc[c0:c1, d.columns.get_loc("open")] = o
    d.iloc[c0:c1, d.columns.get_loc("close")] = c
    d.iloc[c0:c1, d.columns.get_loc("high")] = np.maximum(o, c) * 1.002
    d.iloc[c0:c1, d.columns.get_loc("low")] = np.minimum(o, c) * 0.998
    return d


def schet(bary=BARY, ind=IND, vyplaty=VYPLATY, div=False, modul=None, **fil):
    ist = signaly.Istochnik(lambda tf: {"AFLT": bary}, lambda tf: ind, {"AFLT": vyplaty})
    return K.baru(ist, K.pravila(razryv=K.rd(min_razryv=-1.0), **fil), N, div=div, modul=modul)


def do_t(x, t=T0):
    """(pos, gross, kom) до бара t включительно для обоих исполнений."""
    return [[x[i][e]["AFLT"][:t + 1] for i in range(3)] for e in (0, 1)]


@pytest.mark.parametrize("div", [False, True])
@pytest.mark.parametrize("fil", [{}, FIL])
def test_porcha_cen_posle_t_ne_menyaet_do_t(div, fil):
    nast = schet(div=div, **fil)
    isp = schet(isporchen(BARY, T0 + 1, N), isporchen(IND, T0 + 1, N, 2), div=div, **fil)
    a, b = do_t(nast), do_t(isp)
    for e in (0, 1):
        assert np.array_equal(a[e][0], b[e][0]) and np.array_equal(a[e][2], b[e][2])
        assert np.allclose(a[e][1], b[e][1], atol=1e-12)
    assert all(len(nast[3][e]["AFLT"][0]) >= (2 if fil else 5) for e in (0, 1))       # сделки были: проверка не пуста
    assert sum((nast[3][e]["AFLT"][0][:, 0] <= T0).sum() for e in (0, 1)) >= 2         # и до t включительно


@pytest.mark.parametrize("div", [False, True])
def test_vyplaty_posle_t_ne_menyayut_resheniya_do_t(div):
    """Выплаты с отсечкой после t (в таблице) убраны / сдвинуты — всё до t включительно то же."""
    t_vypl = [(d, x) for d, x in VYPLATY if d <= np.datetime64(DATY[T0 - 1], "D")]
    a, b = do_t(schet(div=div)), do_t(schet(div=div, vyplaty=t_vypl))
    for e in (0, 1):
        assert np.array_equal(a[e][0], b[e][0]) and np.array_equal(a[e][2], b[e][2]) and np.allclose(a[e][1], b[e][1], atol=1e-12)


def test_kontrol_znachimosti_porcha_do_t_menyaet_i_posle_t_menyaet_posle():
    nast = schet()
    do = schet(isporchen(BARY, 150, 200), IND)
    posle = schet(isporchen(BARY, T0 + 1, N), IND)
    assert not np.array_equal(nast[0][0]["AFLT"][:T0 + 1], do[0][0]["AFLT"][:T0 + 1])          # порча «прошлого» видна
    assert not np.array_equal(nast[0][0]["AFLT"][T0 + 1:], posle[0][0]["AFLT"][T0 + 1:])        # порча «будущего» меняет будущее, не прошлое


def test_mutant_reshenie_smotrit_na_sleduyushchij_bar_lovitsya():
    """Мутант: условие r считается по закрытию бара t+1. Берём бар входа t_m мутанта (e = 0 — бар решения) и умножаем цены бара t_m + 1 на 3: r мутанта на баре t_m отрицательное, входа нет — позиция
    на барах ≤ t_m изменилась. Настоящий код при той же порче до t_m включительно не меняется."""
    mut = K.mut("(p0 - raw.c[t]) / d >= r.min_razryv", "(p0 - raw.c[min(t + 1, raw.n - 1)]) / d >= r.min_razryv")
    a = schet(modul=mut)
    t_m = int(a[3][0]["AFLT"][0][1, 0])
    isp = BARY.copy()
    isp.loc[t_m + 1, ["open", "high", "low", "close"]] *= 3.0
    nast = schet()
    assert np.array_equal(schet(isp)[0][0]["AFLT"][:t_m + 1], nast[0][0]["AFLT"][:t_m + 1])
    assert np.array_equal(schet(isp)[2][0]["AFLT"][:t_m + 1], nast[2][0]["AFLT"][:t_m + 1])
    b = schet(isp, modul=mut)
    assert not np.array_equal(a[0][0]["AFLT"][:t_m + 1], b[0][0]["AFLT"][:t_m + 1])
