"""K3 / G1: порог дыр σ — 5 сессий принято, 6 — отказ (по каждому горизонту; «нет строки» и NaN); мутации порога."""
import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr import dannye, prognozy

SESSII = pd.bdate_range("2022-01-03", "2025-12-30")


def _mir(tickers=("AAA", "BBB")):
    ceny = pd.DataFrame([(d, t) for t in tickers for d in SESSII], columns=["date", "ticker"])
    prog = pd.DataFrame([(d, t, 0.02, 0.021, 0.022) for t in tickers for d in SESSII], columns=prognozy.KOLONKI)
    return prog, ceny


def _dyra(prog, c, vid, n, tk="BBB", start=100):
    """n подряд сессий тикера tk без σ по горизонту c: вид 'nan' — значение NaN, 'net' — нет строки."""
    daty = SESSII[start:start + n]
    m = (prog["ticker"] == tk) & prog["date"].isin(daty)
    if vid == "nan":
        prog.loc[m, c] = np.nan
        return prog
    return prog[~m].reset_index(drop=True)


def _verno(proverit=None):
    """True, если проверка принимает 5 и отказывает на 6 — для каждого горизонта и обоих видов дыры."""
    proverit = proverit or prognozy.proverit_dyry
    for c in prognozy.SIGMA:
        for vid in ("nan", "net"):
            p5, ceny = _mir()
            proverit(_dyra(p5, c, vid, 5), ceny)
            p6, ceny = _mir()
            try:
                proverit(_dyra(p6, c, vid, 6), ceny)
            except prognozy.PrognozyOtkaz:
                continue
            return False
    return True


def test_porog_pyat_prinyato_shest_otkaz_po_vsem_gorizontam_i_vidam():
    assert prognozy.MAKS_SESSIJ_BEZ_SIGMY == 5
    assert _verno()


@pytest.mark.parametrize("c", prognozy.SIGMA)
@pytest.mark.parametrize("vid", ["nan", "net"])
def test_soobshchenie_otkaza_nazyvaet_bumagu_gorizont_chislo_i_daty(c, vid):
    prog, ceny = _mir()
    prog = _dyra(prog, c, vid, 6, start=200)
    with pytest.raises(prognozy.PrognozyOtkaz) as e:
        prognozy.proverit_dyry(prog, ceny)
    t = str(e.value)
    # «нет строки» — дыра сразу по всем трём горизонтам, в сообщении называется один из них
    gor = c.replace("sigma_", "") if vid == "nan" else "h"
    assert "BBB" in t and f", {gor}" in t and " 6 " in t
    assert str(SESSII[200].date()) in t and str(SESSII[205].date()) in t


def test_dyry_ne_skladyvayutsya_mezhdu_gorizontami_i_bumagami():
    prog, ceny = _mir()
    for c in prognozy.SIGMA:                     # по 5 на каждом горизонте у каждой бумаги — всё ещё принято
        for tk in ("AAA", "BBB"):
            prog = _dyra(prog, c, "nan", 5, tk=tk, start=300)
    d = prognozy.proverit_dyry(prog, ceny)
    assert set(d["sessij"]) == {5} and len(d) == 6


def test_bumaga_bez_prognoza_za_celyj_god_otkaz():
    prog, ceny = _mir()
    prog = prog[~((prog["ticker"] == "BBB") & (prog["date"].dt.year == 2023))].reset_index(drop=True)
    with pytest.raises(prognozy.PrognozyOtkaz) as e:
        prognozy.proverit_dyry(prog, ceny)
    assert "BBB" in str(e.value) and "2023-01-02" in str(e.value) and "2023-12-29" in str(e.value)


def test_dyry_vne_perioda_ocenki_ne_schitayutsya():
    prog, ceny = _mir()
    ceny = pd.concat([ceny, pd.DataFrame({"date": pd.bdate_range("2021-01-04", periods=50), "ticker": "AAA"})])
    assert prognozy.proverit_dyry(prog, ceny).empty


def test_bez_dyr_tablica_pusta():
    prog, ceny = _mir()
    assert prognozy.dyry(prog, ceny).empty and prognozy.dyry(prog, ceny).columns.tolist()[:2] == ["ticker", "gorizont"]


# --- мутации: тест границы обязан падать; счёт не запускается (проверяется только функция дыр) ---

def test_mutaciya_porog_500_lovitsya(monkeypatch):
    monkeypatch.setattr(prognozy, "MAKS_SESSIJ_BEZ_SIGMY", 500)
    assert not _verno()


def _dyry_mutant(nan_ne_dyra=False, tolko_h1=False):
    def f(prog, ceny):
        a, b = dannye.OCENKA_START, dannye.OCENKA_KONEC
        rows = []
        for t, g in ceny[(ceny["date"] >= a) & (ceny["date"] <= b)].groupby("ticker"):
            p = prog[prog["ticker"] == t]
            for c in (prognozy.SIGMA[:1] if tolko_h1 else prognozy.SIGMA):
                est = set(p["date"] if nan_ne_dyra else p.loc[p[c].notna(), "date"])
                net = [d for d in sorted(set(g["date"])) if d not in est]
                if net:
                    rows.append({"ticker": t, "gorizont": c[6:], "sessij": len(net),
                                 "pervaya": str(net[0].date()), "poslednyaya": str(net[-1].date())})
        return pd.DataFrame(rows, columns=["ticker", "gorizont", "sessij", "pervaya", "poslednyaya"])
    return f


def test_mutant_chestnyj_proxodit_proverku_granicy(monkeypatch):
    monkeypatch.setattr(prognozy, "dyry", _dyry_mutant())
    assert _verno()                                   # копия без мутации ведёт себя как оригинал


@pytest.mark.parametrize("izm", [{"nan_ne_dyra": True}, {"tolko_h1": True}])
def test_mutaciya_nan_ne_dyra_i_tolko_h1_lovyatsya(monkeypatch, izm):
    monkeypatch.setattr(prognozy, "dyry", _dyry_mutant(**izm))
    assert not _verno()
