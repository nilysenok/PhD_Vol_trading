"""K40b: условие (б) в таблице сдвигов внутридневного варианта — по каждой стратегии отдельно, на следующем баре (карточка 25, К-034); дневной вариант и пакет I06 — прежние."""
import dataclasses

import pandas as pd
import pytest

from kontr_pr_k40 import PRAVILA, SLED, ZAKR, rez_sint, stavka0
from moex_volatility.kontr.pravila import bez_luchshih as bl, paket, paket_ustoj_razr as pr, sborka_zagruzka

DOP = ["b_S1", "bez3_S1", "e_S1", "b_S2", "bez3_S2", "e_S2"]


def ac01():
    return sborka_zagruzka.zagruzit(PRAVILA / "varianty" / "AC01.json")


def _r(imya, put, z, baz, e, s1, n1, s2, n2):
    return {"variant": "T", "sdvig": imya, "parametr": put, "znachenie": z, "bazovoe": baz, "ispolnenie": e, "sharpe_izbytochnyj_S1": s1, "sharpe_izbytochnyj_S2": s2,
            "sdelok_S1": n1, "sdelok_S2": n2, "min4": min(s1, s2)}


def _sd():
    """Базовое значение и по одному сдвигу `cel`: S1 хорош, S2 плох (Шарп 0,1) — по прежнему правилу (обе стратегии) сдвиг не сохраняется."""
    sd = []
    for e in (ZAKR, SLED):
        sd.append(_r("baza", "", float("nan"), 1, e, 0.9, 80, 0.1, 180))
        sd.append(_r("cel=0.25", "cel", 0.25, 0, e, 0.8 if e == SLED else 0.2, 74, 0.1, 160))        # на закрытии t S1 слаб, на следующем баре — хорош
        sd.append(_r("cel=0.75", "cel", 0.75, 0, e, 0.8, 40, 0.1, 160))                              # мало сделок у S1
    return sd


def _bez(x1, x2):
    return {(e, s): x for e in (ZAKR, SLED) for s, x in (("S1", x1), ("S2", x2))}


def _tabl(**bez):
    b = {"baza": _bez(0.6, 0.0), "cel=0.25": _bez(0.4, 0.0), "cel=0.75": _bez(0.7, 0.0), **bez}
    return pr.tablica_sdvig(_sd(), {"maks_sig": 5, "porog@S1": 2.0, "porog@S2": 4.0, "cel": 0.5}, b)


def test_usloviya_po_strategiyam_na_sleduyushchem_bare():
    t = _tabl()
    z = t[(t.parametr == "цель (cel)") & (t.ispolnenie == SLED)].set_index("znachenie")
    assert z.loc[0.25, ["b_S1", "b_S2"]].tolist() == [1, 0]           # S1 > 0,5 и 74 сделки; S2 плох — кандидат S1 сохраняется
    assert z.loc[0.75, ["b_S1", "b_S2"]].tolist() == [0, 0]           # у S1 40 сделок < 50
    assert z.loc[0.25, ["e_S1", "e_S2"]].tolist() == [0, 0] and z.loc[0.75, "e_S1"] == 1      # (е) отдельно: без трёх лучших дней 0,4 / 0,7
    assert (t[t.znachenie == 0.25]["b_vypolneno"] == 1).all()         # итог — по S1 на следующем баре, одинаков в обеих строках значения
    assert (t[t.znachenie == 0.75]["b_vypolneno"] == 0).all()
    assert t[t.znachenie == 0.25].set_index("ispolnenie").loc[ZAKR, "b_bez_ucheta_malo"] == 0     # прежняя min4 по обеим стратегиям — 0 (иначе тест ничего не ловит)


def test_mutant_uslovie_po_obeim_strategiyam(monkeypatch):
    orig = pr._prover

    def obe(r, bez, s):
        out = orig(r, bez, s)
        out[f"b_{s}"] = int(out[f"b_{s}"] and r["sharpe_izbytochnyj_S1"] > 0.5 and r["sharpe_izbytochnyj_S2"] > 0.5)
        return out
    monkeypatch.setattr(pr, "_prover", obe)
    with pytest.raises(AssertionError):
        test_usloviya_po_strategiyam_na_sleduyushchem_bare()


def test_mutant_zakrytie_vmesto_sleduyushchego_bara(monkeypatch):
    orig = pr._prover
    monkeypatch.setattr(pr, "_prover", lambda r, bez, s: orig({**r, "ispolnenie": ZAKR, f"sharpe_izbytochnyj_{s}": 0.2}, bez, s))
    with pytest.raises(AssertionError):
        test_usloviya_po_strategiyam_na_sleduyushchem_bare()


def test_schitat_vnutridnevnoj_stolbcy_i_bez_luchshih_obshchej_funkciej():
    v = ac01()
    baza = rez_sint(T=300, mu=0.002)
    sdv = rez_sint(seed1=9, seed2=8, T=300, mu=0.002, sdelok=70)
    _, sd, _ = pr.schitat("AC01", v, lambda x: sdv if x != dataclasses.replace(v, dividendy=True) else baza, stavka0)
    assert list(sd.columns)[-6:] == DOP
    b = sd[(sd.bazovoe == 1) & (sd.ispolnenie == SLED)].iloc[0]
    assert b["bez3_S1"] == pytest.approx(bl.bez_luchshih(baza[1].S1.port, 3, baza[1].let)[1])     # (е) — функция `bez_luchshih`, исполнение следующий бар
    x = sd[(sd.bazovoe == 0) & (sd.ispolnenie == SLED)].iloc[0]
    assert x["bez3_S2"] == pytest.approx(bl.bez_luchshih(sdv[1].S2.port, 3, sdv[1].let)[1])
    assert (sd["b_S1"] == ((sd.sharpe_S1 > 0.5) & (sd.sdelok_S1 >= 50)).astype(int)).all()
    assert (sd["e_S2"] == (sd.bez3_S2 > 0.5).astype(int)).all()


def test_dnevnoj_variant_stolbcov_ne_poluchaet():
    v = ac01()
    dnev = dataclasses.replace(v, S1=dataclasses.replace(v.S1, tf_signala="1d"), S2=dataclasses.replace(v.S2, tf_signala="1d"))
    assert pr.vnutridnevnoj(v) and not pr.vnutridnevnoj(dnev)
    baza = rez_sint(T=300, mu=0.002)
    _, sd, _ = pr.schitat("AC01", dnev, lambda x: baza, stavka0)
    assert list(sd.columns) == list(pd.read_csv(PRAVILA / "USTOJCHIVOST_I06_sdvig.csv").columns)


def test_paket_ac01_sdvigi_po_s1():
    sd = pd.read_csv(PRAVILA / "USTOJCHIVOST_AC01_sdvig.csv")
    assert list(sd.columns)[-6:] == DOP
    s = sd[(sd.bazovoe == 0) & (sd.ispolnenie == SLED)]
    assert (s["b_vypolneno"] == s["b_S1"]).all() and len(s) == 8
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        paket.postroit(PRAVILA, Path(d), "AC01")
        md = (Path(d) / "PAKET_AC01.md").read_text(encoding="utf-8")
        s1 = s[~s["parametr"].str.contains("porog@S2", regex=False)]                  # K40c (Д2): счёт S1 — только по сдвигам, меняющим S1
        assert "Шарп S1 и S2 > 0,5 при обоих" not in md and "(д)" not in md.split("### 5б.")[1].split("### 5в.")[0]
        assert (f"По сдвигам, меняющим S1 (6): условие (б) сохраняют {int(s1['b_S1'].sum())} из 6, "
                f"(б) и (е) — {int((s1['b_S1'] * s1['e_S1']).sum())} из 6") in md and "Сдвиги порога S2 (2) S1 не меняют" in md
