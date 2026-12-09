"""K67: части текста пакета пары — статус от `mera.CELI` (и мутант знака у просадки), пересечение сделок на известном примере (и мутант), счётчики (итог по кругам = итог реестров),
DSR/PSR на известном ряде."""
from pathlib import Path

import pandas as pd
import pytest

import test_kontr_pr_k67_sint as S
from moex_volatility.kontr.pravila import dsr, mera, para_paket_tekst as pp, para_paket_tekst_obshee as ob, para_paket_tekst_r5 as r5, para_paket_tekst_r6 as r6

PRAVILA = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"


def strochka(prosadka_s2=4.7, sharpe_s2=2.0):
    """Строка, где S1 ровно на целях, S2 — на целях кроме просадки и Шарпа."""
    r = {f"S1_{k}": c for k, c in zip(S.KL, S.CELI["S1"])}
    r.update({f"S2_{k}": c for k, c in zip(S.KL, S.CELI["S2"])})
    r.update(S2_prosadka_pct=prosadka_s2, S2_sharpe_izbytochnyj=sharpe_s2)
    return r


def proverit_status():
    assert ob.status("S1", strochka()) == "вып."                    # ровно на целях — выполнено
    assert ob.status("S2", strochka(4.7)) == "вып."                 # просадка меньше цели 4,8 — хорошо
    assert ob.status("S2", strochka(4.8)) == "вып."                 # на границе — выполнено
    assert ob.status("S2", strochka(4.9)) == "нет"                  # просадка больше цели — не выполнено
    assert ob.status("S2", strochka(4.7, 1.97)) == "нет"            # Шарп ниже 1,98
    assert ob.nevypolnennye(strochka(4.9, 1.97)) == {"S2_prosadka_pct", "S2_sharpe_izbytochnyj"}


def test_status_ot_mera_celi():
    assert mera.CELI["S2"]["prosadka_pct"] == 4.8
    proverit_status()


def test_mutant_znak_prosadki_lovitsya(monkeypatch):
    real = mera.otstavanie

    def mutant(klyuch, znachenie, cel):
        if klyuch == "prosadka_pct":
            return max(0.0, (abs(cel) - abs(znachenie)) / abs(cel) * 100.0)       # перепутан знак сравнения
        return real(klyuch, znachenie, cel)
    monkeypatch.setattr(ob, "otstavanie", mutant)
    with pytest.raises(AssertionError):
        proverit_status()


def test_status_ne_verit_tekstu_csv():
    """Столбец `ne_vypolneny` расходится с `mera.CELI` — ошибка, а не тихое согласие."""
    r = pd.Series({"imya": "x", "srez": "osnovnoj", **strochka(4.9), "ne_vypolneny": ""})
    with pytest.raises(ValueError):
        ob.sverit_s_csv(r)
    r["ne_vypolneny"] = "S2_prosadka_pct"
    ob.sverit_s_csv(r)


def sdelki(*rows):
    t = pd.DataFrame(rows, columns=["chlen_baza", "bumaga", "data_vhoda", "storona"])
    return t


def proverit_peresechenie():
    x1 = sdelki(("BF02", "AFLT", "d1", "k"), ("BF02", "SBER", "d2", "k"), ("AY06", "AFLT", "d3", "d"))
    x2 = sdelki(("BF02", "AFLT", "d1", "k"), ("BF02", "AFLT", "d1", "d"), ("BF02", "SBER", "d9", "k"), ("AY06", "AFLT", "d3", "d"))
    # у S1 есть: AFLT d1 k, AY06 d3; нет: сторона другая, дата другая → 2 из 4; S1 без пары у S2: SBER d2
    assert r5.peresechenie(x1, x2) == (4, 2, 2, 3, 1)


def test_peresechenie_izvestnyj_otvet():
    proverit_peresechenie()
    assert r5.peresechenie(sdelki(), sdelki()) == (0, 0, 0, 0, 0)                    # пустые ленты — нули, не ошибка


def test_mutant_peresechenie_bez_daty_lovitsya(monkeypatch):
    monkeypatch.setattr(r5, "spisok_klyuchej", lambda x: list(zip(x["chlen_baza"], x["bumaga"], x["storona"])))
    with pytest.raises(AssertionError):
        proverit_peresechenie()


def test_sdelki_bez_do_perioda_i_srez_2022_2025(tmp_path):
    S.katalog(tmp_path)
    K, P = ob.Kat(tmp_path), pp.Para(S.S1, S.S2)
    t = r5.sdelki(K, P)
    assert len(t) == 7 and (t["do_perioda"] == 0).all()                                # одна строка с do_perioda = 1 снята
    assert len(r5.srez_sdelok(t, "osnovnoj")) == 6
    assert len(r5.srez_sdelok(t, "2022_2025")) == 5                                    # сделка 2026-01-12 в срез 22-25 не входит
    assert set(t["chlen_baza"]) == {"BF02", "AY06"}


def test_schetchiki_sinteticheskij(tmp_path):
    S.katalog(tmp_path)
    df, it = r6.schetchiki(ob.Kat(tmp_path), pp.Para(S.S1, S.S2))
    k = df[df["tip"] == "krug"].set_index("imya")
    assert (k.loc["1", "variantov"], k.loc["1", "popytok"], k.loc["1", "otkrytij"], k.loc["1", "prosmotrov"]) == (2, 4, 0, 0)
    assert (k.loc["2", "variantov"], k.loc["2", "popytok"], k.loc["2", "otkrytij"], k.loc["2", "prosmotrov"]) == (1, 2, 2, 3)   # `para` без «_» — по кругу варианта
    assert df[df["tip"] == "para_paket"]["prosmotrov"].iloc[0] == 2                    # para_stroka, para_sdvig
    assert it["prosmotrov_krugi"] + it["prosmotrov_pary"] == it["prosmotrov_vsego"] == 5
    assert (it["popytok"], it["otkrytij"], it["otkrytij_svod"], it["otkrytij_reestr"]) == (6, 2, 2, 2)
    last = df[df["tip"] == "itogo"].iloc[0]
    assert (last["narast_popytok"], last["narast_otkrytij"], last["narast_prosmotrov"]) == (6, 2, 5)


def test_schetchiki_nastoyaschie_fajly():
    if not (PRAVILA / "PROSMOTRY.csv").exists():
        pytest.skip("нет настоящего каталога")
    K = ob.Kat(PRAVILA)
    df, it = r6.schetchiki(K, pp.Para("BG11", "BI03"))
    assert it["otkrytij"] == it["otkrytij_svod"] == it["otkrytij_reestr"]
    assert it["prosmotrov_krugi"] + it["prosmotrov_pary"] == it["prosmotrov_vsego"] == len(K.csv("PROSMOTRY"))
    assert it["popytok"] == sum(len(K.csv(f"KRUG_{n}")) for n in r6.nomera_krugov(K))
    assert df[df["tip"] == "itogo"]["narast_prosmotrov"].iloc[0] == it["prosmotrov_vsego"]


def test_momenty_pary_izvestnyj_otvet(tmp_path):
    S.katalog(tmp_path)
    K, P = ob.Kat(tmp_path), pp.Para(S.S1, S.S2)
    r = K.csv(P.f("ryady"))
    x = r[r["period"] == "osnovnoj"]
    sr, t, g3, g4 = r6.momenty_pary(K, P, "osnovnoj", "S1")
    assert t == 5 and sr == pytest.approx(x["S1_izb"].mean() / x["S1"].std(ddof=1))
    sr2, t2, _, _ = r6.momenty_pary(K, P, "2022_2025", "S1")
    assert t2 == 4 and sr2 != sr                                                       # 2026-01-12 в срез 22-25 не входит


def test_dsr_n_v_tekste(tmp_path):
    """N = открытия (2); открытия + все строки PROSMOTRY (2 + 5); попытки + открытия + просмотры (6 + 2 + 5); V из OTCHET."""
    S.katalog(tmp_path)
    tekst, _ = pp.postroit(tmp_path, tmp_path, S.S1, S.S2)
    K, P = ob.Kat(tmp_path), pp.Para(S.S1, S.S2)
    sr, t, g3, g4 = r6.momenty_pary(K, P, "osnovnoj", "S1")
    ozhid = [dsr.psr(sr, t, g3, g4, 0.0)] + [dsr.dsr(sr, t, g3, g4, 4.0e-03, n) for n in (2, 7, 13)]
    stroki = tekst.splitlines()
    i = next(j for j, s in enumerate(stroki) if "PSR" in s and "N=2" in s)             # заголовок таблицы DSR, ниже — «осн. S1»
    assert stroki[i + 1].startswith("осн. S1")
    assert [float(v) for v in stroki[i + 1].split()[2:]] == pytest.approx(ozhid, abs=6e-4)
    assert "N=2" in tekst and "N=7" in tekst and "N=13" in tekst
