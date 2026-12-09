"""K66: строки «капитал» на синтетике — известный ответ коэффициента исполнения (объём вдвое больше предела → f = 0,5, результат сделки вдвое меньше), побитное равенство основной при непредельных сделках, статистика исполнения; мутанты."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k66 as T
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import para_paket_kapital as pk, para_paket_schet as psc, srezy

ST = S.stavka_const
E = 1


def test_koeff_izvestnyj_otvet():
    K, dolya, ves = 10, 10, 2.0
    ob = K * 1e6 / 17 * ves                                              # объём сделки, руб.
    assert pk.koeff({"V": 5 * ob, "ves": ves}, K, dolya) == pytest.approx(0.5)      # предел = 10 % · 5·ob = ob/2: объём вдвое больше предела
    assert pk.koeff({"V": 10 * ob, "ves": ves}, K, dolya) == 1.0                     # предел равен объёму
    assert pk.koeff({"V": 100 * ob, "ves": ves}, K, dolya) == 1.0                    # предел не достигнут
    assert pk.koeff({"V": 2 * ob, "ves": ves}, K, 25) == pytest.approx(0.25 * 2 * ob / ob) and pk.koeff({"V": 2 * ob, "ves": ves}, K, 25) == pytest.approx(0.5)
    assert pk.koeff({"V": float("nan"), "ves": ves}, K, dolya) == 0.0 and pk.koeff({"V": 0.0, "ves": ves}, K, dolya) == 0.0


def proverit_masshtab():
    """Одна сделка (BF02:S1, AFLT) исполнена наполовину: результат, комиссия, доход и позиция этой сделки в рядах бумаги вдвое меньше, остальное не тронуто."""
    _, rez, _ = T.schet()
    ch = T.chleny()
    x = ch[0]["sdelki"]["AFLT"][2]
    assert x["zakryta"] and x["storona"] != 0
    new = pk.perestroit(rez, ch, ST, lambda y: 0.5 if y is x else 1.0)
    old = rez[E]
    d, o = new.S1.ryady["AFLT"], old.S1.ryady["AFLT"]
    assert (d["net"] - o["net"]).sum() == pytest.approx(-0.5 * (x["gross"] - x["kom"]), abs=1e-13)
    assert (d["kom"] - o["kom"]).sum() == pytest.approx(-0.5 * x["kom"], abs=1e-13)
    assert (d["gro"] - o["gro"]).sum() == pytest.approx(-0.5 * x["gross"], abs=1e-13)
    vh = T.K.ist_mira().ryad("10m", "osnovnaya", "AFLT", False, "fajl")
    bars_den = int((vh.t // T.sd.SUTKI == x["d64"].astype("datetime64[D]").astype(np.int64)).sum())
    assert (d["poz"] - o["poz"]).sum() == pytest.approx(-0.5 * x["ves"] * (x["ix"] - x["ie"]) / bars_den, abs=1e-13)       # позиция: |вес| · число баров в сделке / баров дня
    for sid, t in (("S1", "SBER"), ("S1", "LKOH"), ("S2", "AFLT"), ("S2", "SBER")):
        for k in ("net", "kom", "gro", "poz", "q"):
            assert np.array_equal(getattr(new, sid).ryady[t][k], getattr(old, sid).ryady[t][k])
    i = [j for j, y in enumerate(ch[0]["sdelki"]["AFLT"]) if not y["do_perioda"]].index(2)
    assert new.S1.sdelki_tik["AFLT"][i, 2] == pytest.approx(0.5 * old.S1.sdelki_tik["AFLT"][i, 2]) and new.S1.sdelki_tik["AFLT"][i, 3] == pytest.approx(0.5 * old.S1.sdelki_tik["AFLT"][i, 3])
    assert len(new.S1.sdelki_tik["AFLT"]) == len(old.S1.sdelki_tik["AFLT"]) and new.S1.shest != old.S1.shest


def test_masshtab_odnoj_sdelki():
    proverit_masshtab()


def test_mutant_komissiya_ne_masshtabiruetsya(monkeypatch):
    """Подложенная ошибка: при неполном исполнении комиссия остаётся прежней — проверка обязана упасть."""
    orig = pk._dobavit

    def bez_kom(d, x, k):
        orig(d, {**x, "vals": x["vals"] * np.array([1, 0, 1, 1, 1])}, k)
    monkeypatch.setattr(pk, "_dobavit", bez_kom)
    with pytest.raises(AssertionError):
        proverit_masshtab()


def test_mutant_znak_poprvki_perepyutan(monkeypatch):
    """Подложенная ошибка: вместо (f − 1) прибавляется (1 − f) — результат сделки растёт, а не убывает."""
    orig = pk._dobavit
    monkeypatch.setattr(pk, "_dobavit", lambda d, x, k: orig(d, x, -k))
    with pytest.raises(AssertionError):
        proverit_masshtab()


def test_mutant_dolya_oborota_ne_uchityvaetsya(monkeypatch):
    """Подложенная ошибка: доля оборота игнорируется (предел — весь оборот бара) — известный ответ f = 0,5 нарушается."""
    monkeypatch.setattr(pk, "koeff", lambda x, K, dolya: min(1.0, x["V"] / (K * 1e6 / 17 * x["ves"])) if x["V"] == x["V"] and x["V"] > 0 else 0.0)
    with pytest.raises(AssertionError):
        test_koeff_izvestnyj_otvet()


def test_predel_ne_dostignut_stroka_pobitno_ravna_osnovnoj():
    _, rez, _ = T.schet()
    ch = T.chleny()
    new = pk.perestroit(rez, ch, ST, lambda x: 1.0)
    for sid in ("S1", "S2"):
        a, b = getattr(new, sid), getattr(rez[E], sid)
        assert a.port.equals(b.port) and a.shest == b.shest and np.array_equal(a.sdelki, b.sdelki)
        for t in a.bumagi:
            assert all(np.array_equal(a.ryady[t][k], b.ryady[t][k]) for k in b.ryady[t])
            assert np.array_equal(a.dni_vhoda[t], b.dni_vhoda[t]) and np.array_equal(a.sdelki_tik[t], b.sdelki_tik[t])
    st = {srezy.OSNOVNOJ: ST, "razrabotka": ST}
    res = pd.DataFrame(pk.stroki({srezy.OSNOVNOJ: rez, "razrabotka": rez}, {srezy.OSNOVNOJ: ch, "razrabotka": T.chleny("razrabotka")}, st))
    osn = pd.DataFrame(psc.stroki_rez("osnovnaya", rez) + [psc.stroka_pary("osnovnaya", "razrabotka", rez[E].S1, rez[E].S2)])
    assert len(res) == 18
    for imya in pk.imena():                                            # капитал 10–100 млн при обороте синтетики ≈ 10⁹ руб.: предел не достигается
        for _, r in res[res["imya"] == imya].iterrows():
            b = osn[osn["srez"] == r["srez"]].iloc[0]
            assert all(r[c] == b[c] or (r[c] != r[c] and b[c] != b[c]) for c in psc.STOLBCY[1:]), (imya, r["srez"])
            assert r[f"sredn_f_S1"] == 1.0 and r["dolya_f_menshe_1_S1"] == 0.0 and r["ob_neispoln_S1"] == 0.0


def test_stroki_pri_malom_oborote(monkeypatch):
    """Огромный капитал: предел достигается, строки отличаются от основной; статистика согласована со счётом по сделкам (независимо)."""
    monkeypatch.setattr(pk, "KAPITALY", (5 * 10 ** 5,))
    _, rez, _ = T.schet()
    ch = T.chleny()
    st = {srezy.OSNOVNOJ: ST, "razrabotka": ST}
    res = pd.DataFrame(pk.stroki({srezy.OSNOVNOJ: rez, "razrabotka": rez}, {srezy.OSNOVNOJ: ch, "razrabotka": T.chleny("razrabotka")}, st))
    assert len(res) == 6 and set(res["imya"]) == {"kapital_500000_10", "kapital_500000_25"}
    r = res[(res["imya"] == "kapital_500000_10") & (res["srez"] == "osnovnoj")].iloc[0]
    xs = [x for m in ch if m["sid"] == "S1" for sp in m["sdelki"].values() for x in sp if not x["do_perioda"]]
    f = np.array([min(1.0, 0.10 * x["V"] / (5e5 * 1e6 / 17 * x["ves"])) for x in xs])
    vol = np.array([5e5 * 1e6 / 17 * x["ves"] for x in xs])
    assert r["n_sdelok_S1"] == len(xs) and r["dolya_f_menshe_1_S1"] == pytest.approx((f < 1).mean()) and r["sredn_f_S1"] == pytest.approx(f.mean())
    assert r["ob_neispoln_S1"] == pytest.approx(((1 - f) * vol).sum() / vol.sum()) and 0 < r["ob_neispoln_S1"] < 1 and r["dolya_f_menshe_1_S1"] > 0
    assert {"sredn_f_S1_BF02", "sredn_f_S1_AY06", "sredn_f_S2_BF02", "sredn_f_S2_AY06"} <= set(res.columns)
    base = psc.stroki_rez("osnovnaya", rez)[0]
    assert r["S1_dohodnost_pct"] != base["S1_dohodnost_pct"] and abs(r["S1_dohodnost_pct"]) < abs(base["S1_dohodnost_pct"])
