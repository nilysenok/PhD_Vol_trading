"""K66: строки «заём» на синтетике — известный ответ платы (r = 36,5 %, одна ночь → 0,1 % веса; длинные не платят; счёт (б) берёт день у внутридневной), уровень обнуления = вклад / база (и обнуляет вклад в счёте движка),
порог целей (наименьший уровень сетки); мутанты."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k66 as T
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import para_paket_kapital as pk, para_paket_schet as psc, para_paket_zaem as pz, srezy

ST = S.stavka_const
E = 1


def korotkie(ch):
    return [x for m in ch for sp in m["sdelki"].values() for x in sp if x["storona"] < 0]


def test_plata_izvestnyj_otvet():
    x = korotkie(T.chleny())[0]
    assert x["zakryta"]
    for noch, a, b in ((1, 1, 1), (3, 3, 3), (0, 0, 1)):
        x["nochej"] = noch
        assert pz.plata_fn(36.5, "a")(x) == pytest.approx(0.001 * a * x["ves"]) and pz.plata_fn(36.5, "b")(x) == pytest.approx(0.001 * b * x["ves"])       # 36,5 % / 365 = 0,1 % в день
    dlinnaya = next(y for m in T.chleny() for sp in m["sdelki"].values() for y in sp if y["storona"] > 0)
    dlinnaya["nochej"] = 2
    assert pz.plata_fn(36.5, "a")(dlinnaya) == 0.0 and pz.plata_fn(36.5, "b")(dlinnaya) == 0.0
    x["zakryta"] = False
    assert pz.plata_fn(36.5, "b")(x) == 0.0                                       # не закрытая в периоде — без платы


def proverit_ryad(schet, nochej):
    """Плата в рядах бумаги: net дня выхода короткой сделки меньше на r/365 · дни · вес (итоговый), все прочие дни и бумаги — без изменений; длинные не платят."""
    _, rez, _ = T.schet()
    ch = T.chleny()
    kor = korotkie(ch)
    assert len(kor) >= 2
    for x in kor:
        x["nochej"] = nochej
    new = pk.perestroit(rez, ch, ST, None, pz.plata_fn(36.5, schet))
    ozhid = {}
    for x in kor:
        ozhid.setdefault((x["strategiya"], x["bumaga"], x["dx64"]), 0.0)
        ozhid[(x["strategiya"], x["bumaga"], x["dx64"])] -= 0.001 * (nochej if schet == "a" else max(nochej, 1)) * x["ves"]
    for sid in ("S1", "S2"):
        for t in rez[E].S1.bumagi:
            d, o = getattr(new[E] if isinstance(new, dict) else new, sid).ryady[t], getattr(rez[E], sid).ryady[t]
            for i, den in enumerate(o["dni"]):
                assert d["net"][i] - o["net"][i] == pytest.approx(ozhid.get((sid, t, den), 0.0), abs=1e-13), (sid, t, den)
            assert np.array_equal(d["poz"], o["poz"]) and np.array_equal(d["kom"], o["kom"])


def test_plata_v_ryadah_schet_b_vnutridnevnaya():
    proverit_ryad("b", 0)                         # счёт (б): внутридневная короткая платит за один день


def test_plata_v_ryadah_schet_a_nochi():
    proverit_ryad("a", 0)                         # счёт (а): без ночей платы нет
    proverit_ryad("a", 2)                         # две ночи — два дня


def test_mutant_dlinnye_platyat(monkeypatch):
    """Подложенная ошибка: платят все сделки, не только короткие — дни выхода длинных меняются, проверка обязана упасть."""
    monkeypatch.setattr(pz, "korotkaya", lambda x: True)
    with pytest.raises(AssertionError):
        proverit_ryad("b", 0)


def test_mutant_schet_b_bez_minimuma_dnya():
    """Подложенная ошибка: в счёте (б) у внутридневной сделки ноль дней (как в счёте (а)) — проверка обязана упасть."""
    real = pz.plata_fn

    def bez_min(r, schet):
        return real(r, "a")
    import unittest.mock as um
    with um.patch.object(pz, "plata_fn", bez_min):
        with pytest.raises(AssertionError):
            proverit_ryad("b", 0)


def _dohodnost(ch, rez, plata=None, bez_korotkih=False):
    f = (lambda x: 0.0 if x["storona"] < 0 else 1.0) if bez_korotkih else None
    n = pk.perestroit(rez, ch, ST, f, plata)
    return n.S1.shest["dohodnost_pct"], n.S2.shest["dohodnost_pct"]


def proverit_nul():
    _, rez, _ = T.schet()
    ch = T.chleny()
    dop = pz._dop(ch, srezy.OSNOVNOJ, rez, 3)[srezy.OSNOVNOJ]
    baza, bez = _dohodnost(ch, rez), _dohodnost(ch, rez, bez_korotkih=True)
    for i, sid in enumerate(("S1", "S2")):
        assert dop[f"vklad_korotkih_pct_{sid}"] == pytest.approx(baza[i] - bez[i], abs=1e-9) and dop[f"vklad_korotkih_pct_{sid}"] != 0
        assert dop[f"r_nulya_pct_{sid}"] == pytest.approx(dop[f"vklad_korotkih_pct_{sid}"] / dop[f"baza_platy_{sid}"] * 100.0)       # вклад / база платы
    r0 = dop["r_nulya_pct_S1"]
    assert r0 == pytest.approx(dop["r_nulya_pct_S2"])                       # на синтетике короткие сделки у сторон одинаковые
    assert _dohodnost(ch, rez, pz.plata_fn(r0, "b"))[0] == pytest.approx(bez[0], abs=1e-9)        # при r₀ доходность = доходности без коротких: вклад после платы равен нулю
    assert _dohodnost(ch, rez, pz.plata_fn(r0 * 1.1, "b"))[0] < bez[0] - 1e-6


def test_uroven_obnuleniya_ravna_vkladu_k_baze():
    proverit_nul()


def test_mutant_baza_platy_neverna(monkeypatch):
    """Подложенная ошибка: база платы занижена вдвое — уровень обнуления неверен, проверка обязана упасть."""
    orig = pz._vklad_baza

    def x(*a, **kw):
        v, b, k, kn = orig(*a, **kw)
        return v, b / 2, k, kn
    monkeypatch.setattr(pz, "_vklad_baza", x)
    with pytest.raises(AssertionError):
        proverit_nul()


def test_porog_celej_naimenshij_uroven_setki():
    _, rez, _ = T.schet()
    ch = T.chleny()
    for x in korotkie(ch):
        x["ves"] *= 400                                                    # плата растёт линейно по весу: цели начинают выходить при малых r
    baza = {r["srez"]: r for r in psc.stroki_rez("zaem_porog", rez)}
    nashli = pz.porog(rez, ch, ST, srezy.OSNOVNOJ, baza)
    assert any(r is not None for r, _ in nashli.values()), "на синтетике порог не найден"
    for s, (r, celi) in nashli.items():
        if r is None:
            continue
        isx = set(baza[s]["ne_vypolneny"].split(";")) - {""}
        def novye(u):
            row = next(x for x in psc.stroki_rez("z", {E: pk.perestroit(rez, ch, ST, None, pz.plata_fn(u, "b"))}) if x["srez"] == s)
            return (set(row["ne_vypolneny"].split(";")) - {""}) - isx
        assert novye(r) and ";".join(sorted(novye(r))) == celi and r > 0
        assert not any(novye(round(u * 0.1, 10)) for u in range(0, int(round(r * 10))))          # ниже r на сетке 0,1 — ни одна цель не вышла
        assert r == pytest.approx(round(r * 10) / 10)


def test_stroki_zaema_polnye():
    _, rez, _ = T.schet()
    ch = T.chleny()
    pz.POROG_MAKS, staroe = 3.0, pz.POROG_MAKS
    try:
        res = pd.DataFrame(pz.stroki({srezy.OSNOVNOJ: rez, "razrabotka": rez}, {srezy.OSNOVNOJ: ch, "razrabotka": T.chleny("razrabotka")}, {srezy.OSNOVNOJ: ST, "razrabotka": ST}))
    finally:
        pz.POROG_MAKS = staroe
    assert len(res) == 3 * (6 * 2 + 1) and set(res["imya"]) == set(pz.imena()) and set(res["schet"]) == {"a", "b"}
    assert set(res["srez"]) == {"osnovnoj", "2022_2025", "razrabotka"}
    assert (res[res["imya"] == "zaem_5"]["uroven_pct"] == 5).all() and {"korotkih_S1", "korotkih_s_nochami_S2", "vklad_korotkih_pct_S1", "r_nulya_pct_S2"} <= set(res.columns)
    a = res[(res["imya"] == "zaem_50") & (res["schet"] == "a") & (res["srez"] == "osnovnoj")].iloc[0]
    b = res[(res["imya"] == "zaem_50") & (res["schet"] == "b") & (res["srez"] == "osnovnoj")].iloc[0]
    assert a["S1_dohodnost_pct"] == psc.stroki_rez("x", rez)[0]["S1_dohodnost_pct"] and b["S1_dohodnost_pct"] < a["S1_dohodnost_pct"]        # внутридневные короткие: (а) платы нет, (б) есть
