"""K31: пакет по открытому варианту — известные ответы на придуманных данных, мутанты, настоящие файлы (числа раздела 1 и 2 равны исходным csv)."""
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from moex_volatility.kontr.pravila import paket, paket_tablicy as pt, paket_ustoj as pu

PRAVILA = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
ZAKR, SLED = "zakrytie_t", "otkrytie_t1"


# ---------- придуманные данные ----------
def sintetika_bumag(tmp_path, portfel=9.0):
    """17 бумаг B01…B17, доходность бумаги i = i; сумма 153, среднее 9. Портфель в файле — `portfel`."""
    pd.DataFrame([("X", 1)], columns=["variant", "krug_razrabotki"]).to_csv(tmp_path / "SVOD_OTKRYTIJ.csv", index=False)
    pd.DataFrame([(e, "osnovnoj", portfel, portfel) for e in (ZAKR, SLED)],
                 columns=["ispolnenie", "srez", "S1_dohodnost_pct", "S2_dohodnost_pct"]).to_csv(tmp_path / "VOROTA_X.csv", index=False)
    pd.DataFrame([(e, "osnovnoj", s, f"B{i:02d}", float(i)) for e in (ZAKR, SLED) for s in ("S1", "S2") for i in range(1, 18)],
                 columns=["ispolnenie", "srez", "strategiya", "tiker", "dohodnost_pct"]).to_csv(tmp_path / "VOROTA_X_tikery.csv", index=False)
    return pt.Dannye(tmp_path, "X")


def proverit_vklad(vk, razn):
    x = vk[(vk.ispolnenie == ZAKR) & (vk.strategiya == "S1")].set_index("tiker")
    assert x.loc["B05", "bez_bumagi_pct"] == pytest.approx((153 - 5) / 17)         # (сумма − бумага) / 17, не / 16
    assert x.loc["B17", "bez_bumagi_pct"] == pytest.approx(8.0)
    assert set(x[x.v_trojke_luchshih == 1].index) == {"B15", "B16", "B17"}
    assert razn[(ZAKR, "S1")] == (9.0, pytest.approx(9.0))


def test_vklad_bumag_izvestnyj_otvet(tmp_path):
    vk, razn = pu.vklad_bumag(sintetika_bumag(tmp_path))
    proverit_vklad(vk, razn)
    assert len(vk) == 17 * 4


def test_mutant_bez_bumagi_delit_na_16(tmp_path, monkeypatch):
    monkeypatch.setattr(pu, "BUMAG", 16)
    with pytest.raises((AssertionError, ValueError)):
        vk, razn = pu.vklad_bumag(sintetika_bumag(tmp_path))
        proverit_vklad(vk, razn)


def test_raznost_portfelya_i_srednego_nazyvaetsya():
    assert "равна среднему" in pu.ravenstvo(0.804444349, 0.8044443489529413)
    s = pu.ravenstvo(1.0, 0.8)
    assert "НЕ равна" in s and "не точная" in s and "0.2" in s


def test_vklad_trebuet_17_bumag(tmp_path):
    D = sintetika_bumag(tmp_path)
    t = pd.read_csv(tmp_path / "VOROTA_X_tikery.csv")
    t[t.tiker != "B01"].to_csv(tmp_path / "VOROTA_X_tikery.csv", index=False)
    with pytest.raises(ValueError, match="бумаг 16, нужно 17"):
        pu.vklad_bumag(pt.Dannye(tmp_path, "X"))
    assert D.krug == 1


def proverit_interval():
    k, se, lo, hi, p = pu.interval_godovoj(0.4, 0.025, 1089, 0.0, 3.0)
    assert k == pytest.approx(16.0)
    assert se == pytest.approx(16 * math.sqrt((1 + 0.025 ** 2 / 2) / 1089))          # γ₄ = 3, γ₃ = 0: 1 + SR²/2
    assert (lo, hi) == (pytest.approx(0.4 - 1.959964 * se, abs=1e-5), pytest.approx(0.4 + 1.959964 * se, abs=1e-5))
    assert p == pytest.approx(0.5 * (1 + math.erf(0.4 / se / math.sqrt(2))))
    assert pu.se_sharpe(0.5, 100, 0.0, 3.0) == pytest.approx(math.sqrt((1 + 0.125) / 100))
    assert pu.se_sharpe(0.5, 100, 1.0, 3.0) == pytest.approx(math.sqrt((1 + 0.125 - 0.5) / 100))      # положительная асимметрия сужает SE
    assert pu.se_sharpe(0.5, 100, 0.0, 6.0) == pytest.approx(math.sqrt((1 + 0.125 + 3 / 4 * 0.25) / 100))   # лишние γ₄ − 3 = 3


def test_interval_sharpe_izvestnyj_otvet():
    proverit_interval()


def test_mutant_kurtozis_minus_1_vmesto_minus_3(monkeypatch):
    """Подложенная ошибка: (γ₄ − 1)/4 вместе с SR²/2 (двойной счёт) — тест известного ответа обязан упасть."""
    monkeypatch.setattr(pu, "se_sharpe", lambda sr, n, g3, g4: math.sqrt((1 + sr ** 2 / 2 - g3 * sr + (g4 - 1) / 4 * sr ** 2) / n))
    with pytest.raises(AssertionError):
        proverit_interval()


def test_mutant_znak_asimmetrii(monkeypatch):
    monkeypatch.setattr(pu, "se_sharpe", lambda sr, n, g3, g4: math.sqrt((1 + sr ** 2 / 2 + g3 * sr + (g4 - 3) / 4 * sr ** 2) / n))
    with pytest.raises(AssertionError):
        proverit_interval()


def test_otlichiya_parametr_v_S1_i_S2_odin_a_ne_dva():
    def j(okno1, okno2, extra=None):
        s = lambda o: {"vhod": {"okno": o, "porog": 2.0}, "vyhod": {"max_bar": 5}}
        d = {"S1": s(okno1), "S2": s(okno2), "dividendy": True, "den": "osnovnaya"}
        if extra:
            d["S1"]["dop"] = extra
        return d
    assert pu.otlichiya(j(50, 50), j(50, 50)) == []
    assert pu.otlichiya(j(50, 50), j(100, 100)) == [("vhod.okno", 50, 100)]
    assert len(pu.otlichiya(j(50, 50), j(100, 100, {"x": 1}))) == 2                 # параметр, которого нет у первого
    assert pu.otlichiya(j(50, 60), j(100, 100))[0][1] == "S1:50|S2:60"


def test_shirina_blokov_kontroliruetsya():
    with pytest.raises(ValueError, match="> 60"):
        pt.v_kod(["x" * 61])
    with pytest.raises(ValueError, match="> 60"):
        paket.proverit_shirinu("```\n" + "x" * 61 + "\n```")
    paket.proverit_shirinu("```\n" + "x" * 60 + "\n```\n" + "длинный текст вне блока " * 10)


# ---------- настоящие файлы ----------
@pytest.fixture(scope="module")
def paket_i06(tmp_path_factory):
    out = tmp_path_factory.mktemp("paket")
    tekst, csvs = paket.postroit(PRAVILA, out, "I06")
    return out, tekst, csvs


def istochnik(imya, **uslovie):
    t = pd.read_csv(PRAVILA / f"{imya}.csv")
    for k, v in uslovie.items():
        t = t[t[k] == v]
    assert len(t) == 1, (imya, uslovie)
    return t.iloc[0]


def test_sem_razdelov(paket_i06):
    _, tekst, _ = paket_i06
    zagolovki = [s for s in tekst.splitlines() if s.startswith("## ")]
    assert [s[:5] for s in zagolovki] == [f"## {n}." for n in range(1, 8)]
    for podr in ("### 5а", "### 5б", "### 5в", "### 6а", "### 6б", "### 6в"):
        assert podr in tekst


def test_chisla_razdela_1_ravny_ishodnym_csv(paket_i06):
    out, tekst, _ = paket_i06
    c = pd.read_csv(out / "PAKET_I06_1_pokazateli.csv")
    # K32b: Шарп, мера, планка на воротах — основной ряд ставки (VOROTA_STAVKA.csv), «прежн.» — прежний (= VOROTA_I06.csv); остальные числа от ставки не зависят
    stavka = {"osnovnoj": ("osn", "osnovnoj_prezh"), "p2022_2025": ("2022_2025", "p2022_2025_prezh")}
    st = pd.read_csv(PRAVILA / "VOROTA_STAVKA.csv")
    st = st[(st.variant == "I06") & (st.opredelenie == "s_dividendami") & (st.ispolnenie == ZAKR)].set_index("period")
    istoch = {"razrabotka": istochnik("KRUG_9", variant="I06", ispolnenie=ZAKR),
              "osnovnoj": istochnik("VOROTA_I06", srez="osnovnoj", ispolnenie=ZAKR),
              "p2022_2025": istochnik("VOROTA_I06", srez="2022_2025", ispolnenie=ZAKR)}
    proveno = 0
    for r in c.itertuples():
        for per, src in istoch.items():
            kolonka = r.pokazatel if r.strategiya == "S1+S2" else f"{r.strategiya}_{r.pokazatel}"
            if per in stavka and kolonka in ("S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj", "mera", "planka"):
                assert getattr(r, per) == st.loc[stavka[per][0], kolonka], (r.strategiya, r.pokazatel, per)             # основной ряд
                assert getattr(r, stavka[per][1]) == src[kolonka], (r.strategiya, r.pokazatel, per, "прежн.")          # прежний = старый файл
            else:
                assert getattr(r, per) == src[kolonka], (r.strategiya, r.pokazatel, per)
            proveno += 1
    assert proveno == 3 * (2 * 6 + 2)
    s1 = tekst[tekst.index("\nS1  "):].splitlines()
    shapr = next(s for s in s1 if s.startswith("Шарп"))
    for per, src in istoch.items():
        okrugl = st.loc[stavka[per][0], "S1_sharpe_izbytochnyj"] if per in stavka else src["S1_sharpe_izbytochnyj"]
        assert f"{okrugl:.2f}" in shapr


def test_chisla_razdela_2_ravny_ishodnym_csv(paket_i06):
    out, _, _ = paket_i06
    c = pd.read_csv(out / "PAKET_I06_2_sochetaniya.csv")
    assert len(c) == 3 * 4 * 2
    for r in c.itertuples():
        bez = "_bezdiv" if r.dividendy == "bez" else ""
        src = (istochnik(f"KRUG_9{bez}", variant="I06", ispolnenie=r.ispolnenie) if r.period == "razrabotka"
               else istochnik(f"VOROTA_I06{bez}", srez=r.period, ispolnenie=r.ispolnenie))
        assert (r.dohodnost_pct, r.prosadka_pct) == tuple(src[f"{r.strategiya}_{k}"] for k in ("dohodnost_pct", "prosadka_pct"))
        if r.period == "razrabotka":                       # ряд ставки на разработке один, столбца «прежн.» нет
            assert r.sharpe == src[f"{r.strategiya}_sharpe_izbytochnyj"] and pd.isna(r.sharpe_prezh)
        else:                                              # воротa: Шарп — основной ряд (VOROTA_STAVKA.csv), «прежн.» — прежний файл ворот
            osn = istochnik("VOROTA_STAVKA", variant="I06", opredelenie="bez_dividendov" if bez else "s_dividendami", ispolnenie=r.ispolnenie,
                            period="osn" if r.period == "osnovnoj" else "2022_2025")
            assert r.sharpe == osn[f"{r.strategiya}_sharpe_izbytochnyj"] and r.sharpe_prezh == src[f"{r.strategiya}_sharpe_izbytochnyj"]


def test_yanvar_fevral_2026_otdelnoj_strokoj(paket_i06):
    out, tekst, _ = paket_i06
    assert tekst.count("по нему ничего не выбирается") == 1
    assert sum(s.startswith("янв–фев 2026*") for s in tekst.splitlines()) == 2        # с дивидендами и без
    g = pd.read_csv(out / "PAKET_I06_3_gody.csv")
    assert set(g[g.god == 2026].otsenka) == {"2026: по нему ничего не выбирается"} and set(g[g.god < 2026].god) == set(range(2015, 2026))
    i = pd.read_csv(out / "PAKET_I06_3_2026.csv")
    assert {"dnej", "Шарп года 2026", "сделок за отрезок"} <= set(i.pokazatel)


def test_shirina_tablic_paketa(paket_i06):
    _, tekst, _ = paket_i06
    vnutri = False
    for s in tekst.splitlines():
        if s.startswith("```"):
            vnutri = not vnutri
        elif vnutri:
            assert len(s) <= 60, s
    assert not vnutri


def test_17_bumag_i_vklad_na_nastoyashchih_faylah(paket_i06):
    out, _, _ = paket_i06
    vk = pd.read_csv(out / "PAKET_I06_6a_vklad_bumag.csv")
    assert set(vk.groupby(["ispolnenie", "strategiya"]).size()) == {17}
    for (isp, s), x in vk.groupby(["ispolnenie", "strategiya"]):
        port = istochnik("VOROTA_I06", srez="osnovnoj", ispolnenie=isp)[f"{s}_dohodnost_pct"]
        assert x.dohodnost_pct.sum() / 17 == pytest.approx(port, abs=1e-6)
        assert (x.dohodnost_pct.sum() - x.dohodnost_pct).div(17).tolist() == pytest.approx(x.bez_bumagi_pct.tolist())
        assert x.v_trojke_luchshih.sum() == 3
    assert len(pd.read_csv(out / "PAKET_I06_4_bumagi.csv")) == 17 * 2 * 2 * 2         # 2 периода × 2 исполнения × 2 стратегии


def test_momenty_shkala_i_interval(paket_i06):
    out, _, _ = paket_i06
    m = pd.read_csv(out / "PAKET_I06_6c_momenty.csv")
    assert len(m) == 16 and ((m.k_shkala / m.k_proverka_sqrt_dnej_let - 1).abs() < 1e-6).all()
    assert (m.kurtozis_polnyj > 3).all()                      # полный куртозис с тяжёлыми хвостами: заведомо > 3 (у избыточного было бы ≈ 3 меньше)
    assert ((m.nizhn_2_5 < m.sharpe_tablicy) & (m.sharpe_tablicy < m.verhn_97_5)).all()


def test_sosedi_otkrytye_ne_bolee_dvuh_parametrov(paket_i06):
    out, _, _ = paket_i06
    s = pd.read_csv(out / "PAKET_I06_6b_sosedi.csv")
    assert list(s.variant) == ["I06", "E02", "E03", "E06", "G20", "I07", "I09", "J07", "J08", "J22"]     # E03 — I06 без фильтра рынка
    otkr = set(pd.read_csv(PRAVILA / "SVOD_OTKRYTIJ.csv").variant)
    assert set(s.variant) <= otkr and set(s.opredelenie_razr) == {"s_dividendami"}
    assert "чем отличается" in paket_i06[1] or "«чем отличается»" in paket_i06[1]
    assert s.set_index("variant").loc["E03", "otlichiya"].startswith("rynok ")


def test_blok_filtra_odno_otlichie():
    def j(rynok, okno=200, max_bar=5):
        s = {"vhod": {"okno": 50}, "vyhod": {"max_bar": max_bar}}
        if rynok:
            s["rynok"] = {"rezhim": "vyshe", "tf": "1d", "okno": okno}
        return {"S1": s, "S2": dict(s), "dividendy": True, "den": "osnovnaya"}
    assert len(pu.otlichiya(j(True), j(False))) == 1                                   # блока нет: три листа, одно отличие
    assert len(pu.otlichiya(j(True), j(False, max_bar=10))) == 2
    assert len(pu.otlichiya(j(True), j(True, okno=100))) == 1
    assert pu.otlichiya({**j(True), "dividendy": False}, j(True)) == []                # флаг dividendy не параметр
    assert len(pu.otlichiya(j(True), j(True, okno=100, max_bar=10))) == 2


def test_5b_chisla_sdelok_oboih(paket_i06):
    out, tekst, _ = paket_i06
    sd = pd.read_csv(PRAVILA / "USTOJCHIVOST_I06_sdvig.csv")
    r = sd[(sd.parametr.str.contains("max_bar")) & (sd.znachenie == 10) & (sd.ispolnenie == "zakrytie_t")].iloc[0]
    assert r.sdelok_S1 != r.sdelok_S2                                                  # такие строки есть: поэтому нужны оба числа
    assert "сд.S1 сд.S2" in tekst
    assert f"{int(r.sdelok_S1):>6}{int(r.sdelok_S2):>6}" in tekst


def test_6v_dva_sharpa_nazvany_i_ne_smeshany(paket_i06):
    out, tekst, _ = paket_i06
    m = pd.read_csv(out / "PAKET_I06_6c_momenty.csv")
    r = m[(m.srez == "osnovnoj") & (m.opredelenie == "s_dividendami") & (m.ispolnenie == "zakrytie_t") & (m.strategiya == "S1")].iloc[0]
    mo = istochnik("VOROTA_I06_momenty", srez="osnovnoj", opredelenie="s_dividendami", ispolnenie="zakrytie_t", strategiya="S1")
    assert r.sharpe_ryada == pytest.approx(mo["srednee"] / mo["std"] * r.k_shkala)
    assert r.sharpe_ryada != pytest.approx(r.sharpe_tablicy, abs=0.05)                  # 0,50 против 0,40: это разные величины
    assert round(r.p_sharpe_gt_0 * 100, 1) == 79.8 and round(r.p_ryada_gt_0 * 100, 1) == 85.4      # (1) — центр на основном ряде (было 79,7), (2) — моменты прежнего ряда
    assert "(1) Шарп таблицы" in tekst and "(2) Шарп самого избыточного ряда" in tekst
    assert "избыточный и «торговый» Шарпы здесь не различаются" not in tekst
    assert "(γ₄ − 3)" not in tekst and "√((1 − γ₃·SR + (γ₄ − 1)/4·SR²) / n)" in tekst


def test_interval_ryada_izvestnyj_otvet():
    sr, se, lo, hi, p = pu.interval_ryada(16.0, 0.0004, 0.0008, 1089, 0.0, 3.0)         # дневной SR = 0,5, годовой 0,5 · 16 = 8
    assert sr - 1.959964 * se == pytest.approx(lo, abs=1e-5)
    assert sr == pytest.approx(8.0) and se == pytest.approx(16 * math.sqrt((1 + 0.125) / 1089))
    assert p == pytest.approx(0.5 * (1 + math.erf(8.0 / se / math.sqrt(2))))


def test_schetchiki_728_44(paket_i06):
    out, _, _ = paket_i06
    c = pd.read_csv(out / "PAKET_I06_7_schetchiki.csv").set_index("pokazatel")
    assert (c.loc["popytok", "znachenie"], c.loc["otkrytij", "znachenie"], c.loc["nomer_otkrytiya", "znachenie"]) == (728, 44, 18)
    assert c.loc["znak_oba_sovpali", "znachenie"] == 1                    # блок 7а пакета — состояние OTCHET_19: 728 и 44 — неизменные числа


def schetchiki_iz_faylov(kat, do_kruga=22):
    """(попыток, открытий, просмотров I06) тем же расчётом, что в 7б, но независимо от кода пакета: списки карточек ≤ do_kruga, реестр, PROSMOTRY."""
    karty = {int(f.stem.split("_")[1]): json.loads(f.read_text(encoding="utf-8"))["varianty"] for f in (kat / "varianty").glob("KARTOCHKA_*.json")}
    krug = {v: n for n, ids in sorted(karty.items(), reverse=True) for v in ids}
    reestr = pd.read_csv(kat / "VOROTA_REESTR.csv")["variant"].drop_duplicates()
    pr = pd.read_csv(kat / "PROSMOTRY.csv")
    return (2 * sum(len(ids) for n, ids in karty.items() if n <= do_kruga),
            sum(1 for v in reestr if krug[v] <= do_kruga),
            int(((pr.variant == "I06") & pr.vid.isin(["bez_bumagi", "sdvig", "butstrap", "para"])).sum()))   # K40d: `para` — чтение открытого периода, входит в N


def test_schetchiki_paketa_ravny_faylam(paket_i06):
    out, _, _ = paket_i06
    pop, otk, chten = schetchiki_iz_faylov(PRAVILA)
    r = pd.read_csv(out / "PAKET_I06_7b_popravka.csv").iloc[0]
    assert (r.n_popytok, r.n_otkrytij, r.n_prosmotrov, r.n_popravki) == (pop, otk, chten, otk + chten)
    reestr = pd.read_csv(PRAVILA / "VOROTA_REESTR.csv")
    assert len(reestr) == reestr.variant.nunique() >= 47               # открытия только добавляются; после № 47 (X11, Y07, Y10) их может быть больше
    assert otk == 47                                                   # состояние круга 22 неизменно, сколько бы открытий ни было позже


def test_chisla_paketa_idut_za_faylami_a_ne_konstanta(tmp_path):
    """Подменённые реестр и просмотры (+1 открытие круга ≤ 22, +1 просмотр I06): N пакета обязан вырасти — константа 47 это не пройдёт."""
    kat = tmp_path / "kat"
    kat.mkdir()
    for f in PRAVILA.iterdir():
        if f.name not in ("VOROTA_REESTR.csv", "PROSMOTRY.csv"):
            (kat / f.name).symlink_to(f)
    reestr, pr = pd.read_csv(PRAVILA / "VOROTA_REESTR.csv"), pd.read_csv(PRAVILA / "PROSMOTRY.csv")
    ids = json.loads((PRAVILA / "varianty" / "KARTOCHKA_1.json").read_text(encoding="utf-8"))["varianty"]
    novyj = next(v for v in ids if v not in set(reestr.variant))
    pd.concat([reestr, reestr.iloc[[0]].assign(variant=novyj)]).to_csv(kat / "VOROTA_REESTR.csv", index=False)
    pd.concat([pr, pr[pr.vid == "sdvig"].iloc[[0]].assign(variant="I06")]).to_csv(kat / "PROSMOTRY.csv", index=False)
    pop, otk, chten = schetchiki_iz_faylov(kat)
    assert (otk, chten) == (48, schetchiki_iz_faylov(PRAVILA)[2] + 1)   # +1 открытие и +1 просмотр к состоянию файлов (29 до K40d, 30 с `para`)
    (tmp_path / "out").mkdir()
    paket.postroit(kat, tmp_path / "out", "I06")
    r = pd.read_csv(tmp_path / "out" / "PAKET_I06_7b_popravka.csv").iloc[0]
    assert (r.n_popytok, r.n_otkrytij, r.n_prosmotrov, r.n_popravki) == (pop, 48, chten, 48 + chten)


def test_povtor_pobajtno(paket_i06, tmp_path):
    out, _, csvs = paket_i06
    paket.postroit(PRAVILA, tmp_path, "I06")
    imena = ["PAKET_I06.md"] + [f"{k}.csv" for k in csvs]
    assert len(imena) == 1 + 14
    for f in imena:
        assert hashlib.sha256((tmp_path / f).read_bytes()).digest() == hashlib.sha256((out / f).read_bytes()).digest(), f


def test_tolko_chtenie_nikakih_dannyh_cen():
    istochniki = [Path(m.__file__).read_text(encoding="utf-8") for m in (paket, pt, pu)]
    for t in istochniki:
        assert "kontr/out" not in t and "dannye_tf" not in t and "krug" not in t.replace("krug_razrabotki", "").replace("self.krug", "").replace("D.krug", "").replace("`krug`", "")


def test_variant_ne_otkryt_oshibka(tmp_path):
    pd.DataFrame([("A", 1)], columns=["variant", "krug_razrabotki"]).to_csv(tmp_path / "SVOD_OTKRYTIJ.csv", index=False)
    with pytest.raises(ValueError, match="не открыт"):
        pt.Dannye(tmp_path, "Z")
    with pytest.raises(FileNotFoundError):
        pt.Dannye(tmp_path, "A").csv("KRUG_1")
    json.dumps({})
