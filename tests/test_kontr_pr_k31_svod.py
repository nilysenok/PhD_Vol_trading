"""K31: свод по семействам — известный ответ на придуманном каталоге, мутанты, настоящие файлы (728 / 44 / 9, совпадение с SEMEJSTVA_OTCHETA)."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from moex_volatility.kontr.pravila import paket_stavka as ps, svod_semejstv as sv

PRAVILA = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"


def _krug(stroki):
    """stroki: (вариант, исполнение, S1, S2, мало_сделок)."""
    return pd.DataFrame(stroki, columns=["variant", "ispolnenie", "S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj", "malo_sdelok"])


def sintetika(tmp_path):
    (tmp_path / "varianty").mkdir()
    for vid, baza, sem in (("a1", None, "x_a"), ("a2", "cena", "x_a"), ("b1", "otnositelno_indeksa", "x_b")):
        vhod = {"okno": 50} if baza is None else {"okno": 50, "baza": baza}
        s = {"tf_signala": "1d", "vhod": vhod}
        (tmp_path / "varianty" / f"{vid}.json").write_text(json.dumps({"id": vid, "semejstvo": sem, "S1": s, "S2": s}), encoding="utf-8")
    # круг 1 (без дивидендов): a1 — min4 0,6, прошёл; a2 — S1 огромный, S2 мал: min4 0,1
    _krug([("a1", "zakrytie_t", 0.9, 0.8, 0), ("a1", "otkrytie_t1", 0.7, 0.6, 0),
           ("a2", "zakrytie_t", 3.0, 0.1, 0), ("a2", "otkrytie_t1", 2.9, 0.2, 0)]).to_csv(tmp_path / "KRUG_1.csv", index=False)
    # круг 2 (есть _bezdiv): b1 — min4 0,55, но «мало сделок» у одной строки
    _krug([("b1", "zakrytie_t", 0.9, 0.8, 1), ("b1", "otkrytie_t1", 0.55, 0.6, 0)]).to_csv(tmp_path / "KRUG_2.csv", index=False)
    (tmp_path / "KRUG_2_bezdiv.csv").write_text("variant\n", encoding="utf-8")
    # SVOD_OTKRYTIJ.csv — прежний ряд ставки; VOROTA_STAVKA.csv — основной (K32b) и прежний ряд
    pd.DataFrame([("a1", 1, 1, 0.2, 0.3, 0.9, 0.8), ("b1", 2, 0, -0.4, 0.5, 0.9, 0.8)],
                 columns=["variant", "krug_razrabotki", "znak_oba_sovpali", "S1_sharpe_vorota", "S2_sharpe_vorota", "S1_sharpe_razr", "S2_sharpe_razr"]).to_csv(
        tmp_path / "SVOD_OTKRYTIJ.csv", index=False)
    stavka(tmp_path, [("a1", 0.25, 0.35, 0.2, 0.3), ("b1", -0.35, 0.55, -0.4, 0.5)])


def stavka(kat, stroki):
    """VOROTA_STAVKA.csv: (вариант, S1 осн., S2 осн., S1 прежн., S2 прежн.), период osn, закрытие t, с дивидендами."""
    pd.DataFrame([(v, "s_dividendami", "zakrytie_t", "osn", a, b, 1.0, 0, c, d, 1.0, 0) for v, a, b, c, d in stroki],
                 columns=["variant", "opredelenie", "ispolnenie", "period", "S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj", "mera", "planka",
                          "S1_sharpe_izbytochnyj_prezhnyaya_stavka", "S2_sharpe_izbytochnyj_prezhnyaya_stavka", "mera_prezhnyaya_stavka",
                          "planka_prezhnyaya_stavka"]).to_csv(kat / "VOROTA_STAVKA.csv", index=False)


def proverit(tmp_path):
    out = sv.postroit(tmp_path, tmp_path).set_index("semejstvo")
    a, b, vse = out.loc["cena"], out.loc["indeks"], out.loc["vse"]
    assert (a.variantov, a.popytok, a.vypolnili, a.otkryto, a.znak_sovpal) == (2, 4, 1, 1, 1)
    assert (b.variantov, b.popytok, b.vypolnili, b.otkryto, b.znak_sovpal) == (1, 2, 0, 1, 0)
    assert (a.razr_id, round(a.razr_min4, 6)) == ("a1", 0.6)          # не a2 с S1 = 3,0
    assert (a.vorota_id, a.vorota_S1, a.vorota_S2) == ("a1", 0.25, 0.35)               # основной ряд ставки
    assert (b.vorota_id, b.vorota_S1, b.vorota_S2) == ("b1", -0.35, 0.55)
    assert (a.vorota_prezh_id, a.vorota_prezh_S1, a.vorota_prezh_S2) == ("a1", 0.2, 0.3)   # прежний ряд — отдельные столбцы
    assert (b.vorota_prezh_id, b.vorota_prezh_S1, b.vorota_prezh_S2) == ("b1", -0.4, 0.5)
    assert (vse.variantov, vse.popytok, vse.vypolnili, vse.otkryto, vse.znak_sovpal) == (3, 6, 1, 2, 1)
    assert (vse.razr_id, vse.vorota_id) == ("a1", "a1")            # b1 на воротах: min = −0,4


def test_izvestnyj_otvet_sinteticheskogo_kataloga(tmp_path):
    sintetika(tmp_path)
    proverit(tmp_path)
    vse = pd.read_csv(tmp_path / "SEMEJSTVA_VSEH.csv")
    assert list(vse.columns) == ["variant", "krug", "semejstvo_karty", "semejstvo_otcheta"] and len(vse) == 3
    assert vse.set_index("variant").loc["a1", "semejstvo_otcheta"] == "cena"          # нет базы → собственная цена


def test_mutant_luchshij_po_S1_vmesto_min(tmp_path, monkeypatch):
    sintetika(tmp_path)
    ishod = sv.varianty_kruga

    def mutant(t):
        return [(v, n, float(t[t.variant == v]["S1_sharpe_izbytochnyj"].max()), m, ok) for v, n, _, m, ok in ishod(t)]
    monkeypatch.setattr(sv, "varianty_kruga", mutant)
    with pytest.raises(AssertionError):
        proverit(tmp_path)


def test_mutant_popytki_ravny_chislu_variantov(tmp_path, monkeypatch):
    sintetika(tmp_path)
    ishod = sv.varianty_kruga
    monkeypatch.setattr(sv, "varianty_kruga", lambda t: [(v, 1, mn, m, ok) for v, _, mn, m, ok in ishod(t)])
    with pytest.raises(AssertionError):
        proverit(tmp_path)


def test_mutant_malo_sdelok_ne_uchityvaetsya(tmp_path, monkeypatch):
    sintetika(tmp_path)
    ishod = sv.varianty_kruga
    monkeypatch.setattr(sv, "varianty_kruga", lambda t: [(v, n, mn, m, mn > 0.5) for v, n, mn, m, _ in ishod(t)])
    with pytest.raises(AssertionError):
        proverit(tmp_path)


def _pozdnij_krug(tmp_path):
    """Круг 3 с вариантом c1 (вне круга ≤ 2) и его открытием — «более поздний круг в каталоге»."""
    s = {"tf_signala": "1d", "vhod": {"okno": 50}}
    (tmp_path / "varianty" / "c1.json").write_text(json.dumps({"id": "c1", "semejstvo": "x_a", "S1": s, "S2": s}), encoding="utf-8")
    _krug([("c1", "zakrytie_t", 0.9, 0.8, 0), ("c1", "otkrytie_t1", 0.7, 0.6, 0)]).to_csv(tmp_path / "KRUG_3.csv", index=False)
    so = pd.read_csv(tmp_path / "SVOD_OTKRYTIJ.csv")
    so.loc[len(so)] = ["c1", 3, 1, 0.9, 0.9, 0.9, 0.8]
    so.to_csv(tmp_path / "SVOD_OTKRYTIJ.csv", index=False)
    st = pd.read_csv(tmp_path / "VOROTA_STAVKA.csv")
    st.loc[len(st)] = ["c1", "s_dividendami", "zakrytie_t", "osn", 0.9, 0.9, 1.0, 0, 0.9, 0.9, 1.0, 0]
    st.to_csv(tmp_path / "VOROTA_STAVKA.csv", index=False)


def test_pozdnij_krug_ne_menyaet_svod_za_N(tmp_path):
    sintetika(tmp_path)
    do = tmp_path / "do"
    do.mkdir()
    sv.postroit(tmp_path, do, 2)
    _pozdnij_krug(tmp_path)
    posle = tmp_path / "posle"
    posle.mkdir()
    sv.postroit(tmp_path, posle, 2)
    for f in ("SEMEJSTVA_VSEH_2.csv", "SVOD_SEMEJSTV_2.csv", "SVOD_SEMEJSTV_2.md"):
        assert (do / f).read_bytes() == (posle / f).read_bytes(), f
    assert "круги 1–2" in (posle / "SVOD_SEMEJSTV_2.md").read_text(encoding="utf-8")
    vse = pd.read_csv(posle / "SVOD_SEMEJSTV_2.csv").set_index("semejstvo").loc["vse"]
    assert (vse.variantov, vse.otkryto) == (3, 2)
    # свод за 3 круга — другой (мутант «круги не обрезаются» тем самым ловится)
    sv.postroit(tmp_path, posle, 3)
    assert pd.read_csv(posle / "SVOD_SEMEJSTV_3.csv").set_index("semejstvo").loc["vse", "variantov"] == 4
    assert not (posle / "SVOD_SEMEJSTV.md").exists()          # имена без суффикса — только при N = 19


def test_mutant_krugi_ne_obrezayutsya(tmp_path, monkeypatch):
    sintetika(tmp_path)
    _pozdnij_krug(tmp_path)
    ishod = sv.zagruzit_krugi
    monkeypatch.setattr(sv, "zagruzit_krugi", lambda kat, do=19: ishod(kat, 10**6))
    sv.postroit(tmp_path, tmp_path, 2)
    assert pd.read_csv(tmp_path / "SVOD_SEMEJSTV_2.csv").set_index("semejstvo").loc["vse", "variantov"] == 4    # тест выше на это падает


def test_neizvestnaya_baza_oshibka_a_ne_molchanie():
    with pytest.raises(ValueError, match="неизвестная база"):
        sv.semejstvo({"id": "z", "S1": {"tf_signala": "1d", "vhod": {"baza": "novaya"}}, "S2": {}})


@pytest.fixture(scope="module")
def nastoyashchie(tmp_path_factory):
    out = tmp_path_factory.mktemp("svod")
    sv.postroit(PRAVILA, out)
    return out


@pytest.fixture(scope="module")
def nastoyashchie22(tmp_path_factory):
    out = tmp_path_factory.mktemp("svod22")
    sv.postroit(PRAVILA, out, 22)
    return out


def test_summy_728_44_9(nastoyashchie):
    vse = pd.read_csv(nastoyashchie / "SVOD_SEMEJSTV.csv").set_index("semejstvo").loc["vse"]
    assert (vse.popytok, vse.otkryto, vse.znak_sovpal, vse.variantov) == (728, 44, 9, 364)
    summa = pd.read_csv(nastoyashchie / "SVOD_SEMEJSTV.csv")
    summa = summa[summa.semejstvo != "vse"]
    assert (summa.popytok.sum(), summa.otkryto.sum(), summa.znak_sovpal.sum(), summa.variantov.sum()) == (728, 44, 9, 364)


def test_spisok_variantov_sovpadaet_s_kartochkami():
    for n, t in sv.zagruzit_krugi(PRAVILA).items():
        spisok = json.loads((PRAVILA / "varianty" / f"KARTOCHKA_{n}.json").read_text(encoding="utf-8"))["varianty"]
        assert list(dict.fromkeys(t["variant"])) == spisok, n
    assert sorted(sv.zagruzit_krugi(PRAVILA)) == list(range(1, 20))


@pytest.mark.parametrize("n, otkryto, variantov", [(19, 44, 364), (22, 47, 400)])
def test_semejstva_sovpadayut_s_otcheta_po_otkrytym_do_kruga_N(nastoyashchie, nastoyashchie22, n, otkryto, variantov):
    """Свод «до круга N»: в сравнение идут открытые варианты кругов ≤ N (`SEMEJSTVA_OTCHETA.csv` пополняется открытиями следующих кругов)."""
    vse = pd.read_csv((nastoyashchie if n == 19 else nastoyashchie22) / ("SEMEJSTVA_VSEH.csv" if n == 19 else f"SEMEJSTVA_VSEH_{n}.csv"))
    ozhid = dict(pd.read_csv(PRAVILA / "SEMEJSTVA_OTCHETA.csv").pipe(lambda t: zip(t.variant, t.semejstvo_otcheta)))
    krug_vseh = {}
    for k, ids in ps.karty(PRAVILA, 10 ** 6).items():
        for v in ids:
            krug_vseh.setdefault(v, k)
    nuzhnye = [v for v in ps.otkrytye(PRAVILA, 10 ** 6) if krug_vseh[v] <= n]
    assert len(nuzhnye) == otkryto and set(nuzhnye) <= set(ozhid)               # все открытые круги ≤ N есть в файле ожидаемых
    mine = {(r.variant, r.krug): r.semejstvo_otcheta for r in vse.itertuples()}
    for v in nuzhnye:
        assert mine[(v, krug_vseh[v])] == ozhid[v], v
    assert len(vse) == variantov and set(vse.semejstvo_otcheta) <= set(sv.NAZVANIYA)


def test_shirina_tablic_svoda(nastoyashchie):
    vnutri = False
    for s in (nastoyashchie / "SVOD_SEMEJSTV.md").read_text(encoding="utf-8").splitlines():
        if s.startswith("```"):
            vnutri = not vnutri
        elif vnutri:
            assert len(s) <= 60, s


def test_D06_ne_luchshij_v_tablice_a_v_ogovorke(nastoyashchie):
    s = pd.read_csv(nastoyashchie / "SVOD_SEMEJSTV.csv").set_index("semejstvo")
    assert s.loc["indeks", "razr_id"] == "E02" and s.loc["indeks", "defekt_id"] == "D06"
    assert s.loc["indeks", "defekt_min4"] > s.loc["indeks", "razr_min4"]
    assert not set(s.razr_id) & set(sv.DEFEKTNYE)                  # дефектные в таблицу лучших не попадают ни в одном семействе
    t = (nastoyashchie / "SVOD_SEMEJSTV.md").read_text(encoding="utf-8")
    assert "E02†" in t and "D06 (круг 4, мин.4 0.87)" in t and "PRAVILA_2.md" in t


def test_mutant_defektnye_ne_isklyucheny(monkeypatch, nastoyashchie, tmp_path):
    monkeypatch.setattr(sv, "DEFEKTNYE", ())
    sv.postroit(PRAVILA, tmp_path)
    assert pd.read_csv(tmp_path / "SVOD_SEMEJSTV.csv").set_index("semejstvo").loc["indeks", "razr_id"] == "D06"    # тест выше на это падает


def test_spornye_otneseniya_sovpadayut_s_tablicej(nastoyashchie):
    vse = pd.read_csv(nastoyashchie / "SEMEJSTVA_VSEH.csv").drop_duplicates("variant").set_index("variant")
    otkr = set(pd.read_csv(PRAVILA / "SVOD_OTKRYTIJ.csv").variant)
    t = (nastoyashchie / "SVOD_SEMEJSTV.md").read_text(encoding="utf-8")
    assert "## Спорные отнесения неоткрытых вариантов" in t
    for _, ids, sem in sv.SPORNYE:
        assert all(vse.loc[i, "semejstvo_otcheta"] == sem and i not in otkr for i in ids), ids


def test_komanda_za_19_kruzhkov_sovpadaet_s_faylami_v_kataloge(tmp_path):
    sv.main(["--do-kruga", "19", "--vhod", str(PRAVILA), "--out", str(tmp_path)])
    for f in ("SEMEJSTVA_VSEH.csv", "SVOD_SEMEJSTV.csv", "SVOD_SEMEJSTV.md"):
        assert (tmp_path / f).read_bytes() == (PRAVILA / f).read_bytes(), f


def test_povtor_pobajtno(nastoyashchie, tmp_path):
    sv.postroit(PRAVILA, tmp_path)
    for f in ("SEMEJSTVA_VSEH.csv", "SVOD_SEMEJSTV.csv", "SVOD_SEMEJSTV.md"):
        assert hashlib.sha256((tmp_path / f).read_bytes()).digest() == hashlib.sha256((nastoyashchie / f).read_bytes()).digest()
