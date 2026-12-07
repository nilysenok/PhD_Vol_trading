"""K32b (К-034): пакет I06 и свод на основном ряде ставки, прежний — отдельным столбцом; сводка устойчивости 2022–2026; N поправки = открытия + просмотры.
Настоящие файлы каталога `pravila/` (читаются только готовые csv), синтетика во временных каталогах, мутанты (подмена кода → проверка обязана упасть)."""
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from moex_volatility.kontr.pravila import dsr, paket, paket_stavka as ps, paket_tablicy as pt, paket_ustoj as pu, paket_ustoj2226 as u26, svod_semejstv as sv
from test_kontr_pr_k31_svod import sintetika, stavka

PRAVILA = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
ZAKR, SLED = "zakrytie_t", "otkrytie_t1"


@pytest.fixture(scope="module")
def D():
    return pt.Dannye(PRAVILA, "I06")


@pytest.fixture(scope="module")
def paket_i06(tmp_path_factory):
    out = tmp_path_factory.mktemp("paket32")
    paket.postroit(PRAVILA, out, "I06")
    return out


@pytest.fixture(scope="module")
def svody(tmp_path_factory):
    out = tmp_path_factory.mktemp("svod32")
    for n in (19, 22):
        sv.postroit(PRAVILA, out, n)
    return out


# ---------- основной и прежний ряд ----------
def proverit_razlichie(D):
    """2025 год: основной и прежний Шарп различаются, основной — из VOROTA_STAVKA, прежний — из прежнего файла ворот."""
    osn, pr = D.sharpe_goda(2025, ZAKR, "S1"), D.sharpe_goda(2025, ZAKR, "S1", ryad="prezhnij")
    staryj = pd.read_csv(PRAVILA / "VOROTA_I06_gody.csv")
    staryj = staryj[(staryj.god == 2025) & (staryj.ispolnenie == ZAKR) & (staryj.strategiya == "S1")].sharpe_izbytochnyj.iloc[0]
    assert osn != pr and abs(osn - pr) < 0.01          # разные ряды, разница мала (0,1974 против 0,1965)
    assert pr == pytest.approx(staryj, abs=ps.DOPUSK)  # «прежн.» = прежнее число
    assert osn == pytest.approx(0.1974118609, abs=ps.DOPUSK)


def test_osnovnoj_i_prezhnij_razlichayutsya_na_2025(D):
    proverit_razlichie(D)


def test_na_razrabotke_ryady_ravny_i_prezh_stolbca_net(D, paket_i06):
    assert D.stroka("razrabotka", ZAKR).equals(D.stroka("razrabotka", ZAKR, ryad="prezhnij"))
    g = pd.read_csv(paket_i06 / "PAKET_I06_3_gody.csv")
    assert g[g.god <= 2021].sharpe_prezh.isna().all() and g[(g.god >= 2022) & (g.god <= 2025)].sharpe_prezh.notna().all()
    s = pd.read_csv(paket_i06 / "PAKET_I06_2_sochetaniya.csv")
    assert s[s.period == "razrabotka"].sharpe_prezh.isna().all() and s[s.period != "razrabotka"].sharpe_prezh.notna().all()
    r = g[(g.god == 2025) & (g.dividendy == "s") & (g.ispolnenie == ZAKR) & (g.strategiya == "S1")].iloc[0]
    assert r.sharpe != r.sharpe_prezh                       # 2025: ряды различаются в пакете
    z = g[(g.god == 2022) & (g.strategiya == "S1")]
    assert (z.sharpe == z.sharpe_prezh).all()               # 2022: сделок нет, ряд не важен


def test_prezhnij_ryad_v_stavke_raven_staromu_failu_vorot(D):
    """VOROTA_STAVKA.csv, столбцы прежнего ряда, равны числам прежних VOROTA_I06*.csv (K32a): иначе столбец «прежн.» врёт."""
    for bez in (False, True):
        for per in ("osnovnoj", "2022_2025"):
            for isp in (ZAKR, SLED):
                staryj = pd.read_csv(PRAVILA / f"VOROTA_I06{'_bezdiv' if bez else ''}.csv")
                staryj = staryj[(staryj.srez == per) & (staryj.ispolnenie == isp)].iloc[0]
                for k in ("S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj", "mera", "planka"):
                    assert D.stroka(per, isp, bez, "prezhnij")[k] == pytest.approx(staryj[k], abs=ps.DOPUSK), (bez, per, isp, k)


def test_mutant_osnovnoj_ravno_prezhnemu(D, monkeypatch):
    ishod = ps.Ryady.stroka
    monkeypatch.setattr(ps.Ryady, "stroka", lambda self, *a: _prezh_kak_osn(ishod(self, *a)))
    with pytest.raises(AssertionError):
        proverit_razlichie(D)


def _prezh_kak_osn(r):
    r = r.copy()
    for k in ps.KLYUCHI:
        r[k] = r[k + ps.SUFFIKS]
    return r


def test_mutant_prezhnij_iz_osnovnogo(D, monkeypatch):
    monkeypatch.setattr(pt.Dannye, "sharpe_goda", lambda self, god, isp, s, bezdiv=False, ryad="osnovnoj": ps.Ryady.stroka(
        self.ryady, self.vid, ps.opredelenie(bezdiv), isp, god)[f"{s}_sharpe_izbytochnyj"])
    with pytest.raises(AssertionError):
        proverit_razlichie(D)


# ---------- N поправки ----------
def test_n_popravki_otkrytiya_plyus_prosmotry():
    otk, chten = len(ps.otkrytye(PRAVILA)), ps.prosmotry(PRAVILA, "I06")
    assert ps.n_popravki(otk, chten) == otk + chten == 76
    assert otk == 47 and ps.chislo_popytok(PRAVILA) == 800
    assert chten == 29 and ps.USTOJ_VIDY == ("bez_bumagi", "sdvig", "butstrap", "para")


def test_razlozhenie_n_i06():
    """K40d: 28 строк устойчивости (17 без бумаги + 10 сдвигов + 1 бутстрап) и ровно 1 `para`; 44+ строки `pereschet_stavki` не входят."""
    t = pd.read_csv(PRAVILA / "PROSMOTRY.csv")
    t = t[t.variant == "I06"]
    assert t.vid.isin(["bez_bumagi", "sdvig", "butstrap"]).sum() == 28
    assert (t.vid == "para").sum() == 1 and ps.chislo_para(PRAVILA, "I06") == 1
    assert ps.prosmotry(PRAVILA, "I06") == 28 + 1


def chteniya_iz_faylov():
    """Просмотры I06 по `PROSMOTRY.csv` с видами `USTOJ_VIDY` (перечень записан здесь отдельно — не из кода пакета)."""
    t = pd.read_csv(PRAVILA / "PROSMOTRY.csv")
    return int(((t.variant == "I06") & t.vid.isin(["bez_bumagi", "sdvig", "butstrap", "para"])).sum())


def proverit_n(paket_dir):
    p = pd.read_csv(paket_dir / "PAKET_I06_7b_popravka.csv")
    otk, chten = len(ps.otkrytye(PRAVILA)), chteniya_iz_faylov()
    assert set(p.n_otkrytij) == {otk} and set(p.n_prosmotrov) == {chten} and set(p.n_popravki) == {otk + chten} and set(p.n_popytok) == {800}


def test_n_v_pakete_ravno_istochnikam(paket_i06):
    proverit_n(paket_i06)
    p = pd.read_csv(paket_i06 / "PAKET_I06_7b_popravka.csv")
    assert (p.dsr_n_popytok <= p.dsr_n_popravki).all() and (p.dsr_n_popravki <= p.dsr_n_otkrytij).all()    # DSR убывает с ростом N
    r = p[(p.srez == "osnovnoj") & (p.ryad == "osnovnoj") & (p.strategiya == "S1")].iloc[0]
    sr = 0.02438025212 * r.sharpe_tablicy / 0.397673497            # дневной Шарп × (основной / прежний годовой)
    assert r.sr_dnevnoj == pytest.approx(sr, rel=1e-9)
    assert r.dsr_n_popravki == pytest.approx(dsr.dsr(sr, 1089, 3.057490431, 78.56692619, 1.700e-3, 47 + chteniya_iz_faylov()), rel=1e-3)   # V — как в OTCHET_22.md (округление 4 знака)


def test_mutant_bez_prosmotrov(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "prosmotry", lambda kat, vid: 0)
    paket.postroit(PRAVILA, tmp_path, "I06")
    with pytest.raises(AssertionError):
        proverit_n(tmp_path)                             # N = 47, а не 76


def test_mutant_para_ne_v_n(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "USTOJ_VIDY", ("bez_bumagi", "sdvig", "butstrap"))
    paket.postroit(PRAVILA, tmp_path, "I06")
    with pytest.raises(AssertionError):
        proverit_n(tmp_path)                             # N = 75: строка `para` обязана входить в N


def test_mutant_pereschet_stavki_v_prosmotrah(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "USTOJ_VIDY", (*ps.USTOJ_VIDY, "pereschet_stavki"))
    monkeypatch.setattr(ps, "prosmotry", lambda kat, vid: int((pd.read_csv(Path(kat) / "PROSMOTRY.csv").vid.isin(ps.USTOJ_VIDY)).sum()))
    paket.postroit(PRAVILA, tmp_path, "I06")
    with pytest.raises(AssertionError):
        proverit_n(tmp_path)                             # 44 пересчёта ставки не должны попадать в N


# ---------- сводка устойчивости 2022–2026 ----------
def test_svodka_ustojchivosti(D, paket_i06):
    st, r1 = u26.bez_bumagi(D)
    zs1 = next(r for r in r1 if r["ispolnenie"] == ZAKR and r["strategiya"] == "S1")
    assert (zs1["min_bumaga"], zs1["max_bumaga"], zs1["bumag"]) == ("HYDR", "PHOR", 17)
    n, znak, vyshe, baza, _ = u26.sdvigi(D)
    assert (n, znak, vyshe) == (10, 9, 3) and baza == pytest.approx(0.3446, abs=1e-4)
    tekst = (paket_i06 / "PAKET_I06.md").read_text(encoding="utf-8")
    assert "не делались" not in tekst and "PAKET_I06_ustoj_2226" in tekst
    b = pd.read_csv(paket_i06 / "PAKET_I06_6_ustoj_2226.csv")
    bs = b[(b.chast == "butstrap") & (b.ispolnenie == ZAKR) & (b.strategiya == "S1")].iloc[0]
    assert (round(bs.p2_5, 2), round(bs.p97_5, 2), round(bs.dolya_gt0, 3)) == (-0.25, 1.07, 0.89)


# ---------- свод ----------
def test_svod_19_i_22(svody):
    v19 = pd.read_csv(svody / "SVOD_SEMEJSTV.csv").set_index("semejstvo")
    v22 = pd.read_csv(svody / "SVOD_SEMEJSTV_22.csv").set_index("semejstvo")
    assert (v19.loc["vse", "popytok"], v19.loc["vse", "otkryto"]) == (728, 44)
    assert (v22.loc["vse", "popytok"], v22.loc["vse", "otkryto"], v22.loc["vse", "variantov"]) == (800, 47, 400)
    assert v19.loc["vse", "znak_sovpal"] == 9 and v19.loc["vse", "znak_sovpal_prezh"] == 9      # знак на основном и прежнем ряде: 9 и 9 (не изменился)
    assert v19.loc["indeks", "vorota_id"] == "I06" and v19.loc["indeks", "vorota_S1"] == pytest.approx(0.3991330436)
    assert v19.loc["indeks", "vorota_prezh_S1"] == pytest.approx(0.397673497)
    for sem in ("impuls", "obem", "lozhnyj_proboj"):
        assert v22.loc[sem, "variantov"] == 4 and v22.loc[sem, "popytok"] == 8, sem
    assert v22.loc["cena", "variantov"] == 97                       # новые блоки в «собственную цену» не попали
    assert (v22.loc["razryv_otkr", "otkryto"], v22.loc["razryv_otkr", "vorota_id"]) == (3, "X11")    # открытия № 45–47
    assert "ibs" not in v22.index and "shirota" not in v22.index    # кругов 23+ в своде за 22 нет


def test_mutant_otkrytiya_45_47_teryayutsya(tmp_path, monkeypatch):
    monkeypatch.setattr(sv, "_novye_otkrytiya", lambda *a: pd.DataFrame())
    ishod = sv._na_osnovnom_ryade
    monkeypatch.setattr(sv, "_na_osnovnom_ryade", lambda kat, so: ishod(kat, so[so["variant"].isin(ps.Ryady(kat).t["variant"])].reset_index(drop=True)))   # мутант: только 44 из VOROTA_STAVKA.csv
    sv.postroit(PRAVILA, tmp_path, 22)
    v22 = pd.read_csv(tmp_path / "SVOD_SEMEJSTV_22.csv").set_index("semejstvo")
    with pytest.raises(AssertionError):
        assert v22.loc["vse", "otkryto"] == 47


@pytest.mark.parametrize("pole, sem", [("obem_z", "obem"), ("ibs", "ibs"), ("shirota", "shirota")])
def test_semejstvo_dop_i_novye_bloki(pole, sem):
    s = {"tf_signala": "1d", "vhod": {"baza": "cena"}}
    assert sv.semejstvo({"S1": {**s, "dop": {pole: {"okno": 20}}}, "S2": s}) == sem
    assert sv.semejstvo({"S1": s, "S2": {**s, "dop": {pole: {"okno": 20}}}}) == sem               # дополнительное условие только у S2
    assert sv.semejstvo({"S1": {**s, "dop": {"cena_z": {}}}, "S2": s}) == "cena"                  # прежнее `dop.cena_z` — без изменений
    for blok in ("impuls", "lozhnyj_proboj"):
        assert sv.semejstvo({"S1": {**s, blok: {}}, "S2": s}) == blok


def test_znak_po_osnovnomu_ryadu_a_ne_po_prezhnemu(tmp_path, monkeypatch):
    sintetika(tmp_path)
    stavka(tmp_path, [("a1", 0.25, 0.35, 0.2, 0.3), ("b1", 0.35, 0.55, -0.4, 0.5)])             # у b1 на основном ряде знак совпал, на прежнем нет
    sv.postroit(tmp_path, tmp_path)
    s = pd.read_csv(tmp_path / "SVOD_SEMEJSTV.csv").set_index("semejstvo").loc["vse"]
    assert (s.znak_sovpal, s.znak_sovpal_prezh) == (2, 1)
    assert "знак изменился у: b1: основной ряд 1, прежний 0" in (tmp_path / "SVOD_SEMEJSTV.md").read_text(encoding="utf-8")
    monkeypatch.setattr(ps, "sharpe_vorota", lambda r, v, b=False: (lambda x: (x[2], x[3], x[2], x[3]))(_staryj(r, v, b)))
    sv.postroit(tmp_path, tmp_path)
    s = pd.read_csv(tmp_path / "SVOD_SEMEJSTV.csv").set_index("semejstvo").loc["vse"]
    with pytest.raises(AssertionError):
        assert (s.znak_sovpal, s.znak_sovpal_prezh) == (2, 1)                                   # мутант: знак по прежнему ряду


def _staryj(ryady, vid, bez):
    r = ryady.t[ryady.t.variant == vid].iloc[0]
    return (r.S1_sharpe_izbytochnyj, r.S2_sharpe_izbytochnyj, r.S1_sharpe_izbytochnyj_prezhnyaya_stavka, r.S2_sharpe_izbytochnyj_prezhnyaya_stavka)


def test_rashozhdenie_prezhnih_chisel_s_failom_stavki_oshibka(tmp_path):
    sintetika(tmp_path)
    stavka(tmp_path, [("a1", 0.25, 0.35, 0.21, 0.3), ("b1", -0.35, 0.55, -0.4, 0.5)])           # прежнее a1 ≠ SVOD_OTKRYTIJ.csv (0,2)
    with pytest.raises(ValueError, match="прежний ряд VOROTA_STAVKA"):
        sv.postroit(tmp_path, tmp_path)


def test_otkrytie_bez_prezhnih_stolbcov_oshibka(tmp_path):
    t = tmp_path / "VOROTA_Q.csv"
    pd.DataFrame([("osnovnoj", ZAKR, 0.1, 0.2)], columns=["srez", "ispolnenie", "S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj"]).to_csv(t, index=False)
    stavka(tmp_path, [("a1", 0.25, 0.35, 0.2, 0.3)])
    with pytest.raises(ValueError, match="прежнего ряда"):
        ps.sharpe_vorota(ps.Ryady(tmp_path), "Q")


# ---------- общее ----------
def test_shirina_i_povtor_pobajtno(svody, paket_i06, tmp_path):
    for f in ("SVOD_SEMEJSTV.md", "SVOD_SEMEJSTV_22.md"):
        vnutri = False
        for s in (svody / f).read_text(encoding="utf-8").splitlines():
            if s.startswith("```"):
                vnutri = not vnutri
            elif vnutri:
                assert len(s) <= 60, s
    paket.postroit(PRAVILA, tmp_path, "I06")
    for n in (19, 22):
        sv.postroit(PRAVILA, tmp_path, n)
    for f in sorted(p.name for p in paket_i06.iterdir()) + [p.name for p in svody.iterdir()]:
        assert hashlib.sha256((tmp_path / f).read_bytes()).digest() == hashlib.sha256(((paket_i06 if (paket_i06 / f).exists() else svody) / f).read_bytes()).digest(), f
        assert (PRAVILA / f).read_bytes() == (tmp_path / f).read_bytes(), f                   # файлы каталога — выход этого кода


def test_novye_moduli_tolko_chtenie():
    for m in (ps, u26):
        t = Path(m.__file__).read_text(encoding="utf-8")
        assert "kontr/out" not in t and "dannye_tf" not in t and "vorota_ustoj" not in t
    assert pu.ZAKR == ZAKR
