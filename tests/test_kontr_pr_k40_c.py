"""K40c: Д1 — корреляция пары по торговому ряду (как столбец `korrelyaciya` в `KRUG_*.csv`), мутант «полный ряд»; Д2 — счёт сдвигов по S1 и S2; Д3 — `vorota_ustoj._schetchik`
(граница чтения, ряды только `vorota`), мутант «граница вперёд»; `ves` в `para_smesh` и `para_smesh_vorota`. Только синтетика и выпущенные карточки."""
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kontr_pr_k40 import KAL, PRAVILA, SLED, ZAKR, katalog_par, rez_sint, stavka0, znach
from moex_volatility.kontr import metriki
from moex_volatility.kontr.pravila import dividendy, krug, paket_ustoj2226 as u26, para_smesh as pm, para_smesh_vorota as pv, pokazateli, pokazateli_schet as ps, variant
from moex_volatility.kontr.pravila import vorota_ustoj as vu


# ---------- Д1: ряд корреляции ----------
def stavka_obshchaya(daty):
    """Общая для двух портфелей ставка по календарю дат (не по номеру дня): её разброс сравним с разбросом торгового ряда."""
    return 3e-4 + 5e-4 * np.sin(np.asarray(daty.dayofyear) / 5.0), np.zeros(len(daty))


def _rs(seed, dni):
    rng = np.random.default_rng(seed)
    T = len(dni)
    ry = {t: {"dni": dni, "net": rng.normal(0.0005, 0.0015, T), "q": np.full(T, 0.5), "poz": np.full(T, 0.5)} for t in variant.BUMAGI}
    let = pokazateli.let_perioda(*KAL)
    port, met = pokazateli.portfel_ryadov(ry, tuple(variant.BUMAGI), stavka_obshchaya, let)
    return ps.RezStr(port, met, pokazateli.shest(port, met, let), np.zeros((60, 4)), {}, tuple(variant.BUMAGI), ry), let


def korr_dvizhka(rs1, rs2):
    """Столбец `korrelyaciya` в `KRUG_*.csv` — формула движка (`pokazateli_schet.schitat_variant`): trading_ret по объединению дат, нет дня — ноль."""
    u = rs1.port.index.union(rs2.port.index)
    return metriki.korrelyaciya(rs1.port["trading_ret"].reindex(u, fill_value=0.0).values, rs2.port["trading_ret"].reindex(u, fill_value=0.0).values)


def rez_stavka(seed1=1, seed2=2):
    """{e: Rezultат} со ставкой и разными датами S1 (80 дней) и S2 (70 дней: даты S2 — начало ряда S1): объединение дат, нет дня — ноль."""
    d1 = pd.bdate_range("2022-01-03", periods=80).values.astype("datetime64[D]")
    out = {}
    for e in (0, 1):
        r1, let = _rs(seed1 + 100 * e, d1)
        r2, _ = _rs(seed2 + 100 * e, d1[:70])
        out[e] = ps.Rezultat(e, "синтетика", r1, r2, korr_dvizhka(r1, r2), {}, "kalendarnaya", KAL, let)
    return out


def proverit_korr_pary():
    rez = rez_stavka()
    for e, isp in ((0, ZAKR), (1, SLED)):
        row = pm.razrabotka(rez, rez, (isp, isp))                       # пара из одного варианта: S1 и S2 одного расчёта
        assert row["korrelyaciya"] == pytest.approx(rez[e].korr, abs=1e-12)           # = столбец `korrelyaciya` строки круга
        port1, port2 = rez[e].S1.port, rez[e].S2.port
        assert abs(port1["trading_ret"].corr(port2["total_ret"])) < 1.0                # справочно: ряды разные
        assert row["korrelyaciya_polnyj"] != pytest.approx(rez[e].korr, abs=0.02)     # полный ряд со ставкой — другое число (тест чувствителен к подмене ряда)
    return rez


def test_d1_para_odnogo_varianta_ravna_stolbcu_korrelyaciya():
    rez = proverit_korr_pary()
    x, y = rez[1].S1.port, rez[1].S2.port
    u = x.index.union(y.index)
    pol = metriki.korrelyaciya(x["total_ret"].reindex(u, fill_value=0.0).values, y["total_ret"].reindex(u, fill_value=0.0).values)
    assert pm.razrabotka(rez, rez, (SLED, SLED))["korrelyaciya_polnyj"] == pytest.approx(pol, abs=1e-12) and len(u) == 80


def test_mutant_korrelyaciya_polnyj_ryad(monkeypatch):
    monkeypatch.setattr(pm, "RYAD", "total_ret")                        # мутант: корреляция по полному ряду со ставкой
    with pytest.raises(AssertionError):
        proverit_korr_pary()


def test_d1_vorota_para_po_torgovomu_ryadu(monkeypatch):
    rez = rez_stavka()
    isp = {"po_karte": (SLED, ZAKR), "oba_sled": (SLED, SLED)}

    def proverit():
        for r in pv.korrelyacii(rez, rez, isp):
            e1, e2 = (1 if r["isp_S1"] == SLED else 0), (1 if r["isp_S2"] == SLED else 0)
            assert r["korrelyaciya"] == pytest.approx(korr_dvizhka(rez[e1].S1, rez[e2].S2), abs=1e-12) and r["dnej"] == 80
            assert r["korrelyaciya_polnyj"] != pytest.approx(r["korrelyaciya"], abs=0.02)
    proverit()
    monkeypatch.setattr(pm, "RYAD", "total_ret")
    with pytest.raises(AssertionError):
        proverit()


def test_d1_vtoraya_stroka_v_tablice_i_csv(tmp_path):
    (tmp_path / "in").mkdir()
    zn = {(s, e): (znach(0.9, 1.5, 3.3, 71.8), znach(0.8, 1.6, 3.9, 70.0)) for s in ("osnovnoj", "2022_2025") for e in (ZAKR, SLED)}
    kat = katalog_par(tmp_path / "in", {"A": ("10m", zn), "B": ("1d", zn)})
    rez = rez_stavka()
    pm.postroit(kat, tmp_path / "out", "A", "B", lambda isp: pm.razrabotka(rez, rez, isp))
    md = (tmp_path / "out" / "PARA_A_B.md").read_text(encoding="utf-8")
    vnutri = [s for s in md.splitlines() if s.startswith("по полному ряду (со ставкой)")]
    assert len(vnutri) == 6 and all(len(s) <= 60 for s in vnutri)                     # 2 режима × 3 периода; в блоках кода
    assert "общий календарь ставки" in md and "trading_ret" in md
    t = pd.read_csv(tmp_path / "out" / "PARA_A_B.csv")
    assert {"korrelyaciya", "korrelyaciya_polnyj"} <= set(t.columns)
    r = t[(t.period == "razrabotka") & (t.rezhim == "po_karte")].iloc[0]
    assert r["korrelyaciya"] == pytest.approx(korr_dvizhka(rez[1].S1, rez[0].S2), abs=1e-9)


# ---------- Д2: сдвиги по S1 и S2 на следующем баре ----------
def _sdvigi_csv(s1_s2_porog_menyaet=False):
    cols = ["sdvig", "parametr", "ispolnenie", "sharpe_izbytochnyj_S1", "sdelok_S1", "sharpe_izbytochnyj_S2", "sdelok_S2"]
    s1_porog = 0.7 if s1_s2_porog_menyaet else 0.9
    rows = [("baza", None, SLED, 0.9, 100, 0.8, 80), ("maks_sig=3", "maks_sig", SLED, 0.6, 90, 0.4, 70), ("cel=0.25", "cel", SLED, 0.4, 100, 0.3, 80),
            ("porog@S2=3", "porog@S2", SLED, s1_porog, 100, 0.9, 120), ("porog@S2=5", "porog@S2", SLED, 0.9, 100, -0.1, 40),
            ("maks_sig=3", "maks_sig", ZAKR, 0.9, 100, 0.8, 80)]
    return pd.DataFrame(rows, columns=cols)


def test_d2_sdvigi_sled_chisla_bez_slova_vypolneno():
    D = SimpleNamespace(vid="X", csv=lambda n: _sdvigi_csv())
    st, fraza, rows = u26.sdvigi_sled(D)
    assert "меняющим S1 (2): знак Шарпа S1 сохраняют 2 из 2, условие (б) (Шарп > 0,5, сделок ≥ 50) — 1 из 2" in fraza
    assert "Сдвиги порога S2 (2) S1 не меняют" in fraza and "знак сохраняют 3 из 4, (б) — 1 из 4" in fraza
    assert "выполнено" not in fraza and "(д)" not in fraza and len(rows) == 5 and sum(r["menyaet_S1"] for r in rows) == 3        # база и два сдвига S1
    assert all(len(s) <= 60 for s in st)


def test_d2_sdvig_s2_izmenivshij_s1_otkaz():
    D = SimpleNamespace(vid="X", csv=lambda n: _sdvigi_csv(True))
    with pytest.raises(ValueError, match="изменил S1"):
        u26.sdvigi_sled(D)


def test_d2_paket_ac01_fajl_bez_slova_vypolneno():
    md = (PRAVILA / "PAKET_AC01.md").read_text(encoding="utf-8")
    assert "(д) выполнено" not in md and "(д) «не менее половины»" not in md
    assert "По сдвигам, меняющим S1 (6)" in md and "Сдвиги порога S2 (2) S1 не меняют" in md


# ---------- Д3: граница чтения `vorota_ustoj._schetchik` ----------
DIV = ("ticker,last_cum_date,record_date,godna_korr,dps_v_cenah\nT,2026-02-02,2026-02-04,1,1.5\nT,2026-02-03,2026-02-05,1,2.5\nT,2026-02-10,2026-02-12,1,3.5\n")


def proverit_schetchik(tmp_path, monkeypatch):
    csv = tmp_path / "dividendy.csv"
    csv.write_text(DIV, encoding="utf-8")
    monkeypatch.setattr(dividendy, "CSV", csv)
    chteniya, zahvat = [], {}
    ist0 = SimpleNamespace(zagruzit=lambda tf, per: chteniya.append(("bary", tf, per)), zagruzit_indeks=lambda tf, per: chteniya.append(("indeks", tf, per)) or "indeks")
    monkeypatch.setattr(vu.ps, "schitat_variant", lambda ist, v, per, st, **kw: zahvat.update(ist=ist, v=v, per=per, kw=kw) or "ok")
    schitat, stavka_fn = vu._schetchik(ist0, stavka0, None)
    assert schitat("V") == "ok" and stavka_fn is stavka0 and zahvat["per"] is ps.VOROTA and zahvat["kw"] == {"shkala": "kalendarnaya"}
    ist = zahvat["ist"]
    assert ist._zi("1d") == "indeks" and chteniya == [("indeks", "1d", "vorota")]                  # ряды — только период ворот, не разработка
    sob = ist.sobytiya("T")
    assert [(str(d), x) for d, x in sob] == [("2026-02-02", 1.5)]              # отсечки позже 02.02 (граница ворот 03.02, строго раньше) не прочитаны: 1 строка из 3


def test_schetchik_granica_chteniya(tmp_path, monkeypatch):
    proverit_schetchik(tmp_path, monkeypatch)


def test_mutant_granica_chteniya_vpered(tmp_path, monkeypatch):
    monkeypatch.setattr(vu.d, "VOROTA_KONEC", vu.d.VOROTA_KONEC + pd.Timedelta(days=10))       # мутант: граница чтения сдвинута вперёд
    with pytest.raises(AssertionError):
        proverit_schetchik(tmp_path, monkeypatch)


# ---------- `ves` в паре ----------
def test_ves_para_smesh_razrabotka_cherez_dvizhok(monkeypatch):
    videno = {}

    def spy(ist, v, per, stavka_fn, **kw):
        videno[v.id] = v
        return rez_sint()
    monkeypatch.setattr(krug, "istochnik_razrabotki", lambda: "ist")
    monkeypatch.setattr(pm.ps, "schitat_variant", spy)
    pm.razrabotka_real(PRAVILA, "AD06", "I06")((SLED, ZAKR))
    assert set(videno) == {"AD06", "I06"} and videno["AD06"].S1.ves.mnozhitel == 2.0 and videno["AD06"].S2.ves.mnozhitel == 2.0
    assert videno["I06"].S2.ves is None and all(v.dividendy for v in videno.values())
    assert pm.ispolneniya(PRAVILA, "AD06", "I06")["po_karte"] == (SLED, ZAKR)


def test_ves_para_smesh_vorota_karta_s_vesom_do_schetchika(tmp_path):
    from test_kontr_pr_k40_vorota_para import kuhnya
    k = kuhnya(tmp_path)
    kart = json.loads((PRAVILA / "varianty" / "AD06.json").read_text(encoding="utf-8"))
    kart["id"] = "A"
    (k["varianty_dir"] / "A.json").write_text(json.dumps(kart), encoding="utf-8")
    videno = []

    def schitat(v):
        videno.append((v.id, v.S1.ves, v.dividendy))
        return rez_sint(seed1=ord(v.id) + 1, seed2=ord(v.id) + 7, start="2025-11-03", T=70)
    pv.zapusk("A", "B", k["out"], istochnik=k["istochnik"], varianty_dir=k["varianty_dir"], doc=k["doc"], reestr=k["reestr"], prosmotry=k["prosmotry"], schitat=schitat, stavka_fn=stavka0)
    assert videno[0][0] == "A" and videno[0][1].mnozhitel == 2.0 and videno[1][1] is None and all(x[2] for x in videno)
    assert dataclasses.is_dataclass(videno[0][1])
