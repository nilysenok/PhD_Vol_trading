"""Ц11д (круг 10, ДОП3 разделы 4, 5, 7 и ночная доля раздела 1): срез ряда за январь–февраль 2026, «без лучшего 1 % сделок» у S5 и S6,
условия карточки `stress`, замок «@» пересчёта-просмотра, ночная доля с дивидендом. Синтетика с известным ответом; в сеть и к барам не ходит.
Мутации — monkeypatch внутри теста: мутант обязан ронять проверку (`pytest.raises(AssertionError)`)."""
import csv
import inspect
import json
import sys
from math import ceil, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_pokazateli as PK  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_stress as ST  # noqa: E402
import c_variant as V  # noqa: E402
import c_vorota as VO  # noqa: E402
import c_vorota_sverka as SV  # noqa: E402
import luchshij_c as LC  # noqa: E402
import luchshij_c_tablicy as TB  # noqa: E402
import test_c_stress as S  # noqa: E402

TS = pd.Timestamp
BUM = ["A", "B", "C"]


def stavka_dnej(a="2021-11-01", b="2026-03-01", kr=0.16):
    return pd.Series(kr, index=pd.date_range(a, b))


def dni_2026(seed=3):
    """Будни 01.12.2025 … 03.02.2026 для 3 бумаг: между 30.12.2025 и 05.01.2026 — 6 календарных дней."""
    den = pd.bdate_range("2025-12-01", "2026-02-03").difference(pd.to_datetime(["2025-12-31", "2026-01-01", "2026-01-02"]))   # праздники биржи
    rng = np.random.default_rng(seed)
    d = pd.DataFrame([(t, x) for t in BUM for x in den], columns=["ticker", "den"])
    d["net"] = rng.normal(0.0004, 0.01, len(d))
    d["eksp"], d["vhody"] = rng.uniform(0.0, 1.0, len(d)), rng.integers(0, 2, len(d))
    d["oborot"], d["komissiya"] = 0.0, 0.0
    return d


def srez_ruchnoj(dni, kr, okno, a, b):
    """(sharpe, доходность %) среза [a, b] по формуле раздела 4: ряд окна построен ЗАРАНЕЕ целиком, cal — дни с прошлой даты окна."""
    d = dni[(dni["den"] >= TS(okno[0])) & (dni["den"] <= TS(okno[1]))]
    net = d.pivot_table(index="den", columns="ticker", values="net", aggfunc="sum").fillna(0.0)
    eks = d.pivot_table(index="den", columns="ticker", values="eksp", aggfunc="sum").fillna(0.0)
    daty = net.index
    cal = np.r_[1.0, np.diff(daty.values).astype("timedelta64[D]").astype(float)]
    st = kr.reindex(daty).to_numpy() / 365.0 * cal
    r = net.sum(axis=1).to_numpy() / 3
    total = r + (1 - np.minimum(1.0, eks.sum(axis=1).to_numpy() / 3)) * st
    m = (daty >= TS(a)) & (daty <= TS(b))
    L = ((TS(b) - TS(a)).days + 1) / 365.25
    exc = (total - st)[m]
    return exc.mean() * sqrt(m.sum() / L) / total[m].std(ddof=1), r[m].sum() * 100, m.sum()


# ---------- срез января–февраля 2026 (раздел 5) ----------

OKNO_V = (TS("2022-01-01"), TS("2026-02-03"))
A26, B26 = TS("2026-01-01"), TS("2026-02-03")


def proverit_srez():
    dni, kr = dni_2026(), stavka_dnej()
    rp = PK.ryad_portfelya(dni, kr, OKNO_V, BUM)
    assert rp.loc["2026-01-05", "cal"] == 6                                  # 30.12.2025 → 05.01.2026: шесть календарных дней
    s = PK.srez_goda(rp, A26, B26)
    sh, dh, n = srez_ruchnoj(dni, kr, OKNO_V, A26, B26)
    assert s["n_dnej"] == n and s["sharpe_ew"] == pytest.approx(sh, rel=1e-12) and s["dohodnost_pct"] == pytest.approx(dh, rel=1e-12)
    return rp, s


def test_srez_2026_cal_pervoj_daty_6_i_formula_razdela_4():
    rp, s = proverit_srez()
    mutant = PK.srez_goda(PK.ryad_portfelya(dni_2026(), stavka_dnej(), (A26, B26), BUM), A26, B26)    # ряд, начатый с 05.01.2026: cal = 1
    assert mutant["sharpe_ew"] != pytest.approx(s["sharpe_ew"], rel=1e-9)                              # способ (а) даёт другое число — потому и один способ


def test_srez_pustoj_nan_a_ne_nol():
    rp = PK.ryad_portfelya(dni_2026(), stavka_dnej(), OKNO_V, BUM)
    s = PK.srez_goda(rp, TS("2030-01-01"), TS("2030-12-31"))
    assert s["n_dnej"] == 0 and np.isnan(s["sharpe_ew"]) and np.isnan(s["dohodnost_pct"])


def test_mutaciya_cal_pervoj_daty_1_lovitsya(monkeypatch):
    proverit_srez()
    real = PK.ryad_portfelya

    def s_nachala_sreza(dni, stavka, okno, bumagi):          # мутант: ряд строится заново с начала среза (cal первой даты = 1)
        return real(dni, stavka, (max(TS(okno[0]), A26), okno[1]), bumagi)
    monkeypatch.setattr(PK, "ryad_portfelya", s_nachala_sreza)
    with pytest.raises(AssertionError):
        proverit_srez()


def test_tablicy_i_stress_berut_odin_srez():
    dni, kr = dni_2026(), stavka_dnej()
    god = TB.sharpe_po_godam(dni, kr, OKNO_V, BUM, (2026,))[0]
    sh, dh, n = srez_ruchnoj(dni, kr, OKNO_V, A26, B26)
    assert god["n_dnej"] == n and god["sharpe_ew"] == pytest.approx(sh, rel=1e-12) and god["dohodnost_pct"] == pytest.approx(dh, rel=1e-12)
    assert "sharpe_ew" in inspect.getsource(TB.sharpe_po_godam) and "srez_goda" in inspect.getsource(TB.sharpe_po_godam)
    assert "srez_goda" in inspect.getsource(ST.sharpe_po_godam) and "V26" not in inspect.getsource(LC._blok_md)   # второго способа нет


def test_okno_V26_ne_schitaetsya_stolbcy_ostayutsya():
    assert VO.OKNA_V == ("V", "V25") and SV.OKNA_V == ("V", "V25")
    assert "V26_sharpe_ew" in VO.KOLONKI and "V26_n_dnej" in VO.KOLONKI    # заголовок прежний: старые строки читаются


# ---------- «без лучшего 1 % сделок» у S5 и S6 (раздел 4) ----------

def dni_sdelki(n, seed=4):
    """Дни 2022 года для 3 бумаг и n сделок с входом в 2022 году (результаты 0,001 … 0,05, лучшая — одна; снята в день выхода)."""
    den = pd.bdate_range("2022-01-03", "2022-12-30")
    rng = np.random.default_rng(seed)
    d = pd.DataFrame([(t, x) for t in BUM for x in den], columns=["ticker", "den"])
    d["net"] = rng.normal(0.0006, 0.004, len(d))
    d["eksp"], d["vhody"], d["oborot"], d["komissiya"] = 0.3, 0, 0.0, 0.0
    rez = np.linspace(0.001, 0.05, n)
    ix = rng.permutation(n)
    vh = [den[5 + (i % 200)] for i in range(n)]
    s = pd.DataFrame({"ticker": [BUM[i % 3] for i in range(n)], "vhod": [x + pd.Timedelta(hours=11) for x in vh],
                      "vyhod": [x + pd.Timedelta(days=1, hours=-1) for x in vh], "rezultat": rez[ix]})
    return d, s


OKNO_2022 = {"R": (TS("2022-01-01"), TS("2022-12-31"))}


def test_ss_bez_1pct_i_dolya_u_s5_obshchij_put_dlya_obeih_strategij():
    d, s = dni_sdelki(100)
    kr = stavka_dnej("2021-11-01", "2023-01-31", 0.08)
    z = ST.stress_obshchee({"dni": d, "sdelki": s}, kr, BUM, OKNO_2022, PK)
    luch = s.sort_values("rezultat").iloc[-1]
    ozhid = d.copy()
    m = (ozhid["ticker"] == luch["ticker"]) & (ozhid["den"] == luch["vyhod"].normalize())
    assert m.sum() == 1
    ozhid.loc[m, "net"] -= luch["rezultat"]
    sh = S.sharpe_ruchnoj(d, kr, OKNO_2022["R"], 3)
    sh1 = S.sharpe_ruchnoj(ozhid, kr, OKNO_2022["R"], 3)
    assert z["sharpe_R"] == pytest.approx(sh, rel=1e-12) and z["ss_bez_1pct"] == pytest.approx(sh1, rel=1e-12)
    assert z["dolya_bez_1pct"] == pytest.approx(sh1 / sh, rel=1e-12) and z["ubrano_sdelok"] == 1 and z["sdelok_R"] == 100
    assert abs(sh1 - sh) > 1e-3                                              # контроль: снятие лучшей сделки Шарп меняет


def test_dolya_bez_1pct_nan_pri_sharpe_R_ne_polozhitelnom():
    d, s = dni_sdelki(100)
    d["net"] = -abs(d["net"]) - 0.001
    z = ST.stress_obshchee({"dni": d, "sdelki": s}, stavka_dnej("2021-11-01", "2023-01-31", 0.0), BUM, OKNO_2022, PK)
    assert z["sharpe_R"] < 0 and np.isnan(z["dolya_bez_1pct"])


def test_sdelok_R_ne_schitaet_sdelki_vne_okna_i_pustaya_lenta():
    d, s = dni_sdelki(40)
    s.loc[0, "vhod"] = TS("2020-05-05 11:00")
    z = ST.stress_obshchee({"dni": d, "sdelki": s}, stavka_dnej("2021-11-01", "2023-01-31"), BUM, OKNO_2022, PK)
    assert z["sdelok_R"] == 39 and z["ubrano_sdelok"] == 1
    z0 = ST.stress_obshchee({"dni": d, "sdelki": s.iloc[0:0]}, stavka_dnej("2021-11-01", "2023-01-31"), BUM, OKNO_2022, PK)
    assert z0["sdelok_R"] == 0 and z0["ubrano_sdelok"] == 0 and z0["dolya_bez_1pct"] == pytest.approx(1.0)


def proverit_odin_procent_140():
    d, s = dni_sdelki(140)
    v = TB.vklad_sdelok(s, d, stavka_dnej("2021-11-01", "2023-01-31"), OKNO_2022["R"], BUM)
    assert v["k1"] == 1 and ST.bez_luchshih_sdelok(d, s, OKNO_2022["R"])[1] == 1       # round(1,4) = 1; ceil(1,4) = 2


def test_vklad_sdelok_k1_po_odnomu_opredeleniyu_i_mutaciya_ceil(monkeypatch):
    proverit_odin_procent_140()
    real = ST.bez_luchshih_sdelok

    def s_ceil(dni, sdelki, okno, dolya=ST.DOLYA_SDELOK):     # мутант: k = ceil(0,01·N)
        n = len(ST.sdelki_v_okne(sdelki, okno))
        return real(dni, sdelki, okno, dolya=ceil(dolya * n) / n if n else dolya)[0], max(1, ceil(dolya * n))
    monkeypatch.setattr(ST, "bez_luchshih_sdelok", s_ceil)
    with pytest.raises(AssertionError):
        proverit_odin_procent_140()


# ---------- условия `stress` карточки (раздел 4) ----------

def proverit_granicu():
    z = {"dolya_bez_1pct": 0.7, "sdelok_R": 200, "sharpe_R": 1.0, "ss_bez_1pct": 0.7, "ubrano_sdelok": 1}
    assert ST.dopusk_stress(z, [["dolya_bez_1pct", ">=", 0.7], ["sdelok_R", ">=", 200]])[0] == 1
    assert ST.dopusk_stress(z, [["dolya_bez_1pct", ">", 0.7]])[0] == 0              # граница строго
    assert ST.dopusk_stress(z, [["sdelok_R", ">=", 200.5]])[0] == 0
    assert ST.dopusk_stress(dict(z, dolya_bez_1pct=float("nan")), [["dolya_bez_1pct", ">=", 0.0]])[0] == 0   # NaN — 0
    assert ST.dopusk_stress(dict(z, ss_bez_1pct=""), [["ss_bez_1pct", ">", -9]])[0] == 0
    assert "dolya_bez_1pct" in ST.dopusk_stress(dict(z, dolya_bez_1pct=0.69), [["dolya_bez_1pct", ">=", 0.7]])[1]


def test_stress_uslovie_na_granice():
    proverit_granicu()


def test_stress_neizvestnyj_stolbec_i_operaciya_otkaz():
    for plohoe in ([["nesushchestvuet", ">=", 1]], [["sdelok_R", "==", 1]], [["sdelok_R", ">="]], [["sdelok_R", ">=", "1"]]):
        with pytest.raises(ST.OtkazStress):
            ST.proverit_stress(plohoe)
    assert ST.proverit_stress([["sdelok_R", ">=", 1]]) == [["sdelok_R", ">=", 1]]


def test_mutaciya_porog_konstanta_lovitsya(monkeypatch):
    def proverka():
        assert ST.dopusk_stress({"dolya_bez_1pct": 0.8}, [["dolya_bez_1pct", ">=", 0.9]])[0] == 0
        assert ST.dopusk_stress({"dolya_bez_1pct": 0.8}, [["dolya_bez_1pct", ">=", 0.7]])[0] == 1
    proverka()
    real = ST.dopusk_stress
    monkeypatch.setattr(ST, "dopusk_stress", lambda z, usl: real(z, [[k, o, 0.7] for k, o, _ in usl]))   # мутант: порог зашит в коде
    with pytest.raises(AssertionError):
        proverka()


def kartochka_stress(papka_kart, varianty, stress=None, dopusk=()):
    Path(papka_kart).mkdir(exist_ok=True)
    k = {"v": 1, "kartochka": "T9", "krug": 10, "dopusk": [list(u) for u in dopusk], "varianty": [dict(nomer=n, opisanie=o) for n, o in varianty]}
    if stress is not None:
        k["stress"] = stress
    (Path(papka_kart) / "T9_varianty.json").write_text(json.dumps(k), encoding="utf-8")


def schet(tmp_path, stress, dopusk=()):
    papka, kart = tmp_path / "cel", tmp_path / "kart"
    a, b = S.op6(0.5), S.op6(0.6)
    S.v_reestr(papka, a, 1)
    S.v_reestr(papka, b, 2, r=0.9)                          # R ≤ 1,0 — Д-018 такую не пускает; карточка `stress` решает пул своим `dopusk`
    kartochka_stress(kart, [(1, a), (2, b)], stress, dopusk)
    dannye, dvizhok, _ = S.zagotovki(tmp_path)
    return ST.vyschitat("T9", papka, kart, dannye=dannye, dvizhok=dvizhok, pokaz=PK), ST.vyschitat


def test_karta_bez_stress_pravilo_d9_novye_stolbcy_pusty(tmp_path):
    stroki, _ = schet(tmp_path, None)
    assert [s["nomer"] for s in stroki] == [1]               # пул — Д-018 п. 1: строка с R = 0,9 не вошла
    z = stroki[0]
    assert z["dolya_bez_1pct"] == "" and z["sdelok_R"] == "" and z["dopushchen_d9"] == ST.dopusk_s6(z)[0]


def test_karta_so_stress_poroga_beret_iz_karty_a_pul_po_dopusku_karty(tmp_path):
    mnogo, _ = schet(tmp_path, [["sdelok_R", ">=", 1]], dopusk=[["R_sharpe_ew", ">", 0.5]])
    assert [s["nomer"] for s in mnogo] == [1, 2] and all(s["dopushchen_d9"] == 1 and s["prichina"] == "" for s in mnogo)
    z = mnogo[0]
    assert z["sdelok_R"] == 200 and z["ubrano_sdelok"] == 2 and z["ss_bez_1pct"] == pytest.approx(z["dolya_bez_1pct"] * z["sharpe_R"], rel=1e-12)
    stroga, _ = schet(tmp_path, [["sdelok_R", ">=", 201]], dopusk=[["R_sharpe_ew", ">", 0.5]])        # тот же счёт, другой порог карточки
    assert all(s["dopushchen_d9"] == 0 and "sdelok_R" in s["prichina"] for s in stroga)
    chitaemye = ST._v_csv(z)
    assert chitaemye["sdelok_R"] == "200" and chitaemye["dolya_bez_1pct"] != ""


def test_karta_so_stress_neizvestnyj_stolbec_otkaz_do_scheta(tmp_path):
    with pytest.raises(ST.OtkazStress):
        schet(tmp_path, [["sharpe_R_x", ">=", 1]])


def test_dopusk_zapisyvaetsya_i_sverka_ishchet_novye_stolbcy(tmp_path):
    stroki, _ = schet(tmp_path, [["sdelok_R", ">=", 1]], dopusk=[["R_sharpe_ew", ">", 0.5]])
    put = ST.put_dopuska("T9", tmp_path / "cel")
    ST.zapisat(stroki, put)
    assert ST.sverit(stroki, put) == [] and {"sharpe_R", "dolya_bez_1pct", "sdelok_R", "dopushchen_d9"} <= set(RE.chitat_csv(put)[0])
    isporcheno = [dict(s, dolya_bez_1pct=s["dolya_bez_1pct"] + 0.01) if i == 0 else s for i, s in enumerate(stroki)]
    assert any("dolya_bez_1pct" in p for p in ST.sverit(isporcheno, put))


# ---------- ночная доля с дивидендом (раздел 1) ----------

def nochnye(poz, div_idx, div):
    r, b, _ = S.rynok_nochi()
    b = b.copy()
    b["div"] = 0.0
    b.loc[div_idx, "div"] = div
    r["bary"]["A"] = r["bary"]["A"].assign(div=b["div"].to_numpy())
    pozicii = pd.DataFrame({"ticker": "A", "vremya": b["vremya"].to_numpy(), "poz": np.asarray(poz, float)})
    return PK.nochnoj_razryv(r, pozicii)["n"].tolist()


POZ_DLINNAYA = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]


def proverit_div_dlinnaya_i_korotkaya():
    gap = S.GAP[1:]
    dlin = nochnye(POZ_DLINNAYA, 6, 0.02)                          # бар 6 — первый бар дня 4 (отсечка)
    assert dlin == pytest.approx([g + (0.87 * 0.02 if i == 2 else 0.0) for i, g in enumerate(gap)])
    kor = nochnye([-p for p in POZ_DLINNAYA], 6, 0.02)
    assert kor == pytest.approx([-(g + (1.0 * 0.02 if i == 2 else 0.0)) for i, g in enumerate(gap)])    # короткая платит полный дивиденд
    assert nochnye(POZ_DLINNAYA, 6, 0.0) == pytest.approx(gap)    # без дивиденда — прежний n


def test_nochnoj_razryv_s_dividendom_k_087_dlinnaya_k_1_korotkaya():
    proverit_div_dlinnaya_i_korotkaya()


def test_nochnoj_razryv_poz_t_minus_1_poluchaet_dividend():
    """Позиция 0 на баре отсечки (выход по открытию) — получатель позиция бара t−1: n считается по ней (poz[t] дал бы 0)."""
    poz = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    poz[6] = 0
    assert nochnye(poz, 6, 0.02)[2] == pytest.approx(S.GAP[3] + 0.87 * 0.02)
    poz2 = list(POZ_DLINNAYA)
    poz2[5] = 0                                                    # на закрытии дня до отсечки позиции нет — дивиденда нет
    assert nochnye(poz2, 6, 0.02)[2] == pytest.approx(0.0)


def test_mutaciya_nalog_1_u_dlinnoj_lovitsya(monkeypatch):
    proverit_div_dlinnaya_i_korotkaya()
    monkeypatch.setattr(PK, "K_DIV_DLINNAYA", 1.0)
    with pytest.raises(AssertionError):
        proverit_div_dlinnaya_i_korotkaya()


def test_mutaciya_nochnaya_dolya_bez_dividenda_lovitsya(monkeypatch):
    proverit_div_dlinnaya_i_korotkaya()
    monkeypatch.setattr(PK, "K_DIV_DLINNAYA", 0.0)
    monkeypatch.setattr(PK, "K_DIV_KOROTKAYA", 0.0)
    with pytest.raises(AssertionError):
        proverit_div_dlinnaya_i_korotkaya()


# ---------- замок «@» (раздел 7) ----------

KOL_Z = ["v", "vremya", "nomer", "strategiya", "hash"]


def pisat_csv(put, kol, stroki):
    with open(put, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, kol, lineterminator="\n")
        w.writeheader()
        w.writerows(stroki)


def zamok_s_at(tmp_path):
    pisat_csv(tmp_path / "vorota_zamok.csv", KOL_Z, [{"v": 1, "vremya": "x", "nomer": 7, "strategiya": "S5", "hash": "abcd1234abcd1234@0a1b2c3d"}])


def proverit_zamok_at(tmp_path):
    zamok_s_at(tmp_path)
    plohie = VO.sverit_vorota(tmp_path)
    assert any("peresch.csv" in p and "@0a1b2c3d" in p for p in plohie)             # замок без строки peresch.csv — красный
    pisat_csv(tmp_path / "peresch.csv", VO.KOLONKI_PERESCH, [{"strategiya": "S5", "hash": "abcd1234abcd1234@0a1b2c3d", "nomer": 7}])
    assert VO.sverit_vorota(tmp_path) == [] and SV.zamki_peresch(tmp_path)[0] == []   # закрыт строкой peresch.csv


def test_zamok_s_at_zakryt_stroko_peresch(tmp_path):
    proverit_zamok_at(tmp_path)


def test_peresch_ne_zakryvaet_chuzhoj_zamok_i_stroka_bez_zamka_krasnaya(tmp_path):
    zamok_s_at(tmp_path)
    pisat_csv(tmp_path / "peresch.csv", VO.KOLONKI_PERESCH, [{"strategiya": "S6", "hash": "abcd1234abcd1234@0a1b2c3d", "nomer": 7}])   # другая стратегия
    plohie = VO.sverit_vorota(tmp_path)
    assert any("пересчёт упал" in p for p in plohie) and any("без строки замка" in p for p in plohie)


def test_zamok_bez_at_po_prezhnemu_trebuet_rezultata(tmp_path):
    pisat_csv(tmp_path / "vorota_zamok.csv", KOL_Z, [{"v": 1, "vremya": "x", "nomer": 7, "strategiya": "S5", "hash": "abcd1234abcd1234"}])
    pisat_csv(tmp_path / "peresch.csv", VO.KOLONKI_PERESCH, [{"strategiya": "S5", "hash": "abcd1234abcd1234", "nomer": 7}])    # peresch не закрывает базу
    assert any("замок без результата" in p for p in VO.sverit_vorota(tmp_path))


def test_mutaciya_zamok_at_ne_zakryvaetsya_lovitsya(monkeypatch, tmp_path):
    (tmp_path / "ok").mkdir()
    (tmp_path / "mut").mkdir()
    proverit_zamok_at(tmp_path / "ok")
    monkeypatch.setattr(SV, "zamki_peresch", lambda papka=SV.CEL: ([], set()))     # мутант: «@» никто не проверяет
    with pytest.raises(AssertionError):
        proverit_zamok_at(tmp_path / "mut")
