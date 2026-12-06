"""Ц7а, п. 5 листа (Д-019, правила круга 9, п. 3; ревизор Ц9к: Ч1, Ч3, Ч4, Д2): таблица владельца — N в DSR, строки по лучшей паре (ряд диссертации,
без 24.02–31.03.2022, без лучшего дня, по разбросу стратегии), «PSR ≥ 0,95: k из m», просмотры проверки, пометка «после просмотра», блок круга 8.
Известные ответы считает сам тест (numpy), а не код проекта; ширина каждой строки ≤ 60."""
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c as C  # noqa: E402
import c_otchet as OT  # noqa: E402
import c_otchet_dop as DOP  # noqa: E402
import c_pokazateli as REAL_POK  # noqa: E402
import c_vorota as VO  # noqa: E402
import test_c_otchet as TO  # noqa: E402
import test_c_progon as P  # noqa: E402
import test_c_vorota as TV  # noqa: E402

TS = pd.Timestamp
L_V = ((TS("2026-02-03") - TS("2022-01-01")).days + 1) / 365.25


def pary(sharpe_r=0.8, sharpe_r2=0.2):
    """Реестр: S5 № 1 (Шарп sharpe_r2, плохой), № 2 (sharpe_r, лучший), S6 № 3; открытия — № 2 (S5) и № 3 (S6)."""
    reestr = [TO.reestr_stroka(1, "S5", "a" * 16, TO.pok(sharpe_r2, 1.8, -1.9, 57.8)), TO.reestr_stroka(2, "S5", "b" * 16, TO.pok(sharpe_r, 1.8, -1.9, 57.8)),
              TO.reestr_stroka(3, "S6", "c" * 16, TO.S6R)]
    vorota = [TO.vorota_stroka(2, 1, "S5", "b" * 16, TO.pok(0.5, 1.8, -1.9, 57.8, n=1000)), TO.vorota_stroka(3, 2, "S6", "c" * 16, TO.S6V)]
    return reestr, vorota


def lines(t):
    return t.split("\n")


def tekushchij(reestr, sha="sha-1"):
    """Строки реестра пересчитаны текущим кодом (`P.Dannye().sha_koda()`): без этого отчёт с открытием отбора (№ > 8) отказывает (ДОП3 раздел 6)."""
    for r in reestr:
        r["sha_koda"] = sha
    return reestr


# ---------- N в DSR ----------

def dsr_razr(sharpe, N, sharpe_drugoj=0.2):
    sd = [x / math.sqrt(1800 / TO.L_R) for x in (sharpe_drugoj, sharpe)]
    return REAL_POK.dsr(sharpe / math.sqrt(1800 / TO.L_R), 1800, 0.0, 3.0, N, statistics.variance(sd))


def test_dsr_razr_n_s_prosmotrami_tolko_svoej_strategii():
    """N = хэши (2) + прежние (62) + просмотры разработки СВОЕЙ стратегии; `prochie` (проверка, устойчивость) не входят; DSR падает с ростом N."""
    reestr, vorota = pary()
    bez = lines(TO.tablica(reestr, vorota))
    s = lines(TO.tablica(reestr, vorota, prosmotry={"S5": 145, "S6": 261, "prochie": 999}))
    assert "N DSR разр.: S5 64; S6 75" in bez and "N DSR разр.: S5 209; S6 336" in s
    assert f"DSR разр.: S5 {OT._s(dsr_razr(0.8, 64))}; S6 —" in bez and f"DSR разр.: S5 {OT._s(dsr_razr(0.8, 209))}; S6 —" in s
    assert OT._s(dsr_razr(0.8, 64)) != OT._s(dsr_razr(0.8, 209))
    s2 = lines(TO.tablica(reestr, vorota, prosmotry={"S5": 0, "S6": 500, "prochie": 0}))
    assert "N DSR разр.: S5 64; S6 575" in s2 and f"DSR разр.: S5 {OT._s(dsr_razr(0.8, 64))}; S6 —" in s2     # просмотры S6 на S5 не влияют


def dsr_prov(N, sharpe_a=0.5, sharpe_b=0.2):
    sd = [x / math.sqrt(1000 / L_V) for x in (sharpe_a, sharpe_b)]
    return REAL_POK.dsr(sharpe_a / math.sqrt(1000 / L_V), 1000, 0.0, 3.0, N, statistics.variance(sd))


def dve_otkrytyh_s5():
    reestr, vorota = pary()
    vorota.append(TO.vorota_stroka(1, 3, "S5", "a" * 16, TO.pok(0.2, 1.8, -1.9, 57.8, n=1000)))
    return reestr, vorota


def test_dsr_prov_n_otkrytiya_plyus_ustoj_i_vtoraya_stroka_pri_n_vseh_popytok():
    reestr, vorota = dve_otkrytyh_s5()
    t0 = lines(TO.tablica(reestr, vorota, prosmotry={"S5": 145, "S6": 261, "prochie": 0}))
    s6 = OT._s(REAL_POK.dsr(1.03 / math.sqrt(1000 / L_V), 1000, 0.0, 3.0, 1, 0.0))
    assert "N DSR пров.: S5 2; S6 1" in t0 and f"DSR пров.: S5 {OT._s(dsr_prov(2))}; S6 {s6}" in t0     # S6: одно открытие, N = 1 → DSR определён
    t = lines(TO.tablica(reestr, vorota, prosmotry={"S5": 145, "S6": 261, "prochie": 0}, ustoj={"S5": 10, "S6": 0}))
    assert "N DSR пров.: S5 12; S6 1" in t and f"DSR пров.: S5 {OT._s(dsr_prov(12))}; S6" in "\n".join(t)
    assert "N всех попыток: S5 211; S6 337" in t                                                         # 2 + 62 + 145 + 2 открытия; 1 + 74 + 261 + 1
    assert f"DSR пров. при N всех попыток: S5 {OT._s(dsr_prov(211))}; S6 —" in t
    assert OT._s(dsr_prov(2)) != OT._s(dsr_prov(211))


def test_dsr_prov_odno_otkrytie_pri_bolshom_n_ne_opredelen():
    """Дисперсия по одному открытию не определена: при N > 1 DSR — «—», а не PSR с нулевым порогом."""
    reestr, vorota = pary()
    t = lines(TO.tablica(reestr, vorota, ustoj={"S5": 10, "S6": 0}))
    assert "N DSR пров.: S5 11; S6 1" in t and "DSR пров.: S5 —; S6 " + OT._s(
        REAL_POK.dsr(1.03 / math.sqrt(1000 / L_V), 1000, 0.0, 3.0, 1, 0.0)) in t


# ---------- строки по лучшей паре: известные ответы ----------

def dni_sint():
    """Две бумаги, будни 03.01–30.06.2022; лучший день по `r` — 10.05 (вне перерыва); границы перерыва 24.02 и 31.03 — особые значения."""
    dni = pd.bdate_range("2022-01-03", "2022-06-30")
    rng = np.random.default_rng(7)
    a, b = rng.normal(0.0005, 0.004, len(dni)), rng.normal(0.0003, 0.003, len(dni))
    for den, dx in (("2022-05-10", 0.09), ("2022-02-23", 0.02), ("2022-02-24", 0.05), ("2022-03-31", -0.04), ("2022-04-01", 0.03), ("2022-03-10", 0.06)):
        a[dni.get_loc(TS(den))] += dx
    d = pd.concat([pd.DataFrame({"ticker": t, "den": dni, "net": x, "eksp": 0.5, "vhody": 0, "oborot": 0.1, "komissiya": 0.0}) for t, x in (("A", a), ("B", b))])
    return d, dni, (a + b) / 2


def sharpe_po_maske(r, vyb):
    n = int(vyb.sum())
    return float(r[vyb].mean() * math.sqrt(n / L_V) / r[vyb].std(ddof=1))


def test_chuvstvitelnost_izvestnyj_otvet_granicy_perioda_i_luchshij_den():
    d, dni, r = dni_sint()
    nol = pd.Series(0.0, index=pd.date_range("2022-01-01", "2026-02-03"))
    x = DOP.chuvstvitelnost(d, nol, P.OKNA["V"], ["A", "B"])
    perioda = (dni >= TS("2022-02-24")) & (dni <= TS("2022-03-31"))                                    # обе границы включены
    assert x["luchshij_den"] == TS("2022-05-10")
    assert x["bez_perioda"] == pytest.approx(sharpe_po_maske(r, ~perioda), abs=1e-9)
    assert x["bez_dnya"] == pytest.approx(sharpe_po_maske(r, dni != TS("2022-05-10")), abs=1e-9)
    assert x["bez_perioda"] != pytest.approx(sharpe_po_maske(r, ~((dni > TS("2022-02-24")) & (dni < TS("2022-03-31")))), abs=1e-6)  # границы — не мутация
    assert x["bez_dnya"] != pytest.approx(sharpe_po_maske(r, np.ones(len(dni), bool)), abs=1e-3)       # день реально убран
    ish = REAL_POK.pokazateli(d, nol, P.OKNA["V"], ["A", "B"])["sharpe_ew"]
    assert DOP.sharpe_bez_dnej(REAL_POK.ryad_portfelya(d, nol, P.OKNA["V"], ["A", "B"]), L_V) == pytest.approx(ish, abs=1e-9)   # без исключений — как в печати


def test_po_razbrosu_std_po_rezultatu_bez_stavki():
    d, dni, r = dni_sint()
    e = (np.arange(len(dni)) % 2 == 0).astype(float)                                                    # экспозиция 1 и 0 через день: e меняется
    d = d.assign(eksp=np.tile(e, 2))
    st = pd.Series(0.50, index=pd.date_range("2022-01-01", "2026-02-03"))
    cal = np.ones(len(dni))
    cal[1:] = np.diff(dni.to_numpy()).astype("timedelta64[D]").astype(float)
    exc = r - e * 0.50 / 365.0 * cal                                                                    # избыток = r − e·ставка·дни
    ozh = float(exc.mean() * math.sqrt(len(dni) / L_V) / r.std(ddof=1))
    x = DOP.chuvstvitelnost(d, st, P.OKNA["V"], ["A", "B"])
    assert x["po_razbrosu"] == pytest.approx(ozh, abs=1e-9)
    assert x["po_razbrosu"] != pytest.approx(REAL_POK.pokazateli(d, st, P.OKNA["V"], ["A", "B"])["sharpe_ew"], abs=1e-3)   # знаменатель другой


def test_stroki_tablicy_chuvstvitelnosti_i_ryad_dissertacii():
    reestr, vorota = pary()
    d, dni, r = dni_sint()
    nol = pd.Series(0.0, index=pd.date_range("2022-01-01", "2026-02-03"))
    vorota[0]["V_sharpe_ew_ryad_dissertacii"] = "0.317000"
    t = lines(TO.tablica(reestr, vorota, chitat_dni=lambda n: (d, nol)))
    perioda = (dni >= TS("2022-02-24")) & (dni <= TS("2022-03-31"))
    a, b = OT._s(sharpe_po_maske(r, ~perioda)), OT._s(sharpe_po_maske(r, dni != TS("2022-05-10")))
    assert f"Шарп пров. при ряде диссертации: S5 0,32; S6 —" in t                                     # у S6 столбца нет — тире
    assert f"Шарп пров. без 24.02–31.03.2022: S5 {a}; S6 {a}" in t and f"Шарп пров. без лучшего дня: S5 {b}; S6 {b}" in t
    assert any(s.startswith("Шарп пров. по разбросу стратегии: S5 ") for s in t)
    bez = lines(TO.tablica(reestr, vorota))                                                              # дней нет — тире, не падает
    assert "Шарп пров. без 24.02–31.03.2022: S5 —; S6 —" in bez and "Шарп пров. без лучшего дня: S5 —; S6 —" in bez


# ---------- PSR, медиана, просмотры, пометка, круг 8 ----------

def test_psr_k_iz_m_i_mediana_otnosheniya():
    """Три открытия S5: Шарп 2,0 (PSR ≈ 1 — проходит), 0,3 (PSR 0,73 — нет), −2,0 (знак — нет): «1 из 3». Медиана V/R — по открытиям с R > 0."""
    reestr = [TO.reestr_stroka(i, "S5", h * 16, TO.pok(r, 1.8, -1.9, 57.8)) for i, h, r in ((1, "a", 1.0), (2, "b", 0.6), (3, "c", 0.5))]
    vorota = [TO.vorota_stroka(i, i, "S5", h * 16, TO.pok(v, 1.8, -1.9, 57.8, n=1000)) for i, h, v in ((1, "a", 2.0), (2, "b", 0.3), (3, "c", -2.0))]
    t = lines(TO.tablica(reestr, vorota))
    assert "Шарп пров. > 0 при PSR ≥ 0,95: S5 1 из 3; S6 0 из 0" in t
    assert f"Медиана Шарп пров. / Шарп разр.: S5 {OT._s(statistics.median([2.0 / 1.0, 0.3 / 0.6, -2.0 / 0.5]))}; S6 —" in t        # медиана −4; 0,5; 2 → 0,50
    psr = lambda sh: REAL_POK.dsr(sh / math.sqrt(1000 / L_V), 1000, 0.0, 3.0, 1, 0.0)                    # noqa: E731
    assert psr(2.0) >= 0.95 > psr(0.3) > 0.5 and psr(-2.0) < 0.05


def test_prosmotry_proverki_i_pometka_posle_prosmotra():
    assert DOP.POSLE_PROSMOTRA == 8
    reestr = tekushchij([TO.reestr_stroka(i, "S5", chr(96 + i) * 16, TO.S5R) for i in range(1, 12)])
    vorota = [TO.vorota_stroka(i, i, "S5", chr(96 + i) * 16, TO.S5V) for i in range(1, 11)]
    t = lines(TO.tablica(reestr, vorota, prosmotry_proverki=6))
    assert "Просмотров проверки: 6" in t and "Просмотров проверки: —" in lines(TO.tablica(reestr, vorota))
    i = t.index("После просмотра проверки (открытие > 8):")
    assert t[i + 1].strip() == "№9 S5, №10 S5" and "№8 S5" not in "\n".join(t[i:i + 3])                 # 8 — ещё до просмотра, 9 и 10 — после
    assert not [s for s in lines(TO.tablica(reestr, vorota[:8])) if s.startswith("После просмотра")]


def test_blok_krug_8_otdelno_ot_vseh_otkrytij():
    """Открытие № 9 лучшего по разработке варианта: таблица «все открытия» берёт его, блок «Круг 8» — лучший среди открытий 1–8."""
    reestr = tekushchij([TO.reestr_stroka(1, "S5", "a" * 16, TO.pok(0.5, 1.8, -1.9, 57.8)), TO.reestr_stroka(2, "S5", "b" * 16, TO.pok(0.9, 1.8, -1.9, 57.8)),
                         TO.reestr_stroka(3, "S6", "c" * 16, TO.S6R)])
    vorota = [TO.vorota_stroka(1, 1, "S5", "a" * 16, TO.pok(0.33, 1.8, -1.9, 57.8, n=1000)), TO.vorota_stroka(3, 2, "S6", "c" * 16, TO.pok(0.71, 3.7, -4.7, 61.4, n=1000)),
              TO.vorota_stroka(2, 9, "S5", "b" * 16, TO.pok(0.9, 1.8, -1.9, 57.8, n=1000))]
    t = lines(TO.tablica(reestr, vorota))
    # было: «все открытия» — S5 №2 (открыт 9-м) и S6 №3 в одной колонке «пров.»; стало: №2 (открытие 9) — в колонке отбора, №1 и №3 — в кр.8
    assert TO.stroka_tablicy("№ варианта", "№1", "№3", "№2", "—") in t
    i = t.index("Круг 8 (до просмотра проверки; открытия 1–8):")
    assert t[i + 1] == "  Варианты: S5 №1; S6 №3" and t[i + 2] == "  Шарп пров.: S5 0,33; S6 0,71"
    assert t[i + 3].startswith("  Мера пары, %: пров. ") and t[i + 3].endswith("; планка 0")
    pusto = lines(TO.tablica(reestr, []))
    j = pusto.index("Круг 8 (до просмотра проверки; открытия 1–8):")
    assert pusto[j + 1] == "  Варианты: S5 —; S6 —" and pusto[j + 2] == "  Шарп пров.: S5 —; S6 —" and pusto[j + 3] == "  Мера пары, %: пров. —; планка —"


def test_dolya_znakov_po_V_a_ne_po_V25():
    """Мутация О2: доля совпавших знаков считается по V25 вместо V. V — плюс (как на разработке), V25 — минус: ответ «1 из 1»."""
    reestr = [TO.reestr_stroka(1, "S5", "a" * 16, TO.pok(0.5, 1.0, -3.0, 50.0))]
    vorota = [TO.vorota_stroka(1, 1, "S5", "a" * 16, TO.pok(0.2, 1.0, -3.0, 50.0, n=1000), pv25=TO.pok(-0.2, 1.0, -3.0, 50.0, n=900))]
    assert "Знак разр.=пров. S5: 1 из 1" in lines(TO.tablica(reestr, vorota))
    vorota2 = [TO.vorota_stroka(1, 1, "S5", "a" * 16, TO.pok(-0.2, 1.0, -3.0, 50.0, n=1000), pv25=TO.pok(0.2, 1.0, -3.0, 50.0, n=900))]
    assert "Знак разр.=пров. S5: 0 из 1" in lines(TO.tablica(reestr, vorota2))


def test_vse_novye_stroki_est_i_shirina_ne_bolshe_60():
    reestr, vorota = dve_otkrytyh_s5()
    tekushchij(reestr)
    d, _, _ = dni_sint()
    nol =pd.Series(0.0, index=pd.date_range("2022-01-01", "2026-02-03"))
    t = TO.tablica(reestr, vorota + [TO.vorota_stroka(1, 9, "S5", "a" * 16, TO.pok(-12.34, 1.8, -1.9, 57.8, n=1000))], prosmotry={"S5": 145, "S6": 261, "prochie": 3},
                   ustoj={"S5": 10, "S6": 20}, prosmotry_proverki=6, chitat_dni=lambda n: (d, nol))
    metki = ["Шарп пров. при ряде диссертации", "Шарп пров. без 24.02–31.03.2022", "Шарп пров. без лучшего дня", "Шарп пров. по разбросу стратегии",
             "Шарп пров. > 0 при PSR ≥ 0,95", "Медиана Шарп пров. / Шарп разр.", "Просмотров проверки: 6", "После просмотра проверки", "Круг 8 (до просмотра проверки",
             "N DSR разр.", "N DSR пров.", "DSR пров. при N всех попыток", "N всех попыток", "Знак разр.=пров. S5"]
    assert all(any(s.startswith(m) for s in lines(t)) for m in metki), [m for m in metki if not any(s.startswith(m) for s in lines(t))]
    assert max(len(s) for s in lines(t)) <= 60


# ---------- c.py --otchet: проводка файлов ----------

def test_komanda_otchet_chitaet_prosmotry_ustoj_i_dni_otkrytij(tmp_path, capsys):
    m = TV.gotov(tmp_path)
    VO.otkryt(1, papka=tmp_path, **m)                                                                   # открытие № 1: S5, дни — в vorota/1/dni.parquet
    (tmp_path / "prosmotry_c8_S5.csv").write_text("n\n1\n2\n3\n", encoding="utf-8")
    (tmp_path / "prosmotry_proverki.csv").write_text("v\n1\n2\n", encoding="utf-8")
    (tmp_path / "ustoj_prosmotry.csv").write_text("v,strategiya,hash\n1,S5,x\n1,S5,y\n1,S6,z\n", encoding="utf-8")
    assert C.main(["--otchet"], papka=tmp_path, dannye=P.Dannye(), pokaz=P.Pokaz()) == 0
    t = lines(capsys.readouterr().out)
    assert "N DSR разр.: S5 67; S6 75" in t and "N DSR пров.: S5 3; S6 1" in t and "Просмотров проверки: 2" in t        # 2 + 62 + 3; 1 открытие + 2 просмотра
    dni = pd.read_parquet(tmp_path / "vorota" / "1" / "dni.parquet")
    ozh = DOP.chuvstvitelnost(dni, P.Dannye().stavka("proverka"), P.OKNA["V"], ["A", "B"])
    assert f"Шарп пров. без лучшего дня: S5 {OT._s(ozh['bez_dnya'])}; S6 —" in t and ozh["bez_dnya"] == ozh["bez_dnya"]
    assert max(len(s) for s in (tmp_path / "otchet.md").read_text(encoding="utf-8").split("\n")) <= 60
