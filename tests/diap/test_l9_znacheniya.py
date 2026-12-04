"""L9: значения таблиц 4, 5а–5г, 6, 6б, 7, ставки и пересборки — каждая ячейка отчёта против входных CSV.

Ожидаемые значения считаются в тесте отдельно (Decimal от строки CSV), не функциями отчёта. Мутации: перестановка периодов,
подмена схемы, перепутанный знак.
"""
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l9_otchet as O  # noqa: E402
from test_l9_pomoshch import chislo, chitat, jachejka, kopiya, pravit, razdel  # noqa: E402

ALL_TICKERS_S5 = 17


@pytest.fixture(scope="module")
def tekst():
    return O.sobrat()


# ---------- таблица 4 ----------
def nesovpadeniya_tablicy4(tekst, godam):
    bad = []
    rows = {(r[0], r[1][:4]): r for r in razdel(tekst, "## 5. Таблица 4.")}
    if len(rows) != len(godam):
        return [("строк", len(rows))]
    for g in godam:
        r = rows[(g["strategiya"], g["god"])]
        for i, k in ((3, "sharpe_ravnye_vesa"), (4, "sharpe_ravnye_vesa_ryad_dissertacii"), (5, "sharpe_skhema_pechati"),
                     (6, "sharpe_skhema_pechati_ryad_dissertacii"), (7, "sharpe_torgovyj_ravnye_vesa")):
            if not jachejka(r[i], g[k], 3):
                bad.append((g["strategiya"], g["god"], k))
        if r[2] != g["dnej"] or int(r[8]) != int(g["sdelok_vhodov_goda"]):
            bad.append((g["strategiya"], g["god"], "дни или сделки"))
        if r[9] != f"{g['bumag_s_vesom']} / {g['bumag_s_vesom_torguyut']}":
            bad.append((g["strategiya"], g["god"], "бумаг с весом"))
    return bad


def test_tablica4_znacheniya_iz_l6_po_godam(tekst):
    assert nesovpadeniya_tablicy4(tekst, chitat("l6_po_godam")) == []


def test_tablica4_shema_pechati_2023_nul_i_bumagi_s_vesom(tekst):
    r = {(c[0], c[1][:4]): c for c in razdel(tekst, "## 5. Таблица 4.")}[("S5", "2023")]
    assert r[5] == "0,000" and r[9] == "9 / 0"  # известный ответ: плоский портфель, торгуют 0 из 9 (было: столбцы 4 и 7)
    assert "S5, 2023: бумаг с весом 9" in tekst and "по построению" in tekst
    assert "2026 (хвост, не годовой показатель)" in tekst


def test_tablica4_podmena_ravnyh_vesov_i_shemy_lovitsya(tmp_path):
    d = kopiya(tmp_path)
    def mut(rows):
        rows[3].update(sharpe_ravnye_vesa=rows[3]["sharpe_skhema_pechati"], sharpe_skhema_pechati=rows[3]["sharpe_ravnye_vesa"])
        rows[2].update(sharpe_skhema_pechati="9.5")  # S5 2024

    pravit(d / "l6_po_godam.csv", mut)
    assert nesovpadeniya_tablicy4(O.sobrat(d), chitat("l6_po_godam")) == [
        ("S5", "2024", "sharpe_skhema_pechati"), ("S5", "2025", "sharpe_ravnye_vesa"), ("S5", "2025", "sharpe_skhema_pechati")]


def test_tablica4b_hvost_pri_dvuh_stavkah(tekst):
    sp = chitat("l6_spravochnye")
    rows = {r[0]: r for r in razdel(tekst, "### Таблица 4б.")}

    def v(tip, s, sk):
        return next(r for r in sp if r["tip"] == tip and r["strategiya"] == s and r["skhema"] == sk)

    for imya, s, sk in (("S5, равные веса", "S5", "ravnye_vesa_W1_EW"), ("S5, схема печати", "S5", "pechat_W2_InvVol"),
                        ("S6, равные веса (= схема печати)", "S6", "ravnye_vesa_W1_EW")):
        x, y = v("hvost_2026_stavka_hvosta", s, sk), v("hvost_2026_stavka_kak_2025", s, sk)
        assert jachejka(rows[imya][1], x["sharpe_stavka"], 3) and jachejka(rows[imya][2], x["sharpe_stavka_ryad_dissertacii"], 3)
        assert jachejka(rows[imya][3], y["sharpe_stavka_ryad_dissertacii"], 3) and jachejka(rows[imya][4], y["delta_ryad_dissertacii"], 3)


# ---------- таблицы 5а–5г ----------
NOMERA5 = {"5а": ("S5", "P1"), "5б": ("S5", "P2"), "5в": ("S6", "P1"), "5г": ("S6", "P2")}
POLYA5 = [("dohodnost_pct", 2), ("ekspoziciya_pct", 2), ("sdelok_vhodov_v_god", 2), ("prosadka_pct", 2),
          ("dolya_pribylnyh_dnej_pct", 2)]


def nesovpadeniya_tablicy5(tekst, sv, svod):
    bad = []
    for nomer, (s, p) in NOMERA5.items():
        rows = razdel(tekst, f"### Таблица {nomer}.")
        if len(rows) != 5:
            bad.append((nomer, "строк"))
            continue
        pech = next(r for r in svod if r["period"] == p and r["strategiya"] == s and r["pokazatel"] == "sharpe_skhema_pechati")
        if rows[0][1] != "—" or chislo(rows[0][2]) != Decimal(pech["napechatano"]) or rows[0][3:5] != ["—", "—"]:
            bad.append((nomer, "напечатано"))
        for r, v in zip(rows[1:], ("V0", "V1", "V2", "V3")):
            x = next(t for t in sv if t["variant"] == v and t["strategiya"] == s and t["period"] == p)
            shark = [(k, 3) for k in ("sharpe_pechat", "sharpe_pechat_ryad_dissertacii", "sharpe_ew", "sharpe_ew_ryad_dissertacii")]
            for i, (k, nd) in enumerate(shark + POLYA5, 1):  # 4 Шарпа (ключевая / ряд диссертации), затем 5 показателей
                if not jachejka(r[i], x[k], nd):
                    bad.append((nomer, v, k))
    return bad


def test_tablicy_5a_5g_znacheniya_iz_l7_svod(tekst):
    assert nesovpadeniya_tablicy5(tekst, chitat("l7_svod"), chitat("l6_svod")) == []


def test_tablicy_5_perestanovka_periodov_lovitsya(tmp_path):
    """Мутация: в l7_svod периоды P1 и P2 переставлены — таблицы 5а–5г обязаны разойтись с исходными значениями."""
    d = kopiya(tmp_path)
    pravit(d / "l7_svod.csv", lambda rows: [r.update(period="P2" if r["period"] == "P1" else "P1") for r in rows])
    bad = nesovpadeniya_tablicy5(O.sobrat(d), chitat("l7_svod"), chitat("l6_svod"))
    assert len(bad) > 20 and {b[0] for b in bad} == set(NOMERA5)


def test_tablica5_s6_shema_pechati_ravna_ravnym_vesam(tekst):
    for nomer in ("5в", "5г"):
        assert all(r[1] == r[3] and r[2] == r[4] for r in razdel(tekst, f"### Таблица {nomer}.")[1:])  # при обоих рядах ставки


# ---------- таблицы 6 и 6б ----------
def nesovpadeniya_tablicy6(tekst, nachalo, strat, sp):
    skhemy = ["ravnye_vesa_W1_EW"] + (["pechat_W2_InvVol"] if strat == "S5" else [])
    rows = {r[0].replace("*", ""): r for r in razdel(tekst, nachalo)}
    bad = []
    for r in sp:
        if r["tip"] != "bez_bumagi" or r["strategiya"] != strat:
            continue
        kol = 1 + 3 * (len(skhemy) * ["P1", "P2"].index(r["period"]) + skhemy.index(r["skhema"]))  # было 2 столбца на схему; теперь 3: + ряд диссертации
        cell = rows[r["isklyucheno"]]
        if not (jachejka(cell[kol], r["sharpe_stavka"], 3) and jachejka(cell[kol + 1], r["delta"], 3)
                and jachejka(cell[kol + 2], r["sharpe_stavka_ryad_dissertacii"], 3)):
            bad.append((r["isklyucheno"], r["period"], r["skhema"]))
    return bad


def test_tablica6_vse_stroki_s5_i_s6(tekst):
    sp = chitat("l6_spravochnye")
    assert nesovpadeniya_tablicy6(tekst, "### Таблица 6.", "S5", sp) == []
    assert nesovpadeniya_tablicy6(tekst, "### Таблица 6б.", "S6", sp) == []
    assert len(razdel(tekst, "### Таблица 6.")) == 18 and len(razdel(tekst, "### Таблица 6б.")) == 18


def test_tablica6_baza_i_zagolovok_s6(tekst):
    rows = razdel(tekst, "### Таблица 6.")
    assert rows[0][0].startswith("Без исключений") and rows[0][1] == "1,225" and rows[0][3] == "1,216"
    assert rows[0][4] == "1,288" and rows[0][6] == "1,279"
    assert "равные веса = схема печати" in tekst  # у S6 одна база — написано, а не «нет данных»


def test_tablica6_perestanovka_periodov_i_shem_lovitsya(tmp_path):
    d = kopiya(tmp_path)
    pravit(d / "l6_spravochnye.csv", lambda rows: [r.update(period="P2" if r["period"] == "P1" else "P1") for r in rows
                                                   if r["tip"] == "bez_bumagi"])
    assert len(nesovpadeniya_tablicy6(O.sobrat(d), "### Таблица 6.", "S5", chitat("l6_spravochnye"))) > 60
    d2 = kopiya(tmp_path, "tables2")
    pravit(d2 / "l6_spravochnye.csv", lambda rows: [r.update(skhema="pechat_W2_InvVol" if r["skhema"] == "ravnye_vesa_W1_EW"
                                                             else "ravnye_vesa_W1_EW")
                                                    for r in rows if r["strategiya"] == "S5" and r["tip"] == "bez_bumagi"])
    assert len(nesovpadeniya_tablicy6(O.sobrat(d2), "### Таблица 6.", "S5", chitat("l6_spravochnye"))) > 60


def test_tablica6_polugirnym_strochka_s_naibolshim_padeniem(tekst):
    sp = chitat("l6_spravochnye")
    for nach, s, sk in (("### Таблица 6.", "S5", "pechat_W2_InvVol"), ("### Таблица 6б.", "S6", "ravnye_vesa_W1_EW")):
        d = {r["isklyucheno"]: Decimal(r["delta"]) for r in sp if r["tip"] == "bez_bumagi" and r["strategiya"] == s
             and r["period"] == "P1" and r["skhema"] == sk}
        hudshaya = min(d, key=d.get)
        zhirnye = [r[0] for r in razdel(tekst, nach) if r[0].startswith("**")]
        assert zhirnye == [f"**{hudshaya}**"]


# ---------- таблица 7 и ставка ----------
def test_tablica7_vse_40_yacheek(tekst):
    rows = {(r[0], r[1][:5]): r for r in razdel(tekst, "### Таблица 7.")}
    pg = chitat("l7_po_godam")
    assert len(pg) == 40 and len(rows) == 8
    var = {"V0": "Напеч", "V1": "Парам", "V2": "Отбор", "V3": "Оба у"}
    gody = sorted({r["god"] for r in pg})
    for r in pg:  # ячейка «ключевая (ряд диссертации)»; было — одно число
        osn, dis = rows[(r["strategiya"], var[r["variant"]])][2 + gody.index(r["god"])].replace(")", "").split(" (")
        assert jachejka(osn, r["sharpe_ew"], 3) and jachejka(dis, r["sharpe_ew_ryad_dissertacii"], 3)


def test_tablica7_perestanovka_variantov_lovitsya(tmp_path):
    d = kopiya(tmp_path)
    pravit(d / "l7_po_godam.csv", lambda rows: [r.update(variant={"V1": "V3", "V3": "V1"}.get(r["variant"], r["variant"]))
                                                for r in rows])
    rows = {(r[0], r[1][:5]): r for r in razdel(O.sobrat(d), "### Таблица 7.")}
    pg = chitat("l7_po_godam")
    x = next(r for r in pg if r["variant"] == "V1" and r["strategiya"] == "S5" and r["god"] == "2022")
    assert not jachejka(rows[("S5", "Парам")][2].split(" (")[0], x["sharpe_ew"], 3)


def test_stavka_vse_otrezki_i_diagnostika(tekst):
    st = chitat("l6_stavka")
    rows = razdel(tekst, "### Отрезки ряда диссертации")  # было: первая таблица раздела 9 — отрезки ряда печати
    assert len(rows) == len(st) == 16 and rows[-1][2] == "16 %" and rows[-2][2] == "21 %"
    assert all(chislo(r[2]) == Decimal(s["stavka_pct_godovyh"]) and r[3] == s["chislo_dat"] for r, s in zip(rows, st))
