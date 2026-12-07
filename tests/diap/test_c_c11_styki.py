"""Ц13ж: сквозные тесты стыков листов б–д круга 11 (C_KONTRAKT_DOP4.md, разделы 1–4, 10; раздел 12 главнее).

Три поля сразу (`propusk_indeks`, `propusk_pered_pereryvom`, `predel_ubytka_dnya_pct`) через полный путь движка `poschitat` → `c_posle` →
ядро: события строит настоящий `c_signaly.sobytiya` (не подставляются), столбец `ind_izm` строит настоящий `c_indeks.stolbec` из синтетического
индекса. Данные — синтетика (M10, 6 дней по 18 баров 10:00…12:50; общий календарь K: пн 01.03, вт 02.03, ср 03.03, чт 04.03, пт 05.03, пн 08.03 —
после пятницы перерыв 3 дня, последний день — перерыв). Часть в — настоящие данные разработки (≤ 30.12.2021), пропускается, если файлов нет.
Мутации (подкладываются в КОПИИ каталога `scripts/diap`, прогон: `C_DIAP_SKRIPTY=<копия> pytest tests/diap/test_c_c11_styki.py`):
  М1 `maska_indeksa` без столбца `ind_izm` возвращает «всё разрешено» (тихий вход)      → test_net_stolbca_ind_izm_otkaz_a_ne_tihij_vhod;
  М2 предел дня считается по основе до `vtoroe` (шаг 5 раньше шага 3 `c_posle`)          → test_predel_dnya_posle_vtoroe_vhod_vtorogo_pravila_posle_srabatyvaniya_snyat;
  М3 перерыв по дням самой бумаги вместо общего календаря K (`c_ispolnenie._sobrat`)    → test_pereryv_po_obshchemu_kalendaryu_a_ne_po_dnyam_bumagi
"""
import copy
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dannye as DA  # noqa: E402
import c_dvizhok as D  # noqa: E402
import c_indeks as CI  # noqa: E402
import c_ispolnenie as E  # noqa: E402
import c_otbor as O  # noqa: E402
import c_pokazateli as PK  # noqa: E402
import c_posle as P  # noqa: E402
import c_predel_dnya as PD  # noqa: E402
import c_propuski as PR  # noqa: E402
import c_signaly as S  # noqa: E402
import c_variant as V  # noqa: E402
import test_c_c4 as C4  # noqa: E402

RAZBOR = Path(__file__).resolve().parents[2] / "docs/plany/diap"
NB = 18                      # баров в дне: 10:00 … 12:50
DNI = ["2021-03-01", "2021-03-02", "2021-03-03", "2021-03-04", "2021-03-05", "2021-03-08"]
# бумага → [(день, бар, цена закрытия этого бара и далее)]; до первого шага цена 100; открытие бара = закрытие предыдущего
STEPY = {"A": [(0, 7, 102.0)],                       # пробой на баре 11:10 дня 0, индекс уже виден в −2 %
         "B": [(0, 6, 102.0)],                       # пробой на баре 11:00 дня 0, индекс ещё 0 %
         "P": [(2, 2, 102.0), (2, 8, 70.0)],         # вход ср бар 3, обвал на баре 8: −ln(102/70)/17 ≈ −2,2 % капитала
         "Q": [(2, 12, 102.0)],                      # пробой ср бар 12 — после срабатывания предела; в четверг баров нет
         "V": [(2, 8, 90.0)],                        # только второе правило (отскок): вход ср бар 9, после срабатывания
         "R": [(3, 2, 102.0)],                       # пробой чт бар 2 — новый день после срабатывания
         "D": [(3, 12, 102.0)],                      # пробой чт бар 12: исполнение в четверг, перерыва после четверга нет
         "C": [(4, 3, 102.0)]}                       # пробой пт бар 3: исполнение в пятницу — день перед перерывом
BEZ_DNYA = {"Q": {3}}
TRI = {"propusk_indeks": {"porog_pct": -1.5}, "propusk_pered_pereryvom": 3, "predel_ubytka_dnya_pct": 1.0}
BAZA = {"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "vwap": "den", "otkl_atr": 0.5, "perenos": True,
        "derzhat_dnej": 1, "vremya_vyhoda": "10:30", "vyhod_uroven": False, "okno_vhoda": ["10:00", "13:00"]}
VTOROE = {"opisanie": {"rezhim": "otskok", "storony": "long", "otkl_atr": 1.0}, "ves_pervogo": 1.0}


@pytest.fixture(autouse=True)
def _svoi_moduli(monkeypatch):
    for imya, m in (("c_variant", V), ("c_signaly", S), ("c_ispolnenie", E), ("c_dvizhok", D), ("c_otbor", O), ("c_posle", P),
                    ("c_predel_dnya", PD), ("c_propuski", PR), ("c_indeks", CI)):
        monkeypatch.setitem(sys.modules, imya, m)


def opis(bez=(), **verh):
    """Вариант S6 с основой, вторым правилом и тремя полями (поля правил — у базы и у `vtoroe.opisanie`); `bez` убирает поля."""
    op = copy.deepcopy({**BAZA, "vtoroe": VTOROE, **{k: v for k, v in TRI.items() if k not in bez}})
    for k in ("propusk_indeks", "propusk_pered_pereryvom"):
        if k in op:
            op["vtoroe"]["opisanie"][k] = copy.deepcopy(op[k])
    op.update(verh)
    return op


def vremena(dni):
    return [pd.Timestamp(f"{d} 10:00") + pd.Timedelta(minutes=10 * k) for d in dni for k in range(NB)]


def cena_bumagi(t, dni_idx, porcha_s=None, rng=None):
    """(vremya, open, close) бумаги `t` по её дням; `porcha_s` — начало порчи (время): цены баров с этого времени заменены мусором."""
    vr = vremena([DNI[i] for i in dni_idx])
    c = np.full(len(vr), 100.0)
    for den, bar, cena in STEPY.get(t, []):
        k = dni_idx.index(den) * NB + bar
        c[k:] = cena
    if porcha_s is not None:
        m = np.array(vr) >= porcha_s
        c[m] = rng.uniform(50.0, 150.0, int(m.sum()))
    return vr, np.r_[c[0], c[:-1]], c


def indeks(porcha_s=None, rng=None):
    """10-минутный IMOEX и его дневные закрытия: день 0 — 100 до 11:00 (по `begin`), потом 98; дальше 98; предыдущий день — 100."""
    vr = vremena(DNI)
    zakr = np.array([100.0 if (k // NB == 0 and k % NB < 6) else 98.0 for k in range(len(vr))])
    if porcha_s is not None:
        m = np.array(vr) >= porcha_s
        zakr[m] = rng.uniform(50.0, 150.0, int(m.sum()))
    s = pd.Series(zakr, index=pd.DatetimeIndex(vr, name="begin"), name="close")
    dnevnye = s.groupby(s.index.normalize()).last()
    dnevnye.loc[pd.Timestamp("2021-02-26")] = 100.0
    return s, dnevnye.sort_index()


def postroit(porcha=None, bez_indeksa=False):
    """`rynok` M10 с настоящим `ind_izm`; `porcha` — номер бара (дни 0…2, общий для всех бумаг), с которого цены и индекс — мусор."""
    rng = np.random.default_rng(7)
    porcha_s = None if porcha is None else vremena(DNI)[porcha]
    dfs = {}
    for t in "ABPQVRDC":
        idx = [i for i in range(len(DNI)) if i not in BEZ_DNYA.get(t, ())]
        vr, o, c = cena_bumagi(t, idx, porcha_s, rng)
        dfs[t] = C4.kadry(vr, o, c, vwap_den=100.0)
    r = C4.rynok_iz(dfs)
    r["tf"] = "M10"
    if not bez_indeksa:
        ind, dn = indeks(porcha_s, rng)
        for t, b in r["bary"].items():
            b["ind_izm"] = CI.stolbec(b["vremya"], b["den"], ind, dn)
    return r


def schet(r, op):
    rez = D.poschitat(r, op, s_poziciyami=True)
    return rez, {t: g["poz"].to_numpy() for t, g in rez["pozicii"].groupby("ticker")}


def test_stolbec_ind_izm_nastoyashchij_bar_1100_ne_vidit_padeniya_bar_1110_vidit():
    r = postroit()
    izm = r["bary"]["A"]["ind_izm"].to_numpy()
    assert izm[0] == 0.0 and izm[6] == 0.0 and izm[7] == pytest.approx(-0.02) and izm[NB] == 0.0   # день 1: индекс 98 к закрытию 98


# ---------- а) три поля сразу через poschitat ----------

def test_propusk_indeksa_snimaet_vhod_na_bare_s_padeniem_vhod_bez_padeniya_ostayetsya():
    r = postroit()
    _, p = schet(r, opis())
    _, p0 = schet(r, opis(bez=("propusk_indeks",)))
    assert p0["A"][7] == 0 and p0["A"][8] == 1                      # контроль: без поля вход A исполняется на баре 8
    assert not p["A"].any()                                         # решение на 11:10 при −2 % ≤ −1,5 % — снято (не перенесено)
    assert p["B"][6] == 0 and (p["B"][7:NB] == 1).all()             # решение на 11:00 при 0 % — вход на баре 7


def test_propusk_pered_pereryvom_vhod_v_pyatnicu_snyat_chetverg_i_novyj_den_est():
    r = postroit()
    _, p = schet(r, opis())
    _, p0 = schet(r, opis(bez=("propusk_pered_pereryvom",)))
    pt = 4 * NB + 4
    assert p0["C"][pt] == 1 and not p["C"].any()                    # исполнение в пятницу (пред перерывом 3 дня) — снято
    assert p["D"][3 * NB + 13] == 1 and p["D"][3 * NB + 12] == 0    # четверг: вход исполнен
    np.testing.assert_array_equal(p["D"], p0["D"])
    assert p["R"][3 * NB + 3] == 1                                  # следующий день после срабатывания предела: вход есть


def test_predel_dnya_prichina_v_sdelkah_vhod_posle_srabatyvaniya_snyat():
    r = postroit()
    rez, p = schet(r, opis())
    rez0, p0 = schet(r, opis(bez=("predel_ubytka_dnya_pct",)))
    iP = 2 * NB
    assert (p["P"][iP + 3:iP + 9] == 1).all() and not p["P"][iP + 9:].any()     # решение на закрытии бара 8, нуль с бара 9 до конца отрезка
    assert p0["P"][iP + 9] != 0 and p0["P"][iP + 12:3 * NB].all()   # контроль: без предела держит
    sd = rez["sdelki"]
    sd_p = sd[sd["ticker"] == "P"]
    assert list(sd_p["prichina"]) == ["predel_dnya"] and pd.Timestamp(sd_p.iloc[0]["vyhod"]) == r["bary"]["P"]["vremya"].iloc[iP + 9]
    assert "predel_dnya" not in set(rez0["sdelki"]["prichina"])
    assert not p["Q"].any() and p0["Q"][iP + 13] == 1               # вход Q после срабатывания снят
    assert not any(p[t][iP + 9:3 * NB].any() for t in p)            # после τ* нет позиций ни у одной бумаги до конца дня


def test_predel_dnya_posle_vtoroe_vhod_vtorogo_pravila_posle_srabatyvaniya_snyat():
    r = postroit()
    iV = 2 * NB + 9
    _, p = schet(r, opis())
    _, p0 = schet(r, opis(bez=("predel_ubytka_dnya_pct",)))
    assert p0["V"][iV] != 0                                         # контроль: отскок V даёт вход второго правила на баре 9 (одно второе правило)
    assert not p["V"].any()                                         # предел дня — по итоговой позиции после `vtoroe`: вход снят


def test_porcha_cen_i_indeksa_posle_T_ne_menyaet_pozicii_do_T():
    T = 2 * NB + 6
    _, p0 = schet(postroit(), opis())
    _, p1 = schet(postroit(porcha=T), opis())
    for t in p0:
        np.testing.assert_array_equal(p0[t][:T + 1], p1[t][:T + 1])
    assert p0["P"][2 * NB + 3:T + 1].all() and p0["B"].any()        # до T позиции есть: тест не пустой
    assert any(not np.array_equal(p0[t][T + 1:], p1[t][T + 1:]) for t in p0)   # порча будущее меняет


# ---------- б) двойник по размеру ----------

@pytest.mark.parametrize("s", [0.5, 0.25])
def test_dvojnik_po_razmeru_s_predelom_dnya_ryad_x_s_sdelki_te_zhe(s):
    r = postroit()
    o1, o2 = D.poschitat(r, opis()), D.poschitat(r, opis(razmer=s))
    assert "predel_dnya" in set(o1["sdelki"]["prichina"]) and sorted(o1["sdelki"]["ticker"]) == ["B", "D", "P", "R"]
    np.testing.assert_allclose(o2["dni"]["net"].to_numpy(), s * o1["dni"]["net"].to_numpy(), atol=1e-12, rtol=0)
    kl = ["ticker", "vhod", "vyhod", "prichina"]
    pd.testing.assert_frame_equal(o1["sdelki"][kl], o2["sdelki"][kl])
    np.testing.assert_allclose(o2["sdelki"]["rezultat"].to_numpy(), s * o1["sdelki"]["rezultat"].to_numpy(), atol=1e-12, rtol=0)


# ---------- г) мутации: отказ без столбца, порядок шагов, общий календарь ----------

def test_net_stolbca_ind_izm_otkaz_a_ne_tihij_vhod():
    r = postroit(bez_indeksa=True)
    with pytest.raises(V.OtkazVarianta):
        D.poschitat(r, opis(bez=("propusk_pered_pereryvom", "predel_ubytka_dnya_pct")))
    vt_tolko = opis(bez=("propusk_indeks",))                        # поле только у второго правила — тоже отказ
    vt_tolko["vtoroe"]["opisanie"]["propusk_indeks"] = {"porog_pct": -1.5}
    with pytest.raises(V.OtkazVarianta):
        D.poschitat(r, vt_tolko)
    D.poschitat(r, opis(bez=("propusk_indeks",)))                   # без поля индекс не нужен


def test_pereryv_po_obshchemu_kalendaryu_a_ne_po_dnyam_bumagi():
    r = postroit()
    assert list(PR.pered_pereryvom(r["dni"], 2)) == [False, False, False, False, True, True]   # K написан руками: пт → пн — 3 дня
    op = opis(bez=("propusk_indeks", "predel_ubytka_dnya_pct"), propusk_pered_pereryvom=2)
    op["vtoroe"]["opisanie"]["propusk_pered_pereryvom"] = 2
    _, p = schet(r, op)
    assert p["Q"][2 * NB + 13] == 1                                 # у Q нет четверга: по её дням ср → пт — перерыв 2 дня, по K — нет
    assert not p["C"].any()                                         # пятница — перерыв при любом календаре


def test_kartochka_C11_22_varianta_hashi_razlichny_812_raven_603_drugih_v_reestre_net():
    import c_progon as PG
    k = PG.chitat_kartochku("C11", RAZBOR / "kartochki")
    vs = k["varianty"]
    assert [v["nomer"] for v in vs] == list(range(801, 813)) + list(range(901, 911)) and k["bez_korr"] == "S6_vyhod_okno"
    assert all(["ss_bez_5pct", ">", 0.5] in k["stress"][s] for s in ("S5", "S6"))
    h = {v["nomer"]: V.hash_opisaniya(v["opisanie"]) for v in vs}
    assert len(set(h.values())) == 22
    stroki = list(csv.DictReader((RAZBOR / "cel/reestr.csv").open(encoding="utf-8")))
    s496 = next(s for s in stroki if s["nomer"] == "496")
    assert s496["nomer_v_kartochke"] == "603" and h[812] == s496["hash"]
    # варианты C11 новые: их хэшей нет в строках ДРУГИХ карточек (строки самой C11 появляются после прогона)
    assert [n for n, x in h.items() if n != 812 and x in {s["hash"] for s in stroki if s["kartochka"] != "C11"}] == []
    assert all(V.normalizovat(V.normalizovat(v["opisanie"])) == V.normalizovat(v["opisanie"]) for v in vs)


# ---------- в) настоящие данные разработки ----------

@pytest.fixture(scope="module")
def rynok_m10():
    if not (DA.PUTI["M10"].exists() and DA.PUTI["imoex"].exists()):
        pytest.skip("нет файлов данных")
    return DA.zagruzit("razrabotka", "M10")


def _op708():
    k = json.loads((RAZBOR / "kartochki/C10_varianty.json").read_text(encoding="utf-8"))
    return next(v["opisanie"] for v in k["varianty"] if v["nomer"] == 708)


@pytest.fixture(scope="module")
def rez708(rynok_m10):
    return D.poschitat(rynok_m10, _op708(), s_poziciyami=True)


def test_708_novye_polya_vykl_sharpe_R_raven_stroke_reestra_513(rynok_m10, rez708):
    stroki = list(csv.DictReader((RAZBOR / "cel/reestr.csv").open(encoding="utf-8")))
    s513 = next(s for s in stroki if s["nomer"] == "513")
    assert V.hash_opisaniya(_op708()) == s513["hash"] and not set(V.POLYA_C11) & set(V.normalizovat(_op708()))
    pok = PK.pokazateli(rez708["dni"], rynok_m10["stavka"], DA.OKNA["R"], rynok_m10["bumagi"])
    assert pok["sharpe_ew"] == pytest.approx(float(s513["R_sharpe_ew"]), abs=1e-6)


def _nochnye_starty(r, rez, g):
    """Отрезки позиции, начатые в день перед перерывом (по общему календарю) и дошедшие до следующего дня: ночные входы базы."""
    pered = PR.pered_pereryvom(r["dni"], g)
    out = []
    for t, grp in rez["pozicii"].groupby("ticker"):
        idn = r["bary"][t]["i_dnya"].to_numpy()
        for s, L in zip(*P.otrezki(grp["poz"].to_numpy())):
            if pered[idn[s]] and idn[L] > idn[s]:
                out.append((t, str(r["bary"][t]["den"].iloc[s].date())))
    return out


def test_708_s_pereryvom_2_net_novyh_nochnyh_vhodov_bazy_v_dni_pered_pereryvom(rynok_m10, rez708):
    rez = D.poschitat(rynok_m10, {**_op708(), "propusk_pered_pereryvom": 2}, s_poziciyami=True)
    kontrol = _nochnye_starty(rynok_m10, rez708, 2)
    assert len(kontrol) > 100                                       # без поля такие входы есть (инвариант не пустой)
    assert _nochnye_starty(rynok_m10, rez, 2) == []                 # с полем — ни одного
    assert len(rez["sdelki"]) < len(rez708["sdelki"])
