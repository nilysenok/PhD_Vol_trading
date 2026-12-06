"""Ц7б: стресс-допуск круга 9 — `c_stress.py` и `c_pokazateli.nochnaya_dolya` (Д-019, правила круга 9, п. 2).

Синтетика с известным ответом: ожидаемые Шарпы считает отдельная функция теста по формуле контракта (раздел 4), не код проекта.
Каталог модулей подменяется C_DIAP_SKRIPTY. Данных проверки тест не читает. Мутации (таблица — C7b_OTCHET.md): ставка не удваивается;
«без бумаги» с делителем 16; ночная часть по poz[t] вместо poz[t−1]; разрыв между барами одного дня включён; `>=` вместо `>` у правила
фильтра; 1 % сделок — худшие вместо лучших.
"""
import json
import os
import sys
from math import log, sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_ispolnenie as E  # noqa: E402
import c_pokazateli as PK  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_stress as ST  # noqa: E402
import c_variant as V  # noqa: E402
import test_c_c4 as C4  # noqa: E402

KOM = 0.0005
BUM = ["A", "B", "C"]
DATY = pd.bdate_range("2016-12-01", "2018-03-30")
OKNA = {"R": (pd.Timestamp("2016-12-01"), pd.Timestamp("2018-03-31")), "R1": (pd.Timestamp("2016-12-01"), pd.Timestamp("2017-06-30")),
        "R2": (pd.Timestamp("2017-07-01"), pd.Timestamp("2018-03-31")), "2017_2021": (pd.Timestamp("2017-01-01"), pd.Timestamp("2018-03-31"))}


def stavka(a="2016-11-01", b="2018-04-30"):
    dni = pd.date_range(a, b)
    return pd.Series(np.where(dni < pd.Timestamp("2017-06-01"), 0.08, 0.12), index=dni)


def tablica_dnej(seed=5, daty=DATY):
    rng = np.random.default_rng(seed)
    chasti = []
    for tk in BUM:
        chasti.append(pd.DataFrame({"ticker": tk, "den": daty, "net": rng.normal(0.0004 + 0.0015 * (tk == "A"), 0.01, len(daty)),
                                    "eksp": rng.uniform(0.0, 1.0, len(daty)), "vhody": rng.integers(0, 2, len(daty)),
                                    "oborot": rng.uniform(0, 2, len(daty)), "komissiya": rng.uniform(0, 0.001, len(daty))}))
    return pd.concat(chasti, ignore_index=True)


def ryad_ruchnoj(dni, kr, okno, n_bumag):
    """(даты, total, excess) окна по формуле раздела 4: r = Σnet/N, e = min(1, Σeksp/N), ставка за cal календарных дней."""
    a, b = pd.Timestamp(okno[0]), pd.Timestamp(okno[1])
    d = dni[(dni["den"] >= a) & (dni["den"] <= b)]
    net = d.pivot_table(index="den", columns="ticker", values="net", aggfunc="sum", fill_value=0.0)
    eks = d.pivot_table(index="den", columns="ticker", values="eksp", aggfunc="sum", fill_value=0.0)
    daty = net.index
    cal = np.r_[1.0, np.diff(daty.values).astype("timedelta64[D]").astype(float)]
    st = kr.reindex(daty).to_numpy() / 365.0 * cal
    total = net.sum(axis=1).to_numpy() / n_bumag + (1 - np.minimum(1.0, eks.sum(axis=1).to_numpy() / n_bumag)) * st
    return daty, total, total - st


def sharpe_ruchnoj(dni, kr, okno, n_bumag):
    daty, total, exc = ryad_ruchnoj(dni, kr, okno, n_bumag)
    L = ((pd.Timestamp(okno[1]) - pd.Timestamp(okno[0])).days + 1) / 365.25
    return exc.mean() * sqrt(len(daty) / L) / total.std(ddof=1)


def sdelki_100(seed=1):
    """100 сделок с входом в R (ряд результатов от −1 % до +2 %, лучшая — одна) и 100 сделок 2015 года (вне окна)."""
    rng = np.random.default_rng(seed)
    dni = rng.choice(DATY[10:-10], 100, replace=False)
    vh = pd.to_datetime(dni) + pd.Timedelta(hours=11)
    s = pd.DataFrame({"ticker": [BUM[i % 3] for i in range(100)], "vhod": vh, "vyhod": vh + pd.Timedelta(days=1, hours=-1),
                      "rezultat": np.linspace(-0.01, 0.02, 100)})
    s["vyhod"] = s["vyhod"].where(s["vyhod"].dt.dayofweek < 5, s["vyhod"] + pd.Timedelta(days=2))
    s = s.sample(frac=1.0, random_state=3).reset_index(drop=True)
    stare = s.assign(vhod=pd.Timestamp("2015-03-03 11:00"), vyhod=pd.Timestamp("2015-03-04 10:10"), rezultat=0.5)   # вне окна: в N не входят
    return pd.concat([s, stare], ignore_index=True)


# ---------- пять Шарпов S6 ----------

def test_ss_stavka_x2_ryad_stavki_udvoen():
    dni, kr = tablica_dnej(), stavka()
    v = ST.stress_s6(dni, sdelki_100(), kr, BUM, OKNA, PK, gody=(2017,))
    ozhid = sharpe_ruchnoj(dni, kr * 2.0, OKNA["R"], 3)
    assert v["ss_stavka_x2"] == pytest.approx(ozhid, rel=1e-12)
    assert abs(ozhid - sharpe_ruchnoj(dni, kr, OKNA["R"], 3)) > 1e-3        # контроль: удвоение ставки Шарп меняет (иначе тест не различает)


def test_ss_bez_bumagi_lutshaya_obnulena_delitel_ostalsya_prezhnim():
    dni, kr = tablica_dnej(), stavka()
    v = ST.stress_s6(dni, sdelki_100(), kr, BUM, OKNA, PK, gody=(2017,))
    assert v["ubrana_bumaga"] == "A"                                         # наибольшая сумма net на R
    bez = dni.copy()
    bez.loc[bez["ticker"] == "A", ["net", "eksp"]] = 0.0
    assert v["ss_bez_bumagi"] == pytest.approx(sharpe_ruchnoj(bez, kr, OKNA["R"], 3), rel=1e-12)          # делитель 3 (17 в проекте)
    assert abs(sharpe_ruchnoj(bez, kr, OKNA["R"], 2) - v["ss_bez_bumagi"]) > 1e-4                         # делитель 2 дал бы другое число


def test_ss_okna_2017_2021_i_R2():
    dni, kr = tablica_dnej(), stavka()
    v = ST.stress_s6(dni, sdelki_100(), kr, BUM, OKNA, PK, gody=(2017,))
    assert v["ss_2017_2021"] == pytest.approx(sharpe_ruchnoj(dni, kr, OKNA["2017_2021"], 3), rel=1e-12)
    assert v["ss_R2"] == pytest.approx(sharpe_ruchnoj(dni, kr, OKNA["R2"], 3), rel=1e-12)
    assert v["ss_2017_2021"] != pytest.approx(sharpe_ruchnoj(dni, kr, OKNA["R"], 3), rel=1e-6)


def test_ss_bez_1_procenta_luchshih_sdelok_rezultat_snyat_v_den_vyhoda():
    dni, kr, sd = tablica_dnej(), stavka(), sdelki_100()
    v = ST.stress_s6(dni, sd, kr, BUM, OKNA, PK, gody=(2017,))
    v_okne = sd[sd["vhod"] >= pd.Timestamp("2016-01-01")]
    luchshaya = v_okne.sort_values("rezultat").iloc[-1]                       # 0,02 — одна (сделки 2015 года с результатом 0,5 — вне окна)
    assert luchshaya["rezultat"] == pytest.approx(0.02) and v["ubrano_sdelok"] == 1      # N = 100 в окне (сделки 2015 года не считаются)
    ozhid = dni.copy()
    m = (ozhid["ticker"] == luchshaya["ticker"]) & (ozhid["den"] == luchshaya["vyhod"].normalize())
    assert m.sum() == 1
    ozhid.loc[m, "net"] -= 0.02
    assert v["ss_bez_1pct"] == pytest.approx(sharpe_ruchnoj(ozhid, kr, OKNA["R"], 3), rel=1e-12)
    hudshaya = sd[sd["rezultat"] == sd["rezultat"].min()].iloc[0]
    ozhid2 = dni.copy()
    ozhid2.loc[(ozhid2["ticker"] == hudshaya["ticker"]) & (ozhid2["den"] == hudshaya["vyhod"].normalize()), "net"] -= -0.01
    assert abs(sharpe_ruchnoj(ozhid2, kr, OKNA["R"], 3) - v["ss_bez_1pct"]) > 1e-4       # худший 1 % дал бы другое число


@pytest.mark.parametrize("n, k", [(10, 1), (49, 1), (149, 1), (151, 2), (300, 3), (1000, 10)])
def test_chislo_snyatyh_round_odnogo_procenta_ne_menshe_odnogo(n, k):
    d = tablica_dnej()
    sd = pd.DataFrame({"ticker": "A", "vhod": pd.Timestamp("2017-03-01 11:00"), "vyhod": pd.Timestamp("2017-03-02 10:10"),
                       "rezultat": np.linspace(0.0, 1.0, n)})
    d2, snyato = ST.bez_luchshih_sdelok(d, sd, OKNA["R"])
    assert snyato == k
    razn = d["net"].to_numpy() - d2["net"].to_numpy()
    assert razn.sum() == pytest.approx(np.sort(sd["rezultat"].to_numpy())[-k:].sum())     # сняты k наибольших
    assert d.loc[razn == 0, "ticker"].size == len(d) - 1                                  # все снято с одной ячейки (A, 02.03.2017)


def test_otkrytaya_sdelka_snimaetsya_v_posledni_den_bumagi():
    d = tablica_dnej()
    sd = pd.DataFrame({"ticker": ["B"], "vhod": [pd.Timestamp("2017-03-01 11:00")], "vyhod": [pd.NaT], "rezultat": [0.3]})
    d2, snyato = ST.bez_luchshih_sdelok(d, sd, OKNA["R"])
    razn = (d["net"] - d2["net"]).to_numpy()
    assert snyato == 1 and np.flatnonzero(razn).tolist() == [int(np.flatnonzero((d["ticker"] == "B") & (d["den"] == DATY[-1]))[0])]


def test_sdelok_net_v_okne_nichego_ne_snimaetsya():
    d = tablica_dnej()
    sd = pd.DataFrame({"ticker": ["A"], "vhod": [pd.Timestamp("2015-03-01 11:00")], "vyhod": [pd.Timestamp("2015-03-02 11:00")], "rezultat": [1.0]})
    d2, snyato = ST.bez_luchshih_sdelok(d, sd, OKNA["R"])
    assert snyato == 0 and d2.equals(d)


def test_sharpe_po_godam_sreza_ryada_R_shkala_goda():
    dni, kr = tablica_dnej(), stavka()
    v = ST.stress_s6(dni, sdelki_100(), kr, BUM, OKNA, PK, gody=(2017, 2018))
    daty, total, exc = ryad_ruchnoj(dni, kr, OKNA["R"], 3)
    for g, dl in ((2017, 365), (2018, 365)):
        m = (daty >= pd.Timestamp(g, 1, 1)) & (daty <= pd.Timestamp(g, 12, 31))
        ozhid = exc[m].mean() * sqrt(m.sum() / (dl / 365.25)) / total[m].std(ddof=1)
        assert v[f"sh_{g}"] == pytest.approx(ozhid, rel=1e-12)
    assert v["sh_god_min"] == min(v["sh_2017"], v["sh_2018"])
    assert v["SS"] == min(v[k] for k in ("ss_stavka_x2", "ss_bez_bumagi", "ss_2017_2021", "ss_bez_1pct", "ss_R2"))


def test_ss_nan_esli_hotya_by_odin_nan():
    assert np.isnan(ST._ili_nan([1.0, float("nan"), 2.0])) and ST._ili_nan([1.5, 1.2, 2.0]) == 1.2


# ---------- допуск Д9 ----------

@pytest.mark.parametrize("ss, god, dop", [(1.01, 0.01, 1), (1.0, 0.5, 0), (0.99, 0.5, 0), (1.5, 0.0, 0), (1.5, -0.2, 0),
                                         (float("nan"), 0.5, 0), (1.5, float("nan"), 0)])
def test_dopusk_s6_ss_strogo_bolshe_1_i_kazhdyj_god_polozhitelen(ss, god, dop):
    assert ST.dopusk_s6({"SS": ss, "sh_god_min": god})[0] == dop


@pytest.mark.parametrize("dolya, t1, t2, dop", [(0.40, 3.0, 3.0, 1), (0.399, 5, 5, 0), (0.5, 2.99, 5, 0), (0.5, 5, 2.99, 0),
                                               (float("nan"), 5, 5, 0), (0.5, float("nan"), 5, 0)])
def test_dopusk_s5_dolya_ne_menshe_040_i_t_ne_menshe_3_v_obeih_polovinah(dolya, t1, t2, dop):
    assert ST.dopusk_s5({"dolya_nochi": dolya, "t_R1": t1, "t_R2": t2, "sharpe_R1": 1.0, "sharpe_R2": 1.0})[0] == dop


@pytest.mark.parametrize("sh1, sh2, dop", [(1.01, 1.01, 1), (1.0, 1.01, 0), (1.01, 1.0, 0), (0.9, 1.5, 0), (1.5, 0.9, 0)])
def test_dopusk_s5_fil_tr_strogo_vyshe_pary_i_v_R1_i_v_R2(sh1, sh2, dop):
    v = {"dolya_nochi": 0.5, "t_R1": 5.0, "t_R2": 5.0, "sharpe_R1": sh1, "sharpe_R2": sh2}
    assert ST.dopusk_s5(v, para=(1.0, 1.0))[0] == dop
    assert ST.dopusk_s5(v)[0] == 1                                           # без пары правило фильтра не применяется


# ---------- ночной разрыв ----------

GAP = [0.0, 0.010, 0.012, 0.03, 0.04, 0.05]        # разрыв закрытие→открытие первого бара дней 1…6 (день 1 — первый бар ряда: не считается)


def rynok_nochi(vnutri=None, god=2021):
    """6 дней по 2 бара (10:00, 11:00); внутри дня цена плоская; позиция 1 с бара 11:00 дня 1 до открытия дня 6 (выход в открытие).
    `vnutri` — {день: разрыв между барами этого дня при позиции} (внутридневной разрыв: в n не входит)."""
    vnutri = vnutri or {}
    vr, o, c, c0 = [], [], [], 100.0
    for d, g in enumerate(GAP):
        den = pd.Timestamp(f"{god}-03-01") + pd.Timedelta(days=d)
        o1 = c0 * np.exp(g)
        o2 = o1 * np.exp(vnutri.get(d, 0.0))
        vr += [den + pd.Timedelta(hours=10), den + pd.Timedelta(hours=11)]
        o += [o1, o2]
        c += [o1, o2]
        c0 = o2
    poz = np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], float)
    b = C4.kadry(vr, o, c)
    return C4.rynok_iz({"A": b}), b, poz


def rez_nochi(vnutri=None, god=2021):
    r, b, poz = rynok_nochi(vnutri, god)
    d = E.v_dni(b, poz)
    d.insert(0, "ticker", "A")
    return r, {"dni": d, "pozicii": pd.DataFrame({"ticker": "A", "vremya": b["vremya"].to_numpy(), "poz": poz})}


OKNA_N = {"R": (pd.Timestamp("2021-03-01"), pd.Timestamp("2021-03-06")), "R1": (pd.Timestamp("2021-03-01"), pd.Timestamp("2021-03-03")),
          "R2": (pd.Timestamp("2021-03-04"), pd.Timestamp("2021-03-06"))}


def t_ruchnoj(x):
    return np.mean(x) / np.std(x, ddof=1) * sqrt(len(x))


def test_nochnaya_dolya_ruchnoj_primer_poz_predydushchego_bara():
    r, rez = rez_nochi()
    n = PK.nochnaya_dolya(r, rez, OKNA_N)
    g = sum(GAP[1:])                                                          # n = poz[t−1]·ln(open[t]/close[t−1]) = разрыв дня; Σ = 0,15
    assert n["dolya"] == pytest.approx(g / (g - 2 * KOM), rel=1e-12)          # Σ net = Σ разрывов − вход − выход (внутри дня цена плоская)
    assert n["t_R1"] == pytest.approx(t_ruchnoj(GAP[1:3]), rel=1e-12) and n["t_R2"] == pytest.approx(t_ruchnoj(GAP[3:]), rel=1e-12)
    assert t_ruchnoj(GAP[1:3]) == pytest.approx(11.0) and t_ruchnoj(GAP[3:]) == pytest.approx(0.04 / 0.01 * sqrt(3))   # ручные числа


def test_nochnaya_dolya_vyhod_po_otkrytiyu_den_6_schitaetsya_poz_t_minus_1():
    """День 6: позиция 0 с первого бара (выход по открытию), но разрыв ночи 0,05 достался позиции с вечера — он в n (poz[t] дал бы 0)."""
    r, rez = rez_nochi()
    n_dni = PK.nochnoj_razryv(r, rez["pozicii"])
    assert n_dni["n"].tolist() == pytest.approx(GAP[1:]) and len(n_dni) == 5
    assert n_dni["den"].iloc[-1] == pd.Timestamp("2021-03-06")


def test_nochnaya_dolya_vnutridnevnoj_razryv_ne_vhodit_v_n_no_vhodit_v_net():
    r, rez = rez_nochi({2: 0.07})                                            # день 3: разрыв 0,07 между барами 10:00 и 11:00 при позиции
    n = PK.nochnaya_dolya(r, rez, OKNA_N)
    assert PK.nochnoj_razryv(r, rez["pozicii"])["n"].tolist() == pytest.approx(GAP[1:])
    assert n["dolya"] == pytest.approx(sum(GAP[1:]) / (sum(GAP[1:]) + 0.07 - 2 * KOM), rel=1e-12)
    assert n["t_R1"] == pytest.approx(t_ruchnoj(GAP[1:3]), rel=1e-12)


def test_nochnaya_dolya_t_nan_pri_odnom_znachenii_i_pri_odinakovyh():
    r, rez = rez_nochi()
    assert np.isnan(PK.t_nochi(pd.DataFrame({"den": [pd.Timestamp("2021-03-02")], "n": [0.01]}), OKNA_N["R"]))
    odin = pd.DataFrame({"den": pd.to_datetime(["2021-03-02", "2021-03-03"]), "n": [0.01, 0.01]})
    assert np.isnan(PK.t_nochi(odin, OKNA_N["R"]))
    assert not np.isnan(PK.nochnaya_dolya(r, rez, OKNA_N)["t_R1"])


def test_nochnaya_dolya_trebuet_pozicii():
    r, rez = rez_nochi()
    with pytest.raises(PK.Otkaz):
        PK.nochnaya_dolya(r, dict(rez, pozicii=None), OKNA_N)


# ---------- строки реестра, пул карточки, правило фильтра, файл допуска ----------

SHA = "a" * 64
OKNA_R = {"R": (pd.Timestamp("2015-01-01"), pd.Timestamp("2021-12-31")), "R1": (pd.Timestamp("2015-01-01"), pd.Timestamp("2018-12-31")),
          "R2": (pd.Timestamp("2019-01-01"), pd.Timestamp("2021-12-31"))}


def op6(otkl):
    return V.normalizovat({"strategiya": "S6", "tf": "M10", "storony": "long", "otkl_atr": otkl})


def op5(**kw):
    return V.normalizovat({"strategiya": "S5", "tf": "H1", "storony": "long", **kw})


def v_reestr(papka, op, nomer, kartochka="T9", sha=SHA, r1=1.2, r2=1.2, r=1.5, vhodov=300):
    RE.dopisat({"krug": 9, "kartochka": kartochka, "nomer_v_kartochke": nomer, "strategiya": op["strategiya"], "hash": V.hash_opisaniya(op),
                "opisanie": RE.kanon_json(op), "sha_koda": sha, "R1_sharpe_ew": r1, "R2_sharpe_ew": r2, "R_sharpe_ew": r, "R_vhodov": vhodov}, papka)


def kartochka(papka_kart, varianty):
    Path(papka_kart).mkdir(exist_ok=True)
    k = {"v": 1, "kartochka": "T9", "krug": 9, "dopusk": [], "varianty": [dict(nomer=n, opisanie=o, **kw) for n, o, kw in varianty]}
    (Path(papka_kart) / "T9_varianty.json").write_text(json.dumps(k), encoding="utf-8")


def zagotovki(tmp_path):
    vyzovy = []
    dni, sd = tablica_dnej(7, pd.bdate_range("2014-12-01", "2022-01-05")), sdelki_100(2)
    rynok = {"stavka": stavka("2014-11-01", "2022-02-01"), "bumagi": BUM}

    def zagruzit(rezhim, tf, kesh=True, puti=None):
        vyzovy.append(rezhim)
        return rynok
    dannye = SimpleNamespace(sha_koda=lambda: SHA, OKNA=OKNA_R, zagruzit=zagruzit)
    dvizhok = SimpleNamespace(poschitat=lambda r, op, s_poziciyami=False: {"dni": dni, "sdelki": sd})
    return dannye, dvizhok, vyzovy


def test_vyschitat_pul_po_hasham_karty_tekushchij_sha_dopusk_d018_i_tolko_razrabotka(tmp_path):
    papka, kart = tmp_path / "cel", tmp_path / "kart"
    a, b, c, d = op6(0.5), op6(0.6), op6(0.7), op6(0.8)
    v_reestr(papka, a, 1)
    v_reestr(papka, b, 2, r=0.9)                          # R ≤ 1,0 — не прошёл допуск Д-018
    v_reestr(papka, c, 3, sha="b" * 64)                   # строка другого sha_koda
    v_reestr(papka, d, 4, kartochka="Z")                  # записана под другой карточкой: пул — по хэшам, а не по полю kartochka
    kartochka(kart, [(1, a, {}), (2, b, {}), (3, c, {}), (4, d, {})])
    dannye, dvizhok, vyzovy = zagotovki(tmp_path)
    stroki = ST.vyschitat("T9", papka, kart, dannye=dannye, dvizhok=dvizhok, pokaz=PK)
    assert [s["nomer_v_kartochke"] for s in stroki] == [1, 4] and [s["nomer"] for s in stroki] == [1, 4]
    assert {s["hash_originala"] for s in stroki} == {V.hash_opisaniya(a), V.hash_opisaniya(d)}
    assert set(vyzovy) == {"razrabotka"}                  # режим проверки не запрашивался
    put = ST.put_dopuska("T9", papka)
    ST.zapisat(stroki, put)
    assert ST.sverit(stroki, put) == [] and [r["nomer"] for r in RE.chitat_csv(put)] == ["1", "4"]
    isporcheno = [dict(s, SS=s["SS"] + 1e-3) if i == 0 else s for i, s in enumerate(stroki)]
    assert any("SS" in p for p in ST.sverit(isporcheno, put)) and ST.sverit(stroki, tmp_path / "net.csv")


def test_vyschitat_otkaz_bez_strok_i_bez_karty(tmp_path):
    papka, kart = tmp_path / "cel", tmp_path / "kart"
    a = op6(0.5)
    v_reestr(papka, a, 1, r=0.9)
    kartochka(kart, [(1, a, {})])
    dannye, dvizhok, _ = zagotovki(tmp_path)
    with pytest.raises(ST.OtkazStress):
        ST.vyschitat("T9", papka, kart, dannye=dannye, dvizhok=dvizhok, pokaz=PK)
    with pytest.raises(ST.OtkazStress):
        ST.vyschitat("netakoj", papka, kart, dannye=dannye, dvizhok=dvizhok, pokaz=PK)


def test_para_bez_polya_net_v_reestre_otkaz_komandy(tmp_path):
    papka, kart = tmp_path / "cel", tmp_path / "kart"
    para, s = op5(), op5(filtr_obem=2.0)
    v_reestr(papka, s, 2)                                  # строки пары (№ 1) в реестре нет
    kartochka(kart, [(1, para, {}), (2, s, {"para_bez_polya": 1})])
    dannye, dvizhok, _ = zagotovki(tmp_path)
    with pytest.raises(ST.OtkazStress, match="пары 1"):
        ST.vyschitat("T9", papka, kart, dannye=dannye, dvizhok=dvizhok, pokaz=PK)
    kartochka(kart, [(2, s, {"para_bez_polya": 7})])      # пары нет и в самой карточке
    with pytest.raises(ST.OtkazStress, match="пары 7"):
        ST.vyschitat("T9", papka, kart, dannye=dannye, dvizhok=dvizhok, pokaz=PK)


@pytest.mark.parametrize("sh1, sh2, dop", [(1.3, 1.3, 1), (1.2, 1.3, 0), (1.3, 1.2, 0)])
def test_stroka_s5_s_para_bez_polya_sharpy_iz_reestra_strogo_vyshe_v_obeih_polovinah(tmp_path, sh1, sh2, dop):
    papka, kart = tmp_path / "cel", tmp_path / "kart"
    para, s = op5(), op5(filtr_obem=2.0)
    v_reestr(papka, para, 1, r1=1.2, r2=1.2)
    v_reestr(papka, s, 2, r1=sh1, r2=sh2)
    kartochka(kart, [(1, para, {}), (2, s, {"para_bez_polya": 1})])
    kart_ = ST.PR.chitat_kartochku("T9", kart)
    vse = ST.varianty_v_reestre(kart_, RE.chitat(papka), SHA, V)
    r, rez = rez_nochi(god=2017)
    okna = {"R": (pd.Timestamp("2017-03-01"), pd.Timestamp("2017-03-06")), "R1": (pd.Timestamp("2017-03-01"), pd.Timestamp("2017-03-03")),
            "R2": (pd.Timestamp("2017-03-04"), pd.Timestamp("2017-03-06"))}
    z = ST._stroka(vse[1], {e["nomer_v_kartochke"]: e for e in vse}, r, SimpleNamespace(poschitat=lambda *a, **k: rez), PK, okna)
    assert z["para_bez_polya"] == 1 and (z["sharpe_pary_R1"], z["sharpe_pary_R2"]) == (1.2, 1.2) and (z["sharpe_R1"], z["sharpe_R2"]) == (sh1, sh2)
    assert z["dolya_nochi"] > 0.9 and z["t_R1"] > 10 and z["t_R2"] > 6                  # ночная опора есть: решает только правило фильтра
    assert z["dopushchen_d9"] == dop and (dop == 1) == (z["prichina"] == "")
