"""Ц17е: проводка полей круга 12 (C_KONTRAKT_DOP5.md, разделы 2–5, 9) — сквозные тесты на синтетическом `rynok`, настоящие модули.

Каталог кода — `C_DIAP_SKRIPTY` (мутации подкладываются в копию каталога): маска только базе; отбор по ряду с `top_n`; бумажный прогон
с весом; вес до `vtoroe`; `chast_vyhod` после `stop_pct`; `tf_sobytij` передан второму правилу. Ручные события — подмена `c_signaly.sobytiya`
(как в `test_c_posle`); случайный рынок — настоящие события.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SK = os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap")
sys.path.insert(0, SK)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_chast as CH  # noqa: E402
import c_dvizhok as D  # noqa: E402
import c_dvojniki as DJ  # noqa: E402
import c_ispolnenie as E  # noqa: E402
import c_otbor as O  # noqa: E402
import c_otbor_bumag as OB  # noqa: E402
import c_posle as P  # noqa: E402
import c_predel_dnya as PD  # noqa: E402
import c_signaly as S  # noqa: E402
import c_variant as V  # noqa: E402
import c_ves_atr as VA  # noqa: E402
import test_c_c4 as C4  # noqa: E402

SLOTY, NDNEI, BUM = 54, 75, list("ABCDEF")
OTB = {"shag": "mesyac", "okno_mes": None, "min_mes": 1, "porog": 0.0}
VES5 = {"dnej": 5, "predel": None}
S5B = {"strategiya": "S5", "tf": "M10", "rezhim": "proboj", "storony": "long", "okno_vhoda": ["11:00", "17:50"], "filtr_obem": 1.0,
       "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:30", "vyhod_uroven": False, "podtverzhdenie": True, "urovni": ["R1"]}
CHAST5 = {"opisanie": {k: v for k, v in S5B.items() if k not in ("strategiya", "tf")} | {"cel_atr": 0.5}, "ves_pervogo": 0.5}
VT6 = {"storony": "long", "otkl_atr": 1.0, "filtr_obem": 1.0, "filtr_rynok": "vyshe", "okno_vhoda": ["10:00", "17:00"], "rezhim": "otskok",
       "perenos": False, "vremya_vyhoda": "18:00", "vwap": "den", "vyhod_uroven": True}
S6B = {"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "okno_vhoda": ["11:00", "17:00"], "otkl_atr": 0.5, "filtr_obem": 1.0,
       "top_n": 3, "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:00", "vhod_s": "18:00", "vyhod_uroven": False,
       "vyhod_okno": ["10:00", "10:30"], "vtoroe": {"opisanie": VT6, "ves_pervogo": 1.0}}
F1007 = {**S5B, "otbor_bumag": OTB, "ves_atr": VES5, "vtoroe": CHAST5}
F1104 = {**S6B, "tf_sobytij": "M30", "vtoroe": {"opisanie": {**VT6, "top_n": 2}, "ves_pervogo": 1.0}, "chast_vyhod": {"cel_atr": 0.3, "dolya": 0.5}}
F1105 = {**S6B, "otbor_bumag": {"shag": "mesyac", "okno_mes": 3, "min_mes": 1, "top_k": 4}}
FORMY = {"1007": F1007, "1104": F1104, "1105": F1105}


@pytest.fixture(autouse=True)
def _svoi_moduli(monkeypatch):
    for imya, m in (("c_variant", V), ("c_signaly", S), ("c_ispolnenie", E), ("c_dvizhok", D), ("c_otbor", O), ("c_posle", P),
                    ("c_otbor_bumag", OB), ("c_ves_atr", VA), ("c_chast", CH), ("c_predel_dnya", PD)):
        monkeypatch.setitem(sys.modules, imya, m)


# ---------- синтетика ----------

def vremya(dni):
    return [d + pd.Timedelta(hours=10, minutes=10 * i) for d in dni for i in range(SLOTY)]


def lenta(vr, o, h, l, c, v, atr=2.0, **extra):
    d = C4.kadry(vr, o, c, atr=atr, volume=v, **extra)
    d["high"], d["low"] = h, l
    return d


def kolonki(o, h, l, c, v):
    """Производные столбцы: ATR(5) и уровни дня D — по дням строго раньше D; VWAP — накопленный в дне до бара включительно."""
    n = len(o) // SLOTY
    O_, H_, L_, C_, V_ = (a.reshape(n, SLOTY) for a in (o, h, l, c, v))
    dh, dl, dc = H_.max(1), L_.min(1), C_[:, -1]
    pc, ph, pl = np.r_[np.nan, dc[:-1]], np.r_[np.nan, dh[:-1]], np.r_[np.nan, dl[:-1]]
    tr = np.fmax(np.fmax(dh - dl, np.abs(dh - pc)), np.abs(dl - pc))
    tr[0] = np.nan
    atr = np.full(n, np.nan)
    for d in range(6, n):
        atr[d] = np.mean(tr[d - 5:d])
    p = (ph + pl + pc) / 3.0
    vw = np.cumsum(C_ * V_, axis=1) / np.cumsum(V_, axis=1)
    rep = lambda x: np.repeat(x, SLOTY)  # noqa: E731
    return {"atr": rep(atr), "R1": rep(2 * p - pl), "S1": rep(2 * p - ph), "vwap_den": vw.ravel()}


def ceny(seed, ot=None, seed2=None):
    """{бумага: (o, h, l, c, v)}; с `ot` — все бары с индекса `ot` заменены другими (порча цен и объёмов)."""
    rng, n, res = np.random.default_rng(seed), NDNEI * SLOTY, {}
    rng2 = np.random.default_rng(seed2)
    for t in BUM:
        mu = rng.choice([-1.0, 1.0]) * 0.00003
        c, v = 100.0 * np.exp(np.cumsum(rng.normal(mu, 0.003, n))), 1000.0 * rng.uniform(0.5, 2.5, n)
        if ot is not None:
            c[ot:] = 100.0 * np.exp(np.cumsum(rng2.normal(0.0, 0.02, n - ot)))
            v[ot:] = 1000.0 * rng2.uniform(0.1, 5.0, n - ot)
        o = np.r_[100.0, c[:-1]]
        res[t] = (o, np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.001, n))), np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.001, n))), c, v)
    return res


def rynok_cen(d):
    vr = vremya(pd.bdate_range("2021-03-01", periods=NDNEI))
    dfs = {t: lenta(vr, o, h, l, c, v, **kolonki(o, h, l, c, v)) for t, (o, h, l, c, v) in d.items()}
    r = C4.rynok_iz(dfs)
    r["tf"] = "M10"
    return r


def schet_sluchajnyj(op, d):
    return D.poschitat(rynok_cen(d), op, s_poziciyami=True)


def poz_bumagi(rez, t):
    return rez["pozicii"].query("ticker == @t")["poz"].to_numpy()


# ---------- порча цен после T не меняет отбор и позиции до T ----------

@pytest.mark.parametrize("imya", sorted(FORMY))
def test_porcha_cen_posle_T_ne_menyaet_otbor_i_pozicii_do_T(imya):
    op, T = FORMY[imya], 45 * SLOTY + 20
    a, b = schet_sluchajnyj(op, ceny(7)), schet_sluchajnyj(op, ceny(7, T, 99))
    den_T = pd.bdate_range("2021-03-01", periods=NDNEI)[45]
    if imya != "1104":                                                  # у 1104 отбора бумаг нет: проверяются только позиции
        ta, tb = a["sluzhebnoe"]["otbor_bumag"], b["sluzhebnoe"]["otbor_bumag"]
        ran, ranb = ta[ta["period_s"] <= den_T].reset_index(drop=True), tb[tb["period_s"] <= den_T].reset_index(drop=True)
        pd.testing.assert_frame_equal(ran, ranb)
        assert len(ran) > 0 and (imya == "1007" or (~ran["dopushchena"]).any())   # отбор что-то снимает (не пустой тест)
        assert not ta.reset_index(drop=True).equals(tb.reset_index(drop=True))   # после T таблица иная: порча видна
    pa, pb = a["pozicii"], b["pozicii"]
    do_T = pa["vremya"] <= pa["vremya"].unique()[T]
    assert do_T.sum() > 0 and (pa["poz"][do_T] != 0).any()
    np.testing.assert_array_equal(pa["poz"][do_T].to_numpy(), pb["poz"][do_T].to_numpy())
    assert not np.array_equal(pa["poz"][~do_T].to_numpy(), pb["poz"][~do_T].to_numpy())


# ---------- ручные события: запрет отбора ----------

def lenta_ruchnaya(n_dnej, half=1.0, kuski=None):
    """n_dnej дней по 54 бара; цена 100; high/low = 100 ± half (число или массив по дням); kuski: {индекс бара: (open, close)}."""
    n = n_dnej * SLOTY
    o, c = np.full(n, 100.0), np.full(n, 100.0)
    for i, (x, y) in (kuski or {}).items():
        o[i], c[i] = x, y
    hf = np.repeat(np.broadcast_to(np.asarray(half, float), (n_dnej,)), SLOTY)
    vr = vremya(pd.bdate_range("2021-03-01", periods=n_dnej))
    return lenta(vr, o, np.maximum(100.0 + hf, np.maximum(o, c)), np.minimum(100.0 - hf, np.minimum(o, c)), c, 1000.0, vwap_den=100.0)


def schet(monkeypatch, dfs, op, spec, dopusk=None):
    """spec: {начало окна входа правила: {бумага: {индекс бара: (знак, сила)}}}; `dopusk` — подмена допуска отбора (маска вручную)."""
    r = C4.rynok_iz(dfs)
    r["tf"] = "M10"
    tab = {(id(r["bary"][tk]), okno): C4.ev(len(r["bary"][tk]), sp) for okno, po in spec.items() for tk, sp in po.items()}
    monkeypatch.setattr(S, "sobytiya", lambda bary, op_k: tab.get((id(bary), op_k["okno_vhoda"][0]), C4.ev(len(bary))))
    if dopusk is not None:
        monkeypatch.setattr(OB, "dopusk", lambda net, dni, ob: dopusk(net, dni))
    rez = D.poschitat(r, op, s_poziciyami=True)
    return r, {t: poz_bumagi(rez, t) for t in r["bumagi"]}, rez


def zapret(*pary):
    def f(net, dni):
        m = pd.DataFrame(True, index=pd.DatetimeIndex(dni), columns=list(net.columns))
        for t, den in pary:
            m.loc[den, t] = False
        return m, pd.DataFrame({"period_s": [], "ticker": [], "summa": [], "dopushchena": []})
    return f


OP2 = {"strategiya": "S6", "tf": "M10", "perenos": True, "derzhat_dnej": 2, "vremya_vyhoda": "10:00", "vyhod_uroven": False, "storony": "long",
       "okno_vhoda": ["16:00", "18:00"], "otbor_bumag": OTB,
       "vtoroe": {"opisanie": {"perenos": False, "vremya_vyhoda": "18:00", "vyhod_uroven": False, "okno_vhoda": ["12:00", "17:00"],
                               "storony": "long"}, "ves_pervogo": 1.0}}


def dfs4(bumagi="ABC"):
    return {t: lenta_ruchnaya(4) for t in bumagi}


def test_zapret_otbora_na_oba_pravila_i_ne_zakryvaet_poziciyu(monkeypatch):
    D2, e = "2021-03-02", 54 + 20
    spec = {"16:00": {"A": {47: (1, 1.0)}, "B": {e: (1, 1.0)}}, "12:00": {"C": {e: (1, 1.0)}}}
    _, poz, _ = schet(monkeypatch, dfs4(), OP2, spec, zapret(("B", D2), ("C", D2)))
    assert not poz["B"].any() and not poz["C"].any()               # база и второе правило сняты одной маской
    assert (poz["A"][54:108] == 1).all()                           # открытая раньше позиция A живёт весь день запрета (B, C — не A)
    _, poz, _ = schet(monkeypatch, dfs4(), OP2, spec, zapret(("A", D2)))
    assert (poz["A"][54:108] == 1).all()                           # запрет самой A в день D2 не закрывает её позицию
    assert poz["B"][e + 1] == 1 and poz["C"][e + 1] == 1           # контроль: без запрета оба входят


def test_mesto_top_n_ne_zanyato_snyatym_sobytiem(monkeypatch):
    op = {"strategiya": "S6", "tf": "M10", "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:00", "vyhod_uroven": False,
          "storony": "long", "okno_vhoda": ["16:00", "18:00"], "top_n": 1, "otbor_bumag": OTB}
    spec = {"16:00": {"A": {30: (1, 5.0)}, "B": {30: (1, 1.0)}}}
    _, poz, _ = schet(monkeypatch, dfs4("AB"), op, spec, zapret(("A", "2021-03-01")))
    assert poz["B"][31] == 1 and not poz["A"].any()                # сильное, но снятое событие A места не заняло
    _, poz, _ = schet(monkeypatch, dfs4("AB"), op, spec, zapret())
    assert poz["A"][31] == 1 and not poz["B"].any()                # контроль: без запрета место берёт A


# ---------- таблица отбора = независимый счёт бумажного прогона ----------

def net_tablica(rez, dni):
    return rez["dni"].pivot(index="den", columns="ticker", values="net").reindex(index=dni).fillna(0.0)


def test_bumazhnyj_progon_bez_top_n_i_bez_vesa():
    r = rynok_cen(ceny(11))
    tab = D.poschitat(r, {**S6B, "top_n": 1, "otbor_bumag": OTB, "ves_atr": VES5})["sluzhebnoe"]["otbor_bumag"]   # top_n давит (замер: 7 → 6 входов)
    bumazhnyj = {k: v for k, v in S6B.items() if k != "top_n"}       # у второго правила `top_n` нет и в S6B
    net = net_tablica(D.poschitat(r, bumazhnyj), r["dni"])
    _, zhdem = OB.dopusk(net, r["dni"], OTB)
    assert len(tab) > 0
    pd.testing.assert_frame_equal(tab.reset_index(drop=True), zhdem.reset_index(drop=True))
    for lishnee in ({"top_n": 1}, {"ves_atr": VES5}):             # ошибки «top_n остаётся» и «вес в бумажном прогоне» дали бы другой ряд
        assert not np.allclose(net.to_numpy(), net_tablica(D.poschitat(r, {**bumazhnyj, **lishnee}), r["dni"]).to_numpy())


# ---------- порядок шагов, вес, предел дня ----------

def test_poryadok_shagov_3a_stop_4a_predel_dnya_plecho(monkeypatch):
    zhurnal = []

    def shpion(modul, imya, nazv):
        staroe = getattr(modul, imya)
        monkeypatch.setattr(modul, imya, lambda *a, **k: (zhurnal.append(nazv), staroe(*a, **k))[1])
    for modul, imya, nazv in ((CH, "primenit", "3a"), (P, "stop", "4"), (VA, "primenit", "4a"), (PD, "primenit", "5"), (D, "_plecho", "6")):
        shpion(modul, imya, nazv)
    op = {**{k: v for k, v in S6B.items() if k != "vtoroe"}, "chast_vyhod": {"cel_atr": 0.3, "dolya": 0.5}, "stop_pct": 5.0, "ves_atr": VES5,
          "predel_ubytka_dnya_pct": 1.0}
    D.poschitat(C4.rynok_iz({t: lenta_ruchnaya(10) for t in "AB"}) | {"tf": "M10"}, op)
    assert [x for i, x in enumerate(zhurnal) if i == 0 or x != zhurnal[i - 1]] == ["3a", "4", "4a", "5", "6"], zhurnal   # стоп — по бумагам


def zhdem_ves(plain, r, ves):
    w, idn = VA.vesa(r, ves), r["bary"]["A"]["i_dnya"].to_numpy()
    zh = plain.copy()
    for s, L in zip(*P.otrezki(plain)):
        zh[s:L + 1] *= w["A"].to_numpy()[idn[s]]
    return zh, w


def test_ves_odin_na_otrezok_itogovoj_pozicii_vtoroe_vtoroe_ne_vzveshivaetsya_otdelno(monkeypatch):
    po_dnyam = [1.0] * 7 + [4.0] + [1.0] * 4                        # D8 — широкий день: вес D9 иной, чем вес D8
    dfs = {"A": lenta_ruchnaya(12, po_dnyam), "B": lenta_ruchnaya(12, 2.0)}
    op = {"strategiya": "S6", "tf": "M10", "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:30", "vyhod_uroven": False,
          "storony": "long", "okno_vhoda": ["11:00", "17:00"],
          "vtoroe": {"opisanie": {"perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:00", "vyhod_uroven": False,
                                  "okno_vhoda": ["10:00", "17:00"], "storony": "long"}, "ves_pervogo": 1.0}}
    spec = {"11:00": {"A": {7 * SLOTY + 30: (1, 1.0)}}, "10:00": {"A": {8 * SLOTY + 1: (1, 1.0)}}}
    r, plain, _ = schet(monkeypatch, dfs, op, spec)
    _, vzv, _ = schet(monkeypatch, dfs, {**op, "ves_atr": VES5}, spec)
    zh, w = zhdem_ves(plain["A"], r, VES5)
    d8, d9 = w["A"].iloc[7], w["A"].iloc[8]
    assert abs(d8 - d9) > 0.1 and len(P.otrezki(plain["A"])[0]) == 1   # один сквозной отрезок D8 → D10, веса дней разные
    np.testing.assert_allclose(vzv["A"], zh, atol=1e-12)
    assert vzv["A"][8 * SLOTY + 10] == pytest.approx(d8)             # вся позиция — вес дня первого бара (D8), а не D9


def test_predel_dnya_po_vzveshennym_pozitsiyam(monkeypatch):
    dfs = {"A": lenta_ruchnaya(10, 1.0, {7 * SLOTY + 45: (100.0, 99.2), **{7 * SLOTY + i: (99.2, 99.2) for i in range(46, 54)}}),
           "B": lenta_ruchnaya(10, 2.0)}
    op = {"strategiya": "S6", "tf": "M10", "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:00", "vyhod_uroven": False,
          "storony": "long", "okno_vhoda": ["12:00", "17:00"], "predel_ubytka_dnya_pct": 0.058}
    spec = {"12:00": {"A": {7 * SLOTY + 30: (1, 1.0)}}}
    a, b = 7 * SLOTY + 46, 8 * SLOTY
    _, bez, _ = schet(monkeypatch, dfs, op, spec)
    assert (bez["A"][a:b] == 1).all()                                # без веса порог не достигнут
    r, s_vesom, _ = schet(monkeypatch, dfs, {**op, "ves_atr": VES5}, spec)
    w = VA.vesa(r, VES5)["A"].iloc[7]
    assert w == pytest.approx(4 / 3) and (s_vesom["A"][7 * SLOTY + 31:7 * SLOTY + 46] == pytest.approx(w))
    assert not s_vesom["A"][a:b].any()                              # со взвешенной позицией убыток дня дошёл до порога


# ---------- tf_sobytij: база — по закрытию блока, второе правило — на 10 минутах ----------

def test_tf_sobytij_baza_po_zakrytiyu_poluchasa_vtoroe_pravilo_na_10_minutah():
    op = {"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "okno_vhoda": ["11:00", "17:00"], "otkl_atr": 0.5,
          "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:00", "vyhod_uroven": False,
          "vtoroe": {"opisanie": {"storony": "long", "otkl_atr": 1.0, "okno_vhoda": ["10:00", "17:00"], "rezhim": "otskok", "perenos": False,
                                  "vremya_vyhoda": "18:00", "vwap": "den", "vyhod_uroven": False}, "ves_pervogo": 1.0}}
    dfs = {"A": lenta_ruchnaya(2, 1.0, {7: (100.0, 101.5), 8: (101.5, 101.5)}), "B": lenta_ruchnaya(2, 1.0, {12: (100.0, 97.0)})}
    r = C4.rynok_iz(dfs)
    r["tf"] = "M10"
    pz = lambda o: {t: poz_bumagi(D.poschitat(r, o, s_poziciyami=True), t) for t in "AB"}  # noqa: E731
    m30, m10 = pz({**op, "tf_sobytij": "M30"}), pz(op)
    assert m10["A"][8] == 1 and m30["A"][8] == 0 and m30["A"][9] == 1      # зона на 11:10; закрытие блока 11:20 — вход с 11:30
    assert m30["B"][13] == 1 and m10["B"][13] == 1                         # второе правило — по 10-минутному бару 12:00, блок не нужен


# ---------- razmer = s у движка = умножить × s ----------

@pytest.mark.parametrize("pole", ["otbor_bumag", "ves_atr", "chast_vyhod", "tf_sobytij", "1007"])
def test_razmer_s_ravno_umnozhit_na_s_dlya_kazhdogo_polya(pole):
    baza = {**S6B, "top_n": None, "vtoroe": None}
    baza.pop("vtoroe")
    polya = {"otbor_bumag": {"otbor_bumag": OTB}, "ves_atr": {"ves_atr": VES5}, "chast_vyhod": {"chast_vyhod": {"cel_atr": 0.3, "dolya": 0.5}},
             "tf_sobytij": {"tf_sobytij": "M30"}}
    op = F1007 if pole == "1007" else {**baza, **polya[pole]}
    r = rynok_cen(ceny(5))
    odin, polovina = D.poschitat(r, op), D.poschitat(r, {**op, "razmer": 0.5})
    assert odin["dni"]["vhody"].sum() > 5 and odin["dni"]["net"].abs().sum() > 0
    zhdem, est = DJ.umnozhit(odin["dni"], 0.5), polovina["dni"]
    for k in ("net", "eksp", "oborot", "komissiya"):
        np.testing.assert_allclose(est[k].to_numpy(), zhdem[k].to_numpy(), rtol=1e-9, atol=1e-12, err_msg=k)
    np.testing.assert_array_equal(est["vhody"].to_numpy(), zhdem["vhody"].to_numpy())


# ---------- без полей круга 12 — побитно прежнее ----------

# отпечатки (sha256 побайтно по dni, sdelki, pozicii) посчитаны кодом коммита f41564cfc (до круга 12) на данных `ceny(3)`
OTPECHATKI = {"s5_vtoroe": "75b0a8b7182a18f2b15e0c7beee0f3a3e72998d67a47c47e162ae93aa2ae358b",
              "s6_stop_predel": "792b21c7efd2dcca4875d67e354190bef65683ee26703a1a958faca7ba22775a",
              "s6_top_n_dopusk": "03430bde95b0b45d36090722a03c252ae9762e844d66c071faf1b0f4e39ddd1b",
              "s6_vtoroe": "1c8fab4e24ee4bf80de67112fe27b6d796d02691b3e187637f2ebea124a640b5"}


def otpechatok(rez):
    import hashlib
    h = hashlib.sha256()
    for k in ("dni", "sdelki", "pozicii"):
        h.update(pd.util.hash_pandas_object(rez[k], index=False).to_numpy().tobytes())
    return h.hexdigest()


OPISANIYA_PREZHNIE = {"s6_vtoroe": S6B, "s6_stop_predel": {**S6B, "vtoroe": None, "stop_pct": 3.0, "predel_nochi": 3, "top_n": None},
                      "s5_vtoroe": {**S5B, "vtoroe": CHAST5}, "s6_top_n_dopusk": {**S6B, "vtoroe": None, "dopusk_bumagi": {"okno_dnej": 20, "porog": 0.0}}}


@pytest.mark.parametrize("imya", sorted(OPISANIYA_PREZHNIE))
def test_bez_polej_kruga_12_pobitno_prezhnee(imya):
    op = {k: v for k, v in OPISANIYA_PREZHNIE[imya].items() if v is not None}
    assert otpechatok(D.poschitat(rynok_cen(ceny(3)), op, s_poziciyami=True)) == OTPECHATKI[imya]
