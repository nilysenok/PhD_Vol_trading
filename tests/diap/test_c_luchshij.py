"""Ц6: пакет «для лучшего варианта» — таблица 17 бумаг, Шарп по годам, бутстрап, без бумаги, вклад сделок, правила словами, сборка md.
Синтетика с известным ответом; в сеть и к настоящим барам тест не ходит. «Мутация» — подложенная ошибка, которую проверка обязана поймать."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import c_dannye as DA  # noqa: E402
import c_pokazateli as PK  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_variant as VA  # noqa: E402
import c_vorota as VO  # noqa: E402
import luchshij_c as LC  # noqa: E402
import luchshij_c_tablicy as TB  # noqa: E402
import luchshij_c_tekst as TX  # noqa: E402

TS = pd.Timestamp
BUM = list(DA.BUMAGI)
STAV = pd.Series(0.05, index=pd.date_range("2014-01-01", "2026-02-03", freq="D"))
NOL = pd.Series(0.0, index=STAV.index)


def sinte_dni(den, seed=1, drift=0.0005, sigma=0.003, tickers=BUM):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame([(t, x) for t in tickers for x in den], columns=["ticker", "den"])
    d["net"] = rng.normal(drift, sigma, len(d))
    d["eksp"], d["vhody"] = 0.2, rng.integers(0, 2, len(d)).astype("int64")
    d["oborot"], d["komissiya"] = 0.0, 0.0
    return d


# ---------- таблица 17 бумаг ----------

def test_srednee_po_17_shoditsya_s_nezavisimym_raschetom_i_pokazatelyami():
    den = pd.bdate_range("2022-01-03", "2022-12-30")
    d = sinte_dni(den)
    okno = (TS("2022-01-01"), TS("2022-12-31"))
    pb, sred = TB.tablica_bumag(d, okno, BUM)
    L = (365) / 365.25
    ozhid = np.mean([d[d.ticker == t]["net"].sum() / L * 100 for t in BUM])
    assert sred["dohodnost_pct"] == pytest.approx(ozhid, abs=1e-9)
    assert len(pb) == 17 and list(pb.index) == BUM
    itog, ok = TB.sverka_srednego(sred, PK.pokazateli(d, STAV, okno, BUM))
    assert ok and max(v[2] for v in itog.values()) < 1e-9
    isporch = dict(PK.pokazateli(d, STAV, okno, BUM), dohodnost_pct=ozhid + 0.01)
    assert not TB.sverka_srednego(sred, isporch)[1]               # расхождение 0,01 пункта ловится


def test_sverka_pustoe_pole_csv_ne_sovpadenie():
    den = pd.bdate_range("2022-01-03", "2022-03-31")
    _, sred = TB.tablica_bumag(sinte_dni(den), (TS("2022-01-01"), TS("2022-03-31")), BUM)
    assert not TB.sverka_srednego(sred, {"dohodnost_pct": ""})[1]


# ---------- Шарп по годам ----------

def _ryad(den, znach):
    d = pd.DataFrame({"ticker": "AFLT", "den": den, "net": znach, "eksp": 0.0, "vhody": 0, "oborot": 0.0, "komissiya": 0.0})
    return d


def test_sharpe_po_godam_izvestnyj_ryad():
    """Ставка 0: Шарп года = mean(r)/std(r, ddof=1)·√(n/L), r = net/17, L = дней года/365,25; 2026 — срез окна (34 дня)."""
    den = pd.bdate_range("2022-01-03", "2026-02-03")
    z = np.where(np.arange(len(den)) % 2 == 0, 0.017, -0.0085)
    okno = (TS("2022-01-01"), TS("2026-02-03"))
    rows = TB.sharpe_po_godam(_ryad(den, z), NOL, okno, BUM, (2022, 2023, 2026))
    for m, (a, b) in zip(rows, [("2022-01-01", "2022-12-31"), ("2023-01-01", "2023-12-31"), ("2026-01-01", "2026-02-03")]):
        sel = (den >= a) & (den <= b)
        r = z[sel] / 17
        L = ((TS(b) - TS(a)).days + 1) / 365.25
        assert m["sharpe_ew"] == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(sel.sum() / L), rel=1e-9)
        assert m["n_dnej"] == sel.sum() and m["dohodnost_pct"] == pytest.approx(r.sum() * 100)


def test_mutaciya_sharpe_goda_po_vsemu_oknu_lovitsya(monkeypatch):
    den = pd.bdate_range("2022-01-03", "2023-12-29")
    z = np.where(den.year == 2022, np.where(np.arange(len(den)) % 2 == 0, 0.02, -0.01), 0.001 * (1 + (np.arange(len(den)) % 3)))
    okno = (TS("2022-01-01"), TS("2023-12-31"))

    def proverka():
        rows = TB.sharpe_po_godam(_ryad(den, z), NOL, okno, BUM, (2022, 2023))
        for m, g in zip(rows, (2022, 2023)):
            r = z[den.year == g] / 17
            assert m["sharpe_ew"] == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(len(r) / (365 / 365.25)), rel=1e-9)
    proverka()
    orig = TB.sharpe_po_godam

    def po_vsemu_oknu(d, st, ok, b, g):                           # мутант: каждому году — Шарп всего окна
        tot = PK.pokazateli(d, st, ok, b)["sharpe_ew"]
        return [dict(m, sharpe_ew=tot) for m in orig(d, st, ok, b, g)]
    monkeypatch.setattr(TB, "sharpe_po_godam", po_vsemu_oknu)
    with pytest.raises(AssertionError):
        proverka()


# ---------- бутстрап ----------

def test_butstrap_vosproizvodim_po_seed_i_zavisit_ot_seed():
    rng = np.random.default_rng(7)
    x = rng.normal(0.001, 0.01, 300)
    a, b, c = TB.butstrap(x, x, 1.0, 5, povtorov=200), TB.butstrap(x, x, 1.0, 5, povtorov=200), TB.butstrap(x, x, 1.0, 6, povtorov=200)
    assert a == b and a != c


def test_butstrap_nulevoe_srednee_dayot_okolo_poloviny():
    x = np.tile([0.01, -0.01], 250)                              # среднее ровно 0
    b = TB.butstrap(x, x, 1.0, 11)
    assert b["prostoj"]["dolya_0"] == pytest.approx(0.5, abs=0.05) and b["blochnyj"]["dolya_0"] == pytest.approx(0.5, abs=0.06)
    assert b["prostoj"]["p5"] < b["prostoj"]["p50"] < b["prostoj"]["p95"]


def test_butstrap_polozhitelnyj_ryad_i_dolya_bolshe_poroga():
    rng = np.random.default_rng(3)
    x = rng.normal(0.01, 0.01, 500)                              # Шарп дневной ≈ 1 → годовой ≫ 1
    b = TB.butstrap(x, x, 2.0, 1)
    assert b["prostoj"]["dolya_0"] > 0.99
    assert b["prostoj"]["dolya_0"] >= b["prostoj"]["dolya_05"] >= b["prostoj"]["dolya_1"]


def test_blochnyj_srednyaya_dlina_bloka_okolo_10():
    idx = TB._indeksy_bloka(np.random.default_rng(2), 300, 600, 10)
    razryvov = (idx[:, 1:] != (idx[:, :-1] + 1) % 600).sum(axis=1).mean()
    assert 600 / 10 * 0.8 < razryvov + 1 < 600 / 10 * 1.2 and idx.min() >= 0 and idx.max() < 600


def test_mutaciya_butstrap_bez_seed_lovitsya(monkeypatch):
    x = np.random.default_rng(7).normal(0.001, 0.01, 200)

    def proverka():
        assert TB.butstrap(x, x, 1.0, 5, povtorov=100) == TB.butstrap(x, x, 1.0, 5, povtorov=100)
    proverka()
    monkeypatch.setattr(np.random, "default_rng", lambda seed=None: np.random.Generator(np.random.PCG64()))
    with pytest.raises(AssertionError):
        proverka()


# ---------- без бумаги ----------

def _odin_zarabatyvaet():
    den = pd.bdate_range("2022-01-03", "2022-12-30")
    rng = np.random.default_rng(5)
    d = sinte_dni(den, seed=5, drift=-0.0003, sigma=0.001)
    d.loc[d.ticker == "AFLT", "net"] = 0.004 + rng.normal(0, 0.001, len(den))
    return d, den


def proverit_bez_bumag():
    d, den = _odin_zarabatyvaet()
    okno = (TS("2022-01-01"), TS("2022-12-31"))
    res = {t: (sh, m, dx) for t, sh, m, dx in TB.bez_bumag(d, NOL, okno, BUM, "S5")}
    L = 365 / 365.25
    ozhid = d[d.ticker != "AFLT"]["net"].sum() / 17 / L * 100         # делитель 17, не 16
    assert res["AFLT"][2] == pytest.approx(ozhid, abs=1e-9)
    assert res["AFLT"][0] <= 0                                          # весь доход у одной бумаги: без неё Шарп ≤ 0
    assert res["SBER"][0] > 0 or res["SBER"][0] != res["AFLT"][0]


def test_bez_bumagi_delitel_17_i_shrap_nepolozhitelen():
    proverit_bez_bumag()


def test_mutaciya_delitel_16_lovitsya(monkeypatch):
    def s_16(dni, stavka, okno, bumagi, t):
        d = dni[dni["ticker"] != t]
        return PK.pokazateli(d, stavka, okno, [b for b in bumagi if b != t])
    monkeypatch.setattr(TB, "_bez_odnoj", s_16)
    with pytest.raises(AssertionError):
        proverit_bez_bumag()


# ---------- вклад сделок ----------

def _sdelki_i_dni():
    den = pd.bdate_range("2022-01-03", "2022-06-30")
    d = sinte_dni(den, seed=9, drift=0.0, sigma=0.0001)
    res = [0.5] + [0.01] * 99
    tk = [BUM[i % 17] for i in range(100)]
    dd = [den[10 + i] for i in range(100)]
    d = d.set_index(["ticker", "den"])
    for t, x, r in zip(tk, dd, res):
        d.loc[(t, x), "net"] = r
    s = pd.DataFrame({"ticker": tk, "vhod": [x + pd.Timedelta(hours=10) for x in dd], "vyhod": [x + pd.Timedelta(hours=12) for x in dd], "rezultat": res})
    return d.reset_index(), s, (TS("2022-01-01"), TS("2022-06-30"))


def proverit_vklad():
    d, s, okno = _sdelki_i_dni()
    v = TB.vklad_sdelok(s, d, STAV, okno, BUM)
    summa = 0.5 + 0.99
    assert v["k1"] == 1 and v["k5"] == 5
    assert v["dolya_1"] == pytest.approx(0.5 / summa) and v["dolya_5"] == pytest.approx((0.5 + 0.04) / summa)
    d1 = d.copy()
    d1.loc[(d1.ticker == BUM[0]) & (d1.den == pd.bdate_range("2022-01-03", periods=11)[10]), "net"] -= 0.5
    assert v["sharpe_bez_luchshej"] == pytest.approx(PK.pokazateli(d1, STAV, okno, BUM)["sharpe_ew"], rel=1e-9)
    assert v["sharpe_bez_luchshej"] != pytest.approx(PK.pokazateli(d, STAV, okno, BUM)["sharpe_ew"])


def test_vklad_sdelok_izvestnyj_otvet():
    proverit_vklad()


def test_vklad_nulevaya_ili_otricatelnaya_summa_dolya_nan():
    d, s, okno = _sdelki_i_dni()
    s["rezultat"] = -s["rezultat"]
    assert math.isnan(TB.vklad_sdelok(s, d, STAV, okno, BUM)["dolya_1"])


def test_mutaciya_luchshie_sdelki_po_vozrastaniyu_lovitsya(monkeypatch):
    real = np.argsort
    monkeypatch.setattr(TB.np, "argsort", lambda a, kind=None: real(-a, kind=kind))   # «лучшие» стали худшими
    with pytest.raises(AssertionError):
        proverit_vklad()


# ---------- правила словами и ширина таблиц ----------

OP_S6 = VA.normalizovat({"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "otkl_atr": 0.4, "filtr_obem": 2.0, "top_n": 3,
                         "okno_vhoda": ["11:00", "17:00"], "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:10", "vyhod_uroven": False,
                         "razmer": 0.79, "vwap": "ned"})
OP_S5 = VA.normalizovat({"strategiya": "S5", "rezhim": "otskok", "urovni": ["S1", "R1"], "podtverzhdenie": False, "stop_atr": 1.5, "maks_barov": 4,
                         "filtr_trend": "po_trendu", "trend_sma": 100, "razmer": 0.25})


def test_pravila_slovami_soderzhat_tochnye_chisla():
    t = "\n".join(TX.pravila_slovami(OP_S6))
    for chto in ("0,4·ATR", "[11:00; 17:00)", "10-минутных", "недели", "2 × средний", "не больше 3 бумаг", "0,79/17", "10:10", "0,05 %", "пробой"):
        assert chto in t, chto
    t5 = "\n".join(TX.pravila_slovami(OP_S5))
    for chto in ("S1, R1", "без подтверждения", "отскок", "1,5 ATR", "после 4 баров", "SMA(100)", "по тренду", "0,25/17", "часовых", "Коротк"):
        assert chto in t5, chto


def test_pravila_menyayutsya_s_polyami():
    a = "\n".join(TX.pravila_slovami(OP_S6))
    b = "\n".join(TX.pravila_slovami(dict(OP_S6, otkl_atr=0.5)))
    assert a != b and "0,5·ATR" in b


def test_tablicy_ne_shire_60_i_61_znak_otkaz():
    d = sinte_dni(pd.bdate_range("2022-01-03", "2022-12-30"))
    pb, sr = TB.tablica_bumag(d, (TS("2022-01-01"), TS("2022-12-31")), BUM)
    st = TX.tablica_bumag(pb, sr)
    assert len(st) == 19 and max(len(x) for x in st) <= 60 and st[-1].startswith("среднее")
    with pytest.raises(ValueError):
        TX.stroka("x" * 61)                                       # мутация «строка 61 знак» ловится
    assert TX.z(-0.001, 2) == "0,00" and TX.z(float("nan")) == "—" and TX.z(1.234) == "1,23"


# ---------- сборка пакета на синтетическом открытии ----------

class FDannye:
    OKNA, PREZHNIE_POPYTKI = DA.OKNA, {"S5": 62, "S6": 74}

    def sha_koda(self):
        return "sha"

    def zagruzit(self, rezhim="razrabotka", tf="H1", kesh=True, puti=None):
        assert rezhim == "razrabotka"                              # сборка пакета режим проверки не открывает
        return {"bumagi": BUM, "tf": tf, "klyuch": "k", "stavka": STAV}

    def stavka(self, rezhim, ryad="osnovnoj", puti=None):
        return STAV


class FDvizhok:
    def __init__(self, dniR):
        self.dniR = dniR

    def poschitat(self, rynok, op, s_poziciyami=False):
        return {"dni": self.dniR[op["strategiya"]]}


def postroit(papka, sdvig_csv=0.0):
    """Реестр, vorota.csv и папки открытий S5 (№ 1) и S6 (№ 2) на синтетике; возвращает FDvizhok."""
    dniR, ops = {}, {"S5": VA.normalizovat({"strategiya": "S5", "razmer": 0.3}), "S6": VA.normalizovat({"strategiya": "S6", "tf": "M10", "razmer": 0.5})}
    denR, denV = pd.bdate_range("2015-01-01", "2021-12-30"), pd.bdate_range("2022-01-03", "2026-02-03")
    for i, s in enumerate(("S5", "S6"), 1):
        dniR[s], dV = sinte_dni(denR, seed=i), sinte_dni(denV, seed=10 + i)
        op, h = ops[s], VA.hash_opisaniya(ops[s])
        pR = PK.pokazateli(dniR[s], STAV, DA.OKNA["R"], BUM)
        r = {"strategiya": s, "hash": h, "opisanie": RE.kanon_json(op), "R_mera": PK.mera(s, pR), "dopushchen": 1, "sha_koda": "sha",
             "R_skos": pR["skos"], "R_kurtosis": pR["kurtosis"], "klyuch_vhodov": "k", **{f"R_{k}": pR[k] for k in RE.POKAZ9}}
        RE.dopisat(r, papka)
        pV = {w: PK.pokazateli(dV, STAV, DA.OKNA[w], BUM) for w in ("V", "V25", "V26")}
        z = {"v": 1, "nomer_otkrytiya": i, "vremya": "x", "nomer": i, "strategiya": s, "hash": h, "sha_koda": "sha", "klyuch_vhodov": "k", "sverka_R": 1,
             "V_sharpe_ew_ryad_dissertacii": 0.1, "V_skos": pV["V"]["skos"], "V_kurtosis": pV["V"]["kurtosis"], "V_mera": PK.mera(s, pV["V"]),
             "V25_mera": PK.mera(s, pV["V25"]), **{f"{w}_{k}": pV[w][k] for w in pV for k in RE.POKAZ9}}
        z["V_dohodnost_pct"] += sdvig_csv
        VO._dopisat_csv(VO.put_vorot(papka), VO.KOLONKI, z)
        d = Path(papka) / "vorota" / str(i)
        d.mkdir(parents=True)
        dV.to_parquet(d / "dni.parquet", index=False)
        (d / "opisanie.json").write_text(RE.kanon_json(op), encoding="utf-8")
        sd = dV[dV.vhody == 1].head(60)
        pd.DataFrame({"ticker": sd.ticker, "vhod": sd.den + pd.Timedelta(hours=10), "vyhod": sd.den + pd.Timedelta(hours=12), "rezultat": sd.net}).to_csv(d / "sdelki.csv", index=False)
    return FDvizhok(dniR)


def sobrat(papka, dv):
    return LC.sobrat(papka, dannye=FDannye(), dvizhok=dv, stavka=STAV)


def test_sobrat_md_i_tablicy_shoditsya_so_srednim_i_shirina(tmp_path):
    dv = postroit(tmp_path)
    fajly, sverki = sobrat(tmp_path, dv)
    assert len(sverki) == 4 and all(x.endswith("— ок") for x in sverki)
    md = fajly["luchshij.md"]
    assert "ПРОСМОТРЫ УСТОЙЧИВОСТИ, не открытия и не варианты" in md and "Не запускалось" in md
    vnutri, mx = False, 0
    for ln in md.split("\n"):
        if ln.startswith("```"):
            vnutri = not vnutri
        elif vnutri:
            mx = max(mx, len(ln))
    assert 0 < mx <= 60
    bum = [r for r in pd.read_csv(__import__("io").StringIO(fajly["luchshij_S5_bumagi.csv"])).to_dict("records") if r["ticker"] == "srednee" and r["okno"] == "V"][0]
    vo = RE.chitat_csv(VO.put_vorot(tmp_path))[0]
    assert bum["dohodnost_pct"] == pytest.approx(float(vo["V_dohodnost_pct"]), abs=1e-6)
    assert not (tmp_path / "ustoj_prosmotry.csv").exists()


def test_sobrat_raskhozhdenie_s_vorota_csv_oshibka(tmp_path):
    dv = postroit(tmp_path, sdvig_csv=0.01)
    with pytest.raises(LC.ErrorSborki, match="РАСХОЖДЕНИЕ"):
        sobrat(tmp_path, dv)


def test_net_otkrytyh_variantov_oshibka(tmp_path):
    dv = postroit(tmp_path)
    VO.put_vorot(tmp_path).write_text("", encoding="utf-8")
    with pytest.raises(LC.ErrorSborki, match="открытых вариантов нет"):
        sobrat(tmp_path, dv)


def test_vypolnit_zapis_i_check_lovit_pravku_fajla(tmp_path):
    dv = postroit(tmp_path)
    kw = {"dannye": FDannye(), "dvizhok": dv, "stavka": STAV}
    assert LC.vypolnit(tmp_path, **kw)[0] == 0 and (tmp_path / "luchshij.md").exists()
    assert LC.vypolnit(tmp_path, proverka=True, **kw)[0] == 0
    p = tmp_path / "luchshij_S6_gody.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("2015", "2016", 1), encoding="utf-8")
    kod, vyv = LC.vypolnit(tmp_path, proverka=True, **kw)
    assert kod == 1 and "luchshij_S6_gody.csv" in vyv[-1]


def test_luchshij_pravilo_konstanta_nomer_s_naimenshej_R_mera(tmp_path):
    postroit(tmp_path)
    import c_otchet as OT
    lo, vo = OT.vybor(RE.chitat(tmp_path), RE.chitat_csv(VO.put_vorot(tmp_path)), "S6")
    assert lo["nomer"] == "2" and vo["nomer_otkrytiya"] == "2"
    assert json.loads(lo["opisanie"])["strategiya"] == "S6"


# ---------- Ц8т: правила словами называют отложенный вход и каждое непустое поле ----------

_V2_S6 = {"rezhim": "proboj", "storony": "long", "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:20", "okno_vhoda": ["10:00", "16:00"],
          "vyhod_uroven": True, "maks_barov": 3, "stop_atr": 1.0, "cel_atr": 2.0, "filtr_obem": 1.5, "filtr_rynok": "vyshe", "rynok_sma": 50,
          "filtr_trend": "protiv", "trend_sma": 200, "filtr_shirina": 2, "vwap": "mes", "otkl_atr": 1.2}
_BAZA_S6 = {"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "perenos": True, "derzhat_dnej": 2, "vhod_s": "18:00",
            "vremya_vyhoda": "10:10", "okno_vhoda": ["11:00", "17:00"], "vyhod_uroven": True, "maks_barov": 5, "stop_atr": 1.5, "cel_atr": 2.5,
            "filtr_obem": 2.0, "filtr_rynok": "po_storone", "rynok_sma": 100, "filtr_trend": "po_trendu", "trend_sma": 50, "top_n": 3, "ves": "1/N",
            "filtr_shirina": 3, "razmer": 0.5, "vwap": "ned", "otkl_atr": 0.4, "vtoroe": {"opisanie": _V2_S6, "ves_pervogo": 0.5}}
_V2_S5 = dict({k: v for k, v in _V2_S6.items() if k not in ("vwap", "otkl_atr")}, urovni=["R1", "R2"], podtverzhdenie=True)
_BAZA_S5 = dict(_BAZA_S6, strategiya="S5", urovni=["S2", "P"], podtverzhdenie=True, vtoroe={"opisanie": _V2_S5, "ves_pervogo": 0.5})
for _k in ("vwap", "otkl_atr"):
    _BAZA_S5.pop(_k)
_BAZA_S5_VYBOR = {"strategiya": "S5", "tf": "H1", "dopusk_bumagi": {"okno_dnej": 60, "porog": 0.0},
                  "vybor": {"kandidaty": [{"stop_atr": 1.0}, {"stop_atr": 2.0}], "po": "bumaga", "okno_dnej": 120, "shag": "mesyac", "kriterij": "sharp"}}
_INOE = {"tf": ["H1", "M10"], "rezhim": ["otskok", "proboj"], "storony": ["obe", "long"], "ves": ["1/17", "1/N"], "filtr_rynok": ["vyshe", "po_storone"],
         "filtr_trend": ["protiv", "po_trendu"], "vwap": ["den", "mes"], "vremya_vyhoda": ["09:35"], "vhod_s": ["17:30"],
         "okno_vhoda": [["12:00", "13:00"]], "urovni": [["P"]], "dopusk_bumagi": [{"okno_dnej": 99, "porog": 7.0}], "vtoroe": [None]}
_SMA_FILTR = {"rynok_sma": "filtr_rynok", "trend_sma": "filtr_trend"}
POLYA_BEZ_PROVERKI = {"v", "strategiya"}  # версия формата и имя стратегии: имя — первое слово текста, версия не правило


def _inoe(imya, x):
    """Другое допустимое для текста значение поля (не равное текущему)."""
    if imya == "vybor":
        return dict(x, okno_dnej=x["okno_dnej"] + 1)
    if imya in _INOE:
        return next(y for y in _INOE[imya] if y != x)
    return (not x) if isinstance(x, bool) else x + 1


def _polya_s_izmeneniem(op):
    """[(поле, текст при изменённом поле)] — внешние поля и поля второго правила (метка `vtoroe.<поле>`)."""
    def nepusto(d, k):  # SMA-длина без включённого фильтра — не правило (текст называет её вместе с фильтром)
        return k not in POLYA_BEZ_PROVERKI and d[k] not in (None, False) and d.get(_SMA_FILTR.get(k, k), 1) is not None
    out = [(k, dict(op, **{k: _inoe(k, v)})) for k, v in op.items() if nepusto(op, k)]
    vt = op.get("vtoroe")
    for k, v in (vt["opisanie"].items() if vt else ()):
        if nepusto(vt["opisanie"], k):
            out.append(("vtoroe." + k, dict(op, vtoroe=dict(vt, opisanie=dict(vt["opisanie"], **{k: _inoe(k, v)})))))
    if vt:
        out.append(("vtoroe.ves_pervogo", dict(op, vtoroe=dict(vt, ves_pervogo=vt["ves_pervogo"] + 1))))
    return out


def proverit_kazhdoe_pole():
    pokryto = set()
    for baza in (_BAZA_S6, _BAZA_S5, _BAZA_S5_VYBOR):
        op = VA.normalizovat(baza)
        isxodnyj = "\n".join(TX.pravila_slovami(op))
        for imya, op2 in _polya_s_izmeneniem(op):
            assert "\n".join(TX.pravila_slovami(op2)) != isxodnyj, f"поле {imya} не названо в тексте правил"
            pokryto.add(imya)
    assert {i for i in pokryto if "." not in i} | POLYA_BEZ_PROVERKI >= TX.POLYA, sorted(TX.POLYA - pokryto)           # все поля описания пройдены
    assert {i[7:] for i in pokryto if i.startswith("vtoroe.")} >= TX.POLYA_VTOROGO - {"v"},"не все поля второго правила"


def test_kazhdoe_nepustoe_pole_opisaniya_daet_frazu():
    proverit_kazhdoe_pole()


def proverit_vhod_s():
    op = VA.normalizovat(_BAZA_S6)
    t = "\n".join(TX.pravila_slovami(op))
    assert "отложенный вход" in t and "vhod_s = 18:00" in t and "не раньше 18:00" in t and "по закрытию бара сигнала" in t
    assert "место «не больше 3 бумаг» занято с бара сигнала" in t and "дня события" in t
    bez = "\n".join(TX.pravila_slovami(VA.normalizovat({k: v for k, v in _BAZA_S6.items() if k != "vhod_s"})))
    assert "отложенный вход" not in bez and "следующего бара" in bez and "дня входа" in bez   # без поля — прежнее исполнение


def test_vhod_s_nazyvaet_vremya_i_otlozhennyj_vhod():
    proverit_vhod_s()


def test_neizvestnoe_pole_otkaz_a_ne_molchanie():
    op = VA.normalizovat(_BAZA_S6)
    with pytest.raises(TX.OtkazTeksta):
        TX.pravila_slovami(dict(op, novoe_pole=1))
    with pytest.raises(TX.OtkazTeksta):
        TX.pravila_slovami(dict(op, vtoroe=dict(op["vtoroe"], opisanie=dict(op["vtoroe"]["opisanie"], novoe_pole=1))))


def test_mutaciya_vhod_s_ne_upominaetsya_lovitsya(monkeypatch):
    monkeypatch.setattr(TX, "_ispolnenie", lambda op: TX._abzac("Исполнение: решение — по закрытию бара, сделка — по цене открытия следующего бара."))
    with pytest.raises(AssertionError):
        proverit_vhod_s()
    with pytest.raises(AssertionError):
        proverit_kazhdoe_pole()                                         # перебор полей тоже видит: изменение vhod_s не меняет текст
