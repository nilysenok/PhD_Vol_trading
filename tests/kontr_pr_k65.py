"""K65: помощник тестов пакета пары — синтетический мир (3 бумаги, 10-минутные бары с 01.03.2022, 70 рабочих дней), карточки BF02 / AY06 / BG11 / BI03 с теми же именами и составом,
что у настоящих (параметры порогов смягчены, чтобы на синтетике были сделки), каталог ворот пары, считанный из тех же расчётов. Сети и настоящих данных нет."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import krug, para_paket_stroki as pst, para_smesh as pm, para_smesh_vorota as pv, pokazateli, pokazateli_schet as ps, srezy

PRAVILA = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
BUM3 = ("AFLT", "SBER", "LKOH")
DNEJ = 70
PER = ps.Period(pd.Timestamp("2022-03-01"), pd.Timestamp("2022-06-03"), None, 0, pd.Timestamp("2022-01-01"), pd.Timestamp("2022-06-03"))
_MIR = {}


def mir():
    if "m" not in _MIR:
        b10 = S.bary_10m(DNEJ, 3, start="2022-03-01", bumagi=BUM3)
        _MIR["m"] = (S.vse_tf(b10), S.indeks_iz_10m(b10))
    return _MIR["m"]


def vyplaty():
    d = pd.bdate_range("2022-03-01", periods=DNEJ)
    return {t: [(np.datetime64(d[i], "D"), 2.0) for i in range(25, DNEJ, 20)] for t in BUM3}


def ist_mira():
    tfd, ind = mir()
    return krug.istochnik(lambda tf: tfd[tf], lambda tf: ind[tf], sobytiya_tablica=vyplaty())


def schitat65(v):
    """{e: Rezultat} на синтетическом мире (шкала календарная, ставка постоянная)."""
    return ps.schitat_variant(ist_mira(), v, PER, S.stavka_const, bumagi=BUM3, shkala="kalendarnaya")


def karty():
    """{id: словарь карточки}: BF02 — настоящая, пороги смягчены (z / полоса 0,5, стороны 0,5, запас 0,01 %, окно 5); AY06 — дневная, окно 10; BG11 и BI03 — настоящие."""
    bf = json.loads((PRAVILA / "varianty" / "BF02.json").read_text(encoding="utf-8"))
    for s in ("S1", "S2"):
        r = bf[s]["razryv_otkr"]
        r.update({"okno": 5, "porog": 0.5, "porog_storon": {"dlinnye": 0.5, "korotkie": 0.5}, "zapas_do_celi": 0.01})
        if r.get("ili"):
            r["ili"].update({"okno": 5, "porog": 0.5})
    ay = {"id": "AY06", "den": "osnovnaya", "dividendy": True, **{s: {"tf_signala": "1d", "tf_vhoda": "1d", "vhod": {"okno": 10, "porog": 1.0}, "napravleniya": "dlinnye",
                                                                         "vyhod": {"srednyaya": {"tip": "z", "z": 0.4}, "max_bar": 5}} for s in ("S1", "S2")}}
    out = {"BF02": bf, "AY06": ay}
    for x in ("BG11", "BI03"):
        out[x] = json.loads((PRAVILA / "varianty" / f"{x}.json").read_text(encoding="utf-8"))
    return out


def napisat_karty(kat):
    vd = Path(kat) / "varianty"
    vd.mkdir(parents=True)
    for k, v in karty().items():
        (vd / f"{k}.json").write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
    return vd


def napisat_vorota(kat, vd, rez0, rezd):
    """Каталог ворот пары `kat`, считанный из расчётов `rez0` (открытый период) и `rezd` (разработка): SVOD_OTKRYTIJ, VOROTA_STAVKA (пустая), VOROTA_<id>.csv, PARA_<s1>_<s2>_korr_2226.csv, PARA_<s1>_<s2>.csv, список строк."""
    kat = Path(kat)
    pd.DataFrame([("BG11", 1), ("BI03", 1)], columns=["variant", "krug_razrabotki"]).to_csv(kat / "SVOD_OTKRYTIJ.csv", index=False)
    pd.DataFrame(columns=["variant", "opredelenie", "ispolnenie", "period", "shkala", "S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj", "mera", "planka",
                          "S1_sharpe_izbytochnyj_prezhnyaya_stavka", "S2_sharpe_izbytochnyj_prezhnyaya_stavka", "mera_prezhnyaya_stavka",
                          "planka_prezhnyaya_stavka"]).to_csv(kat / "VOROTA_STAVKA.csv", index=False)
    for vid in ("BG11", "BI03"):
        rows = []
        for srez in ("osnovnoj", "2022_2025"):
            r = srezy.srez(rez0[1], srez)
            row = {"variant": vid, "ispolnenie": "otkrytie_t1", "srez": srez}
            for sid in ("S1", "S2"):
                x = getattr(r, sid)
                row.update({f"{sid}_{k}": v for k, v in x.shest.items()})
                row[f"sdelok_vsego_{sid}"] = pokazateli.chislo_sdelok(x.sdelki, x.n_chlenov)
            rows.append(row)
        pd.DataFrame(rows).to_csv(kat / f"VOROTA_{vid}.csv", index=False, float_format="%.10g")
    pd.DataFrame(pv.korrelyacii(rez0, rez0, pm.ispolneniya(vd.parent, "BG11", "BI03"))).assign(s1="BG11", s2="BI03").to_csv(kat / "PARA_BG11_BI03_korr_2226.csv", index=False, float_format="%.10g")
    row = {"period": pm.RAZR, "rezhim": "oba_sled"}
    for sid in ("S1", "S2"):
        x = getattr(rezd[1], sid)
        row.update({f"{sid}_{k}": v for k, v in x.shest.items()})
        row[f"sdelok_{sid}"] = pokazateli.chislo_sdelok(x.sdelki, x.n_chlenov)
    pd.DataFrame([row]).to_csv(kat / "PARA_BG11_BI03.csv", index=False, float_format="%.10g")
    (kat / "PARA_PAKET_stroki.json").write_text((PRAVILA / "PARA_PAKET_stroki.json").read_text(encoding="utf-8"), encoding="utf-8")
    (kat / "VOROTA_REESTR.csv").write_text("variant,vremya,sha_koda,sha_dannyh\nBG11,t,kk0,dd0\nBI03,t,kk0,dd0\n", encoding="utf-8")


def istochnik():
    return SimpleNamespace(sha_dannyh=lambda: "dd0", sha_koda=lambda: "kk1", TOKEN_ENV="KONTR_VOROTA_TOKEN")


def kuhnya(tmp_path, log=None):
    """Каталог входов и аргументы `para_paket.zapusk`; `log` — список: в него `schitat` дописывает число строк реестра просмотров на момент каждого чтения открытого периода."""
    kat = Path(tmp_path) / "pravila"
    kat.mkdir()
    vd = napisat_karty(kat)
    baza = pst.para_sborka(vd, "BG11", "BI03")
    napisat_vorota(kat, vd, schitat65(baza), schitat65(baza))
    prosm = kat / "PROSMOTRY.csv"

    def schitat(v):
        if log is not None:
            log.append(len(pd.read_csv(prosm)) if prosm.exists() else 0)
        return schitat65(v)
    return dict(istochnik=istochnik(), varianty_dir=vd, vhod=kat, doc=kat, reestr=kat / "VOROTA_REESTR.csv", prosmotry=prosm, schitat=schitat, schitat_razr=schitat65,
                stavka_fn=S.stavka_const, bumagi=BUM3, out=kat), baza


def kopiya(x):
    return copy.deepcopy(x)
