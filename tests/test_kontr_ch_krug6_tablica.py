"""K10, круг 6: таблицы круга на известном ответе — номера попыток 187–207, столбцы как у KRUG_3.csv, вырожденные, лучший, сводка, Q07-параметры, итог (без счёта по кубу)."""
from pathlib import Path

import numpy as np
import pandas as pd

from moex_volatility.kontr.chestnyj import dvizhok, krug3_tablicy as kt3, krug6_tablicy as k6t, krug6_varianty as kv, krug_mera as km, tri_ispolneniya as isp

KARTA = list(kv.KARTA_6)
DOCS = Path(__file__).resolve().parents[1] / "docs/plany/kontr/chestnyj"


def zn(s1, s2, e1=4.1, e2=3.9):
    """Показатели ровно на цели, кроме Шарпов и экспозиций."""
    out = {(sid, k): c for sid in ("S1", "S2") for k, c in zip(km.KL, km.CELI[sid])}
    out[("S1", "sharpe_izbytochnyj")], out[("S2", "sharpe_izbytochnyj")] = s1, s2
    out[("S1", km.KL[2])], out[("S2", km.KL[2])] = e1, e2
    out[("S1/S2", "korrelyaciya")] = 0.5
    return out


def fake(par):
    """par: {номер: (s1, s2, экспозиция S1, экспозиция S2)}, одно и то же при трёх исполнениях."""
    return {(v.nomer, e): {"zn": zn(*par[v.nomer]), "vybory": None, "poz": None, "dopusk": []} for v in KARTA for e in range(3)}


PAR = {"Q01": (0.30, 0.10, 5.0, 4.0), "Q02": (0.20, 0.10, 5.0, 4.0), "Q03": (0.50, 0.50, 1.0, 4.0), "Q04": (-0.1, 0.2, 5.0, 4.0),
       "Q05": (0.40, 0.40, 5.0, 4.0), "Q06": (0.0, 0.0, 5.0, 4.0), "Q07": (0.35, 0.45, 5.0, 4.0)}


def tablica():
    return k6t.tablica_kruga(KARTA, fake(PAR), {v.nomer: "да" for v in KARTA}, KARTA)


def test_nomera_popytok_187_207_i_stolbcy_kak_v_krug_3():
    df = tablica()
    assert df.popytka.tolist() == list(range(187, 208)) and len(df) == 21 and df.variant.tolist() == [v.nomer for v in KARTA for _ in range(3)]
    assert df.ispolnenie.tolist() == list(isp.ISPOLNENIYA) * 7
    assert list(df.columns) == list(pd.read_csv(DOCS / "KRUG_3.csv", nrows=1).columns)


def test_vyrozhdennyj_po_ekspozicii_i_luchshij_po_mere_sredi_nevyrozhdennyh():
    df = tablica()
    assert df[df.variant == "Q03"].vyrozhdennyj.eq("да").all() and df[df.variant != "Q03"].vyrozhdennyj.eq("нет").all()        # S1 1,0 % < 2,05 %
    zak = df[df.ispolnenie == "zakrytie_d"].set_index("variant")
    assert zak.mera_pct["Q03"] < zak.mera_pct["Q05"]                                         # у вырожденного Q03 мера была бы меньше (Шарп 0,5 / 0,5, но экспозиция мала)
    assert kt3.luchshij(df) == "Q05"                                                         # Q05 (0,40 / 0,40) ближе к цели, чем Q07 (0,35 / 0,45), а Q03 вырожденный не считается
    assert km.mera(km.otkloneniya(zn(2.0, 1.98))) == 0.0


def test_svodka_mediany_po_7_i_po_nevyrozhdennym():
    sv = k6t.svodka(tablica())
    r = sv[sv.ispolnenie == "zakrytie_d"].iloc[0]
    assert r.luchshij_nevyrozhdennyj == "Q05" and r.vyrozhdennyh == 1
    assert np.isclose(r.mediana_sharpe_S1_7, np.median([p[0] for p in PAR.values()])) and np.isclose(r.mediana_sharpe_S1_nevyrozhd, np.median([p[0] for k, p in PAR.items() if k != "Q03"]))
    assert len(sv) == 3


def test_parametry_Q07_stroka_na_kletku_s_sigalom_i_porogom():
    ks = np.array([0, 1, 2592, 2593, 2594, 5184])                                           # три сигнала: 0 (2 комбинации), 1 (3), 2 (1)
    x = {"ks": ks, "ocenki": np.linspace(0.1, 0.6, 6), "rezerv": None, "top10": None, "procent": 30}
    res = {("Q07", e): {"vybory": {("S1", "SBER", 2022): x}} for e in range(3)}
    p = k6t.tablica_parametrov(KARTA[6], res)
    r = p.iloc[0]
    assert len(p) == 3 and r.n_kombinacij == 6 and r.procent_verhnih_p == 30 and r.n_signalov == 3
    assert r.dolya_modalnogo_signala == 0.5 and r.signal_modalnyj == __import__("json").dumps(dvizhok.seti("S1")[0][1], ensure_ascii=False) and np.isclose(r.max_sredn_sharpe_trekh_let, 0.6)


def test_itog_pishet_uluchshenie_ili_net_i_proveryaet_ozhidanie():
    df = tablica()
    sv = k6t.svodka(df)
    povtory = pd.read_csv(DOCS / "KRUG_2_w13_povtory.csv")
    protiv = kt3.protiv_sluchajnogo({6: df}, povtory)
    assert len(protiv) == 21 and set(protiv.krug) == {6}
    w13 = pd.read_csv(DOCS / "KRUG_2.csv").query("variant == 'W13' and ispolnenie == 'zakrytie_d'").iloc[0]
    dsr = pd.DataFrame([{"variant": "Q05", "strategiya": s, "ispolnenie": "zakrytie_d", "sharpe": 0.4, "ci95_nizh": -0.5, "ci95_verh": 1.0, "N_popytok": 207, "porog_SR0_god": 0.9, "DSR": 0.1, "T_dnej": 1062} for s in ("S1", "S2")])
    txt = k6t.itog(df, sv, protiv, dsr, 93.119837, w13, "05.12.2026 03:00", "Q05")
    assert "**Q05" in txt and "**улучшение** на 13.12 п.п." in txt and "Планку ±20 %" in txt and "попытки 187–207" in txt        # мера Q05 = 80,0 % → 93,12 − 80,0 = 13,12
    assert "**улучшения нет**" in k6t.itog(df, sv, protiv, dsr, 1.0, w13, "05.12.2026 03:00", "Q05")                                                              # против планки 1 % мера 80 % хуже
