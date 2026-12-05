"""K10: таблицы круга 4 — номера попыток 130–159, столбцы как в KRUG_3.csv, вырожденные, лучший невырожденный, медианы, сводка параметров наборов больше 50, число попыток 159
(54 + 39 + 36 + 30) и лучшая невырожденная мера прошлых кругов, читаемая из файлов. Куб не нужен: результаты счёта подставляются известными."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug4_tablicy as kt4, krug4_varianty as kv, krug_mera as km

DOCS = Path(__file__).resolve().parents[1] / "docs/plany/kontr/chestnyj"
KOLONKI_3 = list(pd.read_csv(DOCS / "KRUG_3.csv").columns)


def zn(sharpe1, sharpe2, ex1=4.1, ex2=3.9):
    """Показатели с нулевыми отклонениями по всем, кроме Шарпов и экспозиций (цель S1: 2,00; 4,3; 4,1; 2,1; −6,0; 57,1 / S2: 1,98; 4,4; 3,9; 1,6; −4,8; 58,8)."""
    out = {(s, k): c for s in ("S1", "S2") for k, c in zip(km.KL, km.CELI[s])}
    out.update({("S1", km.KL[0]): sharpe1, ("S2", km.KL[0]): sharpe2, ("S1", km.KL[2]): ex1, ("S2", km.KL[2]): ex2, ("S1/S2", "korrelyaciya"): 0.5})
    return out


def rezultat(sharpe_po_variantam):
    """res для 10 вариантов: {(nomer, e): {...}}; Y10 — с флагом резерва в клетках."""
    res = {}
    for v, (sh1, ex1) in zip(kv.KARTA_4, sharpe_po_variantam):
        for e in range(3):
            res[(v.nomer, e)] = {"zn": zn(sh1, 1.98, ex1), "vybory": {("S1", "A", 2022): {"rezerv": v.nomer == "Y10"}}, "poz": None, "dopusk": []}
    return res


def tablica(sharpe_po_variantam):
    return kt4.tablica_kruga(list(kv.KARTA_4), rezultat(sharpe_po_variantam), {v.nomer: "да" for v in kv.KARTA_4}, kv.KARTA_4)


def test_tablica_30_strok_popytki_130_159_i_stolbcy_kak_v_KRUG_3():
    df = tablica([(1.0, 4.1)] * 10)
    assert len(df) == 30 and df.popytka.tolist() == list(range(130, 160)) and set(df.columns) == set(KOLONKI_3)
    assert df.variant.tolist()[:3] == ["Y01"] * 3 and df.variant.tolist()[-3:] == ["Y10"] * 3
    assert df.ispolnenie.tolist()[:3] == ["zakrytie_d", "otkrytie_d1", "zakrytie_d1"]
    assert df.kletok_s_rezervom.notna().tolist() == [v.nomer == "Y10" for v in kv.KARTA_4 for _ in range(3)]     # резерв считается только у Y10


def test_vyrozhdennyj_pri_ekspozicii_nizhe_poloviny_celi_i_luchshij_ne_vyrozhdennyj():
    sharpe = [(1.9, 4.1), (1.5, 4.1), (1.98, 1.0), (1.0, 4.1), (1.2, 2.04), (1.2, 2.06), (0.5, 4.1), (0.4, 4.1), (0.3, 4.1), (0.2, 4.1)]
    df = tablica(sharpe)
    z = df[df.ispolnenie == "zakrytie_d"].set_index("variant")
    assert z.vyrozhdennyj.tolist() == ["нет", "нет", "да", "нет", "да", "нет", "нет", "нет", "нет", "нет"]        # 1,0 % и 2,04 % < 2,05 % (S1) — вырожденные; 2,06 % — нет
    assert kt4.luchshij(df) == "Y01" and z.loc["Y01", "mera_pct"] < z.loc["Y02", "mera_pct"]
    sharpe[0] = (1.0, 1.0)                                                                  # лучший по мере становится вырожденным — лучшим «нет», берётся следующий
    assert kt4.luchshij(tablica(sharpe)) == "Y02"


def test_luchshij_nichya_po_menshemu_nomeru_popytki_i_pustoj_sluchaj():
    assert kt4.luchshij(tablica([(1.9, 4.1)] * 10)) == "Y01"
    assert kt4.luchshij(tablica([(1.9, 0.5)] * 10)) is None                                 # все вырожденные: лучшего нет


def test_svodka_mediany_po_10_i_po_nevyrozhdennym():
    sharpe = [(0.1 * (i + 1), 4.1) for i in range(8)] + [(5.0, 0.1), (2.0, 1.9)]            # Y09, Y10 — вырожденные (экспозиция 0,1 % и 1,9 % < 2,05 %)
    sv = kt4.svodka(tablica(sharpe))
    z = sv[sv.ispolnenie == "zakrytie_d"].iloc[0]
    assert z.vyrozhdennyh == 2 and z.mediana_sharpe_S1_10 == pytest.approx(np.median([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 5.0, 2.0]))
    assert z.mediana_sharpe_S1_nevyrozhd == pytest.approx(0.45) and z.mediana_sharpe_S2_nevyrozhd == pytest.approx(1.98)
    y08 = tablica(sharpe).query("variant == 'Y08' and ispolnenie == 'zakrytie_d'").mera_pct.iloc[0]
    assert len(sv) == 3 and z.luchshij_nevyrozhdennyj == "Y08" and z.mera_pct == pytest.approx(y08) and z.luchshij_s_vyrozhdennymi == "Y10"   # Y10 вырожденный, но мера 53,7 % (по экспозиции) меньше 60 % у Y08: по букве правил лучший — Y10, невырожденный — Y08


def test_parametry_bolshih_naborov_svodka_po_signalu_i_parametram():
    sg = dvizhok.seti("S1")[0]
    na_signal = 108 * 24
    ks = np.array([2 * na_signal + i for i in range(45)] + [5 * na_signal + i for i in range(15)])          # 60 > 50: 45 комбинаций сигнала 2, 15 — сигнала 5
    oc = np.linspace(0.9, 0.1, 60)
    v = kv.KARTA_4[1]
    res = {(v.nomer, e): {"vybory": {("S1", "A", 2022): {"ks": ks, "ocenki": oc, "rezerv": None}}} for e in range(3)}
    df = kt4.tablica_parametrov(v, res)
    r = df.iloc[0]
    assert len(df) == 3 and r.n_kombinacij == 60 and r.n_signalov == 2 and json.loads(r.signal_modalnyj) == sg[2]
    assert r.dolya_modalnogo_signala == pytest.approx(0.75) and r.max_sharpe_okna == pytest.approx(0.9) and r.min_sharpe_okna == pytest.approx(0.1)
    assert r.dolya_setki_pct == pytest.approx(60 / 69984 * 100)
    mod = json.loads(r.modalnye_parametry_signala)
    assert set(mod) == set(sg[2]) and all(mod[k][0] == sg[2][k] and mod[k][1] >= 0.75 for k in sg[2])      # значение модального сигнала: у него ≥ 45 из 60, у чужого ≤ 15


def test_parametry_nabora_do_50_po_kombinacii():
    v = kv.KARTA_4[0]
    top = [(k, 0.5) for k in (0, 1, 2593)]
    res = {(v.nomer, e): {"vybory": {("S1", "A", 2022): {"ks": np.array([k for k, _ in top]), "ocenki": np.full(3, .5), "rezerv": None, "top10": top}}} for e in range(3)}
    df = kt4.tablica_parametrov(v, res)
    assert len(df) == 3 * 3 and df.k.tolist()[:3] == [0, 1, 2593] and "signal" in df.columns


def test_popytki_159_iz_kruga_1_2_3_i_30_novyh_i_lishnie_ne_prohodyat():
    dfs = {1: pd.read_csv(DOCS / "KRUG_1.csv"), 2: pd.read_csv(DOCS / "KRUG_2.csv"), 3: pd.read_csv(DOCS / "KRUG_3.csv")}
    assert [len(d) for d in dfs.values()] == [54, 39, 36] and sum(map(len, dfs.values())) == kv.POPYTOK_PROSHLYH == 129
    dfs[4] = tablica([(1.0, 4.1)] * 10)
    p = kt4.popytki_sharpe(dfs)
    assert len(p["S1"]) == len(p["S2"]) == kv.POPYTOK_VSEGO == 159
    dfs[4] = dfs[4].iloc[:-1]
    with pytest.raises(AssertionError):
        kt4.popytki_sharpe(dfs)                                                             # 158 попыток вместо 159 — расчёт DSR отказывает


def test_luchshaya_proshlyh_chitaetsya_iz_faylov_X07_93_119837():
    dfs = {1: pd.read_csv(DOCS / "KRUG_1.csv"), 2: pd.read_csv(DOCS / "KRUG_2.csv"), 3: pd.read_csv(DOCS / "KRUG_3.csv")}
    nomer, krug, mera = kt4.luchshaya_proshlyh(dfs)
    x07 = dfs[3][(dfs[3].variant == "X07") & (dfs[3].ispolnenie == "zakrytie_d")].mera_pct.iloc[0]
    assert (nomer, krug) == ("X07", 3) and mera == pytest.approx(93.119837, abs=1e-6) and mera == x07      # точное значение из файла, не округлённые 93,1


def test_protiv_sluchajnogo_30_strok_i_perceniil_izvestnyj():
    povtory = pd.DataFrame({"ispolnenie": ["zakrytie_d"] * 4 + ["otkrytie_d1"] * 4 + ["zakrytie_d1"] * 4, "S1_sharpe_izbytochnyj": [0.0, 1.0, 2.0, 3.0] * 3,
                            "S2_sharpe_izbytochnyj": [0.0, 1.0, 2.0, 3.0] * 3, "mera_pct": [100.0, 110.0, 120.0, 130.0] * 3})
    t = kt4.protiv_sluchajnogo(tablica([(1.0, 4.1)] * 10), povtory)
    assert len(t) == 30 and set(t.krug) == {4}
    z = t[(t.variant == "Y01") & (t.ispolnenie == "zakrytie_d")].iloc[0]
    assert z.perc_S1_sharpe == pytest.approx(37.5)               # Шарп S1 = 1,0: ниже — 0,0; равно — 1,0 (половина): (1 + 0,5) / 4
    assert z.perc_S2_sharpe == pytest.approx(50.0)               # Шарп S2 = 1,98: ниже 0,0 и 1,0: 2 / 4
