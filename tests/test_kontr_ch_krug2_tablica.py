"""K8: пометка вырожденных, лучший невырожденный, квантили W13, перцентили; таблицы круга 2 в `docs/plany/kontr/chestnyj/` внутренне согласованы."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.chestnyj import krug2_sluchajnyj as ks, krug2_tablicy as kt, krug_mera as km, krug_varianty as kv

D = Path("docs/plany/kontr/chestnyj")
POK = [(s, k) for s in ("S1", "S2") for k in km.KL]
E3 = ("zakrytie_d", "otkrytie_d1", "zakrytie_d1")


# ---- пометка вырожденных (PRAVILA, дополнение 05.12): экспозиция S1 < 2,05 % или S2 < 1,95 %
@pytest.mark.parametrize("s1,s2,ozhid", [(2.05, 1.95, False), (2.0499, 1.95, True), (2.05, 1.9499, True), (0.38, 0.0, True), (4.5, 3.2, False), (0.0, 5.0, True), (5.0, 0.0, True)])
def test_vyrozhdennyj_granicy_pravila(s1, s2, ozhid):
    assert km.vyrozhdennyj(s1, s2) is ozhid


def test_vyrozhdennyj_kruga_1_po_dopolneniyu_V13_i_V18_ne_V07():
    df1 = pd.read_csv(D / "KRUG_1.csv")
    v = kt.vyrozhdennye_kruga_1(df1)
    e0 = v[v.ispolnenie == "zakrytie_d"].set_index("variant")
    assert e0.loc["V13", "vyrozhdennyj"] == "да" and e0.loc["V18", "vyrozhdennyj"] == "да" and e0.loc["V07", "vyrozhdennyj"] == "нет"
    assert len(v) == 54 and list(v.popytka) == list(df1.popytka)
    sort = e0[e0.vyrozhdennyj == "нет"].sort_values(["mera_pct", "popytka"])
    assert sort.index[0] == "V07" and round(sort.mera_pct.iloc[0], 1) == 109.4                  # PRAVILA: лучшая невырожденная мера круга 1


def test_luchshij_beret_nevyrozhdennyj_bez_W13():
    def r(var, e, mera, vyr, pop):
        return {"variant": var, "ispolnenie": e, "mera_pct": mera, "vyrozhdennyj": vyr, "popytka": pop}
    df = pd.DataFrame([r("W01", "zakrytie_d", 90.0, "да", 55), r("W02", "zakrytie_d", 120.0, "нет", 58), r("W03", "zakrytie_d", 110.0, "нет", 61),
                       r("W13", "zakrytie_d", 50.0, "нет", 91), r("W04", "otkrytie_d1", 10.0, "нет", 65)])
    assert kt.luchshij(df) == "W03"                                         # W01 вырожден, W13 — контроль, W04 при другом исполнении
    df.loc[df.variant == "W03", "mera_pct"] = 120.0
    assert kt.luchshij(df) == "W02"                                         # ничья по мере — меньший номер попытки


# ---- квантили W13 и перцентили
def test_kvantili_W13_na_izvestnom_otvete():
    povtory = [{**{(s, k): c for s in ("S1", "S2") for k, c in zip(km.KL, km.CELI[s])}, ("S1", "sharpe_izbytochnyj"): float(i), ("S2", "sharpe_izbytochnyj"): 10.0 - i,
                ("S1/S2", "korrelyaciya"): 0.5} for i in range(1, 6)]
    med, mery, q = ks.kvantili(povtory)
    assert med[("S1", "sharpe_izbytochnyj")] == 3.0 and med[("S2", "sharpe_izbytochnyj")] == 7.0
    assert q["S1_sharpe_q05"] == pytest.approx(1.2) and q["S1_sharpe_q95"] == pytest.approx(4.8) and q["S2_sharpe_q05"] == pytest.approx(5.2)
    assert mery[0] == pytest.approx(km.mera(km.otkloneniya(povtory[0]))) and len(mery) == 5
    assert q["mera_q05"] <= float(np.median(mery)) <= q["mera_q95"]


def test_perc_granichnye_i_serediny():
    assert kt.perc([1, 2, 3, 4], 2.5) == 50.0 and kt.perc([1, 2, 2, 3], 2) == 50.0
    assert kt.perc([1, 2, 3], 0) == 0.0 and kt.perc([1, 2, 3], 9) == 100.0 and kt.perc([5, 5], 5) == 50.0


def test_protiv_sluchajnogo_perekhvatyvaet_vse_varianty_kruga_1_i_2():
    p = pd.DataFrame({"ispolnenie": ["zakrytie_d"] * 4, "S1_sharpe_izbytochnyj": [0.0, 1.0, 2.0, 3.0], "S2_sharpe_izbytochnyj": [3.0, 2.0, 1.0, 0.0], "mera_pct": [100.0, 110, 120, 130]})
    r = pd.DataFrame({"variant": ["A"], "ispolnenie": ["zakrytie_d"], "S1_sharpe_izbytochnyj": [2.5], "S2_sharpe_izbytochnyj": [0.5], "mera_pct": [105.0]})
    out = kt.protiv_sluchajnogo(r, r.assign(variant="B"), p)
    assert list(out.krug) == [1, 2] and set(out.variant) == {"A", "B"}
    assert out.perc_S1_sharpe.iloc[0] == 75.0 and out.perc_S2_sharpe.iloc[0] == 25.0 and out.perc_mera.iloc[0] == 25.0


# ---- таблицы круга 2 (читает файлы из docs)
pytestmark_t = pytest.mark.skipif(not (D / "KRUG_2.csv").exists(), reason="таблицы круга 2 не посчитаны")


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(D / "KRUG_2.csv")


@pytestmark_t
def test_39_strok_13_variantov_na_3_ispolneniya_popytki_55_93(df):
    assert len(df) == 39 and list(df.variant.unique()) == [v.nomer for v in kv.KARTA_2]
    assert list(df.popytka) == list(range(55, 94)) and list(df.ispolnenie) == list(E3) * 13
    assert (df.chestnost == "да").all() and not df.mera_pct.isna().any() and set(df.vyrozhdennyj) <= {"да", "нет"}


@pytestmark_t
def test_otkloneniya_mera_planka_i_vyrozhdennost_sovpadayut_s_opredeleniem(df):
    for r in df.itertuples():
        zn = {(s, k): getattr(r, f"{s}_{k}") for s, k in POK}
        o = km.otkloneniya(zn)
        for s, k in POK:
            assert getattr(r, f"otkl_{s}_{k}_pct") == pytest.approx(o[(s, k)], abs=1e-9)
        assert r.vyrozhdennyj == ("да" if km.vyrozhdennyj(r.S1_ekspoziciya_pct, r.S2_ekspoziciya_pct) else "нет")
        if r.variant != "W13":
            assert r.mera_pct == pytest.approx(km.mera(o), abs=1e-9) and r.planka == km.planka(r.mera_pct) and np.isnan(r.S1_sharpe_q05)
        else:                                                       # медиана меры повторов; мера медиан — отдельный столбец
            assert r.mera_mediannyh_pct == pytest.approx(km.mera(o), abs=1e-9) and r.planka == km.planka(r.mera_pct)
            assert r.mera_q05 <= r.mera_pct <= r.mera_q95 and r.S1_sharpe_q05 <= r.S1_sharpe_izbytochnyj <= r.S1_sharpe_q95


@pytestmark_t
def test_W13_stroki_iz_povtorov_mediany_i_kvantili(df):
    pv = pd.read_csv(D / "KRUG_2_w13_povtory.csv")
    assert len(pv) == 600 and pv.groupby("ispolnenie").size().eq(200).all()
    for e in E3:
        a, g = df[(df.variant == "W13") & (df.ispolnenie == e)].iloc[0], pv[pv.ispolnenie == e]
        assert a.S1_sharpe_izbytochnyj == pytest.approx(g.S1_sharpe_izbytochnyj.median()) and a.mera_pct == pytest.approx(g.mera_pct.median())
        assert a.S2_sharpe_q95 == pytest.approx(np.quantile(g.S2_sharpe_izbytochnyj, 0.95)) and a.mera_q05 == pytest.approx(np.quantile(g.mera_pct, 0.05))


@pytestmark_t
def test_luchshij_i_svodka_i_fajly_luchshego(df):
    best = kt.luchshij(df)
    assert best != "W13" and df[(df.variant == best) & (df.ispolnenie == "zakrytie_d")].vyrozhdennyj.iloc[0] == "нет"
    sv = pd.read_csv(D / "KRUG_2_svodka.csv")
    assert sv[sv.ispolnenie == "zakrytie_d"].luchshij_nevyrozhdennyj.iloc[0] == best
    t = pd.read_csv(D / "KRUG_2_luchshij_tikery.csv")
    assert set(t.variant) == {best} and len(t) == 17 * 2 * 3 and t.bumaga.nunique() == 17
    assert set(pd.read_csv(D / "KRUG_2_parametry.csv").variant) == {best}


@pytestmark_t
def test_rezerv_dopusk_protiv_sluchajnogo_i_dsr(df):
    rz = pd.read_csv(D / "KRUG_2_rezerv.csv")
    assert set(rz.variant) == {v.nomer for v in kv.KARTA_2 if v.imeet_rezerv} == {"W07", "W08", "W09", "W10", "W11"}
    g = rz.pivot_table(index=["variant", "ispolnenie", "strategiya"], columns="gruppa", values="n_kletok")
    assert ((g["rezerv"] + g["bez_rezerva"] == g["vse"]) & (g["vse"] == 68)).all()
    dp = pd.read_csv(D / "KRUG_2_dopusk.csv")
    assert set(dp.variant) == {"W11", "W12"} and len(dp) == 2 * 3 * 2 * 17 * 4 and set(dp.dopusk) <= {0, 1}
    pr = pd.read_csv(D / "KRUG_2_protiv_sluchajnogo.csv")
    assert len(pr) == (18 + 13) * 3 and set(pr.krug) == {1, 2} and pr[["perc_S1_sharpe", "perc_S2_sharpe", "perc_mera"]].stack().between(0, 100).all()
    ds = pd.read_csv(D / "KRUG_2_luchshij_dsr.csv")
    assert set(ds.N_popytok) == {93} and {"V01", "V07", kt.luchshij(df)} <= set(ds.variant) and len(ds) == 6
