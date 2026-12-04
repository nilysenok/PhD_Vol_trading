"""K7: таблицы круга 1 в `docs/plany/kontr/chestnyj/` внутренне согласованы (числа, мера, планка, попытки, резерв, бумаги, параметры) и сверены с R4/R5 разбора K6."""
import json
from pathlib import Path

import pandas as pd
import pytest

from moex_volatility.kontr.chestnyj import krug_mera as km, krug_varianty as kv

D = Path("docs/plany/kontr/chestnyj")
pytestmark = pytest.mark.skipif(not (D / "KRUG_1.csv").exists(), reason="таблицы круга 1 не посчитаны")
POK = [(s, k) for s in ("S1", "S2") for k in km.KL]


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(D / "KRUG_1.csv")


def test_54_stroki_18_variantov_na_3_ispolneniya(df):
    assert len(df) == 54 and list(df.variant.unique()) == [v.nomer for v in kv.KARTA_1]
    assert (df.groupby("variant").ispolnenie.apply(list) == pd.Series([["zakrytie_d", "otkrytie_d1", "zakrytie_d1"]] * 18, index=df.variant.unique())).all()
    assert list(df.popytka) == list(range(1, 55))                       # V01 — 1–3, …, V18 — 52–54
    assert (df.chestnost == "да").all() and not df.mera_pct.isna().any()


def test_otkloneniya_mera_i_planka_sovpadayut_s_opredeleniem(df):
    for r in df.itertuples():
        zn = {(s, k): getattr(r, f"{s}_{k}") for s, k in POK}
        o = km.otkloneniya(zn)
        assert r.mera_pct == pytest.approx(km.mera(o), abs=1e-9) and r.planka == km.planka(r.mera_pct)
        for s, k in POK:
            assert getattr(r, f"otkl_{s}_{k}_pct") == pytest.approx(o[(s, k)], abs=1e-9)


def test_V01_stroki_ravny_R5_do_goda_Y(df):
    r5 = pd.read_csv(D / "razbor" / "R5_ispolnenie.csv")
    r5 = r5[r5.variant == "do_goda_Y"]
    for nm in ("zakrytie_d", "otkrytie_d1", "zakrytie_d1"):
        a = df[(df.variant == "V01") & (df.ispolnenie == nm)].iloc[0]
        for q in r5[r5.ispolnenie == nm].itertuples():
            v = a.korr_S1_S2 if q.pokazatel == "korrelyaciya" else a[f"{q.strategiya}_{q.pokazatel}"]
            assert v == pytest.approx(q.znachenie, abs=1e-9)
        assert a.mera_pct == pytest.approx(q.mera_varianta_pct, abs=1e-6)


def test_rezerv_tablica_soglasovana_s_klyuchom_i_R4(df):
    rz = pd.read_csv(D / "KRUG_1_rezerv.csv")
    s_filtrom = [v.nomer for v in kv.KARTA_1 if v.imeet_rezerv]
    assert set(rz.variant) == set(s_filtrom) == {"V01", "V02", "V03", "V04", "V05", "V06", "V08", "V09", "V10", "V11"}
    for r in rz[rz.gruppa == "rezerv"].itertuples():
        a = df[(df.variant == r.variant) & (df.ispolnenie == r.ispolnenie)].iloc[0]
        assert r.n_kletok == a[f"kletok_s_rezervom_{r.strategiya}"]
    g = rz.pivot_table(index=["variant", "ispolnenie", "strategiya"], columns="gruppa", values="n_kletok")
    assert ((g["rezerv"] + g["bez_rezerva"] == g["vse"]) & (g["vse"] == 68)).all() and len(g) == 10 * 3 * 2
    r4 = pd.read_csv(D / "razbor" / "R4_rezerv.csv")          # R4: честный К-013, закрытие d
    r4 = r4[r4.variant == "do_goda_Y"]
    for q in r4.itertuples():
        m = rz[(rz.variant == "V01") & (rz.ispolnenie == "zakrytie_d") & (rz.strategiya == q.strategiya) & (rz.gruppa == q.gruppa)].iloc[0]
        assert m.n_kletok == q.n_kletok and m.sharpe_portfelya_tolko_eti_kletki == pytest.approx(q.sharpe_portfelya_tolko_eti_kletki, abs=1e-9)
        assert m.vklad_v_dohodnost_pct_god == pytest.approx(q.vklad_v_portfel_dohodnost_pct_god, abs=1e-9)


def test_tikery_i_parametry_luchshego(df):
    best = df[df.ispolnenie == "zakrytie_d"].sort_values(["mera_pct", "popytka"]).iloc[0].variant
    t = pd.read_csv(D / "KRUG_1_luchshij_tikery.csv")
    assert set(t.variant) == {best} and len(t) == 17 * 2 * 3 and t.bumaga.nunique() == 17
    assert t.groupby(["ispolnenie", "strategiya"]).size().eq(17).all()
    p = pd.read_csv(D / "KRUG_1_parametry.csv")
    assert set(p.variant) == {best}
    v = next(x for x in kv.KARTA_1 if x.nomer == best)
    if v.poisk != "nichego":
        assert len(p) == 3 * 2 * 17 * 4 * v.top and p.rang.max() == v.top
        assert json.loads(p.signal.iloc[0]) and json.loads(p.risk.iloc[0]) and json.loads(p.sloj.iloc[0])


def test_svodka_mediany_i_luchshaya_mera(df):
    sv = pd.read_csv(D / "KRUG_1_svodka.csv")
    for r in sv.itertuples():
        g = df[df.ispolnenie == r.ispolnenie]
        assert r.luchshaya_mera_pct == pytest.approx(g.mera_pct.min()) and r.mediana_mery_pct == pytest.approx(g.mera_pct.median())
        assert r.mediana_sharpe_S1 == pytest.approx(g.S1_sharpe_izbytochnyj.median()) and r.variantov == 18

