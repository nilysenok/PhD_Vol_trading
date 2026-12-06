"""K29, G4: таблица сборки `KRUG_N_sborka.csv`: наибольшая и средняя суммарная |позиция| (Σ по бумагам / число бумаг), Шарп каждого члена отдельно, корреляции членов —
известный ответ из независимого расчёта (pandas по барам членов; члены как обычные варианты); у круга без сборок файла нет; детерминизм; прежние файлы круга не меняются."""
import json

import numpy as np
import pandas as pd
import pytest

import kontr_pr_k29 as K
import kontr_pr_sint as S
from moex_volatility.kontr import metriki
from moex_volatility.kontr.pravila import krug, para, sborka_tablica as st, sborka_zagruzka as sz, variant
from test_kontr_pr_k29_summa import _summa

SOSTAV = [("d1", 1.0), ("w1", 0.5), ("r1", 2.0)]


def _karty(tmp_path, ves_d1=1.0):
    sostav = [("d1", ves_d1)] + SOSTAV[1:]
    return K.napisat(tmp_path / "var", *(K.karta(i) for i in ("d1", "w1", "r1")),
                     K.sborka("sb", [K.chlen(i, "S1", w) for i, w in sostav], [K.chlen(i, "S2", w) for i, w in sostav]))


def test_stroki_izvestnyj_otvet(tmp_path):
    var = _karty(tmp_path)
    sb, ist = sz.zagruzit(var / "sb.json"), K.ist_mira()
    rez = K.schitat(ist, sb)
    tab = pd.DataFrame(st.stroki("sb", rez, para.IMYA[False]))
    assert len(tab) == 2 * 2 * (2 + 3 + 3)                                                  # e × sid × (2 позиции + 3 Шарпа + 3 пары)
    for e, isp in ((0, "zakrytie_t"), (1, "otkrytie_t1")):
        for sid in ("S1", "S2"):
            sub = tab[(tab["ispolnenie"] == isp) & (tab["strategiya"] == sid)]
            ref = _summa(ist, getattr(sb, sid), e, False)
            ryad = pd.concat([z["poz"] for z in ref.values()], axis=1).fillna(0.0).sum(axis=1) / 3
            zn = lambda tip: sub[sub["tip"] == tip]["znachenie"].iloc[0]
            assert zn("max_poziciya") == pytest.approx(ryad.max(), rel=1e-12) and zn("srednyaya_poziciya") == pytest.approx(ryad.mean(), rel=1e-12)
            assert zn("max_poziciya") > zn("srednyaya_poziciya") > 0
            ports = {}
            for c in getattr(sb, sid):                                                       # член отдельно — обычный вариант
                v = sz.zagruzit(var / f"{c.variant.id}.json")
                r = getattr(K.schitat(ist, v)[e], c.strategiya)
                ports[c.metka()] = r.port
                s = sub[(sub["tip"] == "sharpe_chlena") & (sub["chlen_a"] == c.metka())]["znachenie"]
                assert s.iloc[0] == pytest.approx(r.shest["sharpe_izbytochnyj"], rel=1e-12)
            for (a, b) in (("d1:" + sid, "w1:" + sid), ("d1:" + sid, "r1:" + sid), ("w1:" + sid, "r1:" + sid)):
                u = ports[a].index.union(ports[b].index)
                k = metriki.korrelyaciya(ports[a]["trading_ret"].reindex(u, fill_value=0.0).values, ports[b]["trading_ret"].reindex(u, fill_value=0.0).values)
                got = sub[(sub["tip"] == "korrelyaciya") & (sub["chlen_a"] == a) & (sub["chlen_b"] == b)]["znachenie"]
                assert len(got) == 1 and got.iloc[0] == pytest.approx(k, rel=1e-12) and -1 < k < 1
    assert set(tab["opredelenie"]) == {"bez_dividendov"} and tab["variant"].eq("sb").all()


def test_vesa_bolshe_odnogo_dayut_zaemnye_sredstva(tmp_path):
    sb = sz.zagruzit(_karty(tmp_path, ves_d1=30.0) / "sb.json")
    tab = pd.DataFrame(st.stroki("sb", K.schitat(K.ist_mira(), sb), "s_dividendami"))
    assert tab[tab["tip"] == "max_poziciya"]["znachenie"].max() > 1.0


def test_odin_chlen_poziciya_ravna_ekspozitsii_varianta_i_net_korrelyatsij(tmp_path):
    var = K.napisat(tmp_path / "var", K.karta("d1"), K.sborka("sb", [K.chlen("d1", "S1")], [K.chlen("d1", "S2")]))
    sb, ist = sz.zagruzit(var / "sb.json"), K.ist_mira()
    tab = pd.DataFrame(st.stroki("sb", K.schitat(ist, sb), "bez_dividendov"))
    assert not (tab["tip"] == "korrelyaciya").any() and (tab["tip"] == "sharpe_chlena").sum() == 4
    rv = K.schitat(ist, sz.zagruzit(var / "d1.json"))
    sub = tab[(tab["ispolnenie"] == "zakrytie_t") & (tab["strategiya"] == "S1")]
    s = sub[sub["tip"] == "srednyaya_poziciya"]["znachenie"].iloc[0]
    ryad = pd.concat([pd.Series(rv[0].S1.ryady[t]["poz"], index=rv[0].S1.ryady[t]["dni"]) for t in K.BUM3], axis=1).fillna(0).sum(axis=1) / 3
    assert s == pytest.approx(ryad.mean(), rel=1e-12) and s > 0


# --- файл круга ---------------------------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mir17():
    return K.ist_mira(bumagi=variant.BUMAGI)


def _krug(tmp_path, ist, varianty, karta=9, opredelenie=True, imya="var"):
    var = tmp_path / imya
    kart = {"karta": karta, "varianty": varianty, "popytka_nachalo": 1, "shkala": "kalendarnaya"}
    if opredelenie:
        kart["opredelenie"] = "s_dividendami"
    (var / f"KARTOCHKA_{karta}.json").write_text(json.dumps(kart), encoding="utf-8")
    out = tmp_path / ("out_" + imya)
    return krug.schitat_kartochku(karta, var, out, ist=ist, stavka_fn=S.stavka_const, log=lambda *a: None), out


def test_fajl_kruga_sborka_sozdayotsya_tolko_dlya_sborok_i_determinirovan(tmp_path, mir17):
    K.napisat(tmp_path / "var", *(K.karta(i) for i in ("d1", "w1")), K.sborka("sb", [K.chlen("d1", "S1"), K.chlen("w1", "S1", 0.5)]))
    _, out = _krug(tmp_path, mir17, ["d1", "sb"])
    t = pd.read_csv(out / "KRUG_9_sborka.csv")
    assert list(t.columns) == st.KOLONKI_KRUGA and set(t["variant"]) == {"sb"} and set(t["opredelenie"]) == {"s_dividendami", "bez_dividendov"}
    assert len(t) == 2 * 2 * 2 * (2 + 2 + 1) and set(t["tip"]) == set(st.IMENA)
    assert (out / "KRUG_9.csv").exists() and list(pd.read_csv(out / "KRUG_9.csv")["variant"]) == ["d1"] * 2 + ["sb"] * 2
    _, out2 = _krug(tmp_path, mir17, ["d1", "sb"], imya="var", opredelenie=True)
    assert (out2 / "KRUG_9_sborka.csv").read_bytes() == (out / "KRUG_9_sborka.csv").read_bytes()          # повторный запуск — побайтно тот же файл
    po_17 = t[(t["tip"] == "max_poziciya") & (t["strategiya"] == "S1") & (t["opredelenie"] == "s_dividendami") & (t["ispolnenie"] == "zakrytie_t")]["znachenie"].iloc[0]
    assert 0 < po_17 < 2


def test_krug_bez_sborok_fajla_net_i_fajly_prezhnie(tmp_path, mir17):
    K.napisat(tmp_path / "var", K.karta("d1"), K.karta("w1"))
    _, out = _krug(tmp_path, mir17, ["d1", "w1"], karta=7)
    assert not (out / "KRUG_7_sborka.csv").exists()
    assert sorted(p.name for p in out.iterdir()) == sorted(f"KRUG_7{s}.csv" for s in ("", "_gody", "_tikery", "_bezdiv", "_bezdiv_gody", "_bezdiv_tikery", "_momenty",
                                                                                "_poloviny", "_bezdiv_poloviny"))


def test_krug_bez_klyucha_opredelenie_s_sborkoj_pishet_odno_opredelenie(tmp_path, mir17):
    K.napisat(tmp_path / "var", K.karta("d1"), K.sborka("sb", [K.chlen("d1", "S1")], [K.chlen("d1", "S2")]))
    _, out = _krug(tmp_path, mir17, ["sb"], karta=5, opredelenie=False)
    t = pd.read_csv(out / "KRUG_5_sborka.csv")
    assert set(t["opredelenie"]) == {"bez_dividendov"} and not (out / "KRUG_5_bezdiv.csv").exists()
