"""K29, G1–G2: сборка из одного члена с весом 1 = сам вариант (файлы круга побайтно, кроме id и хэша); сборка из двух и более членов = сумма отдельных прогонов
по бумагам и ДНЯМ (net, комиссия, доход до комиссии, |позиция|, сделки с весом); мутанты сложения. Известный ответ — независимый pandas-расчёт по барам членов
(`pokazateli_schet.barnye_ryady` — существующий код члена; группировка по дням и сложение — в самом тесте)."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k29 as K
from kontr_pr_k25 import mutirovat
from moex_volatility.kontr.pravila import krug, para, pokazateli, pokazateli_schet as ps, sborka_schet, sborka_zagruzka as sz


def _tablicy(v, rez, kat):
    a, b, c = krug.tablicy(v, rez)
    krug.zapisat(kat, "T", a, b, c)
    return [(kat / f"T{s}.csv").read_text(encoding="utf-8") for s in ("", "_gody", "_tikery")]


@pytest.mark.parametrize("imya", ["d1", "d2", "w1", "r1"])
@pytest.mark.parametrize("div", [False, True])
def test_odin_chlen_ves_1_raven_variantu_pobajtno(tmp_path, imya, div):
    var = K.napisat(tmp_path / "var", K.karta(imya), K.sborka("sb", [K.chlen(imya, "S1")], [K.chlen(imya, "S2")]))
    v, sb = sz.zagruzit(var / f"{imya}.json"), sz.zagruzit(var / "sb.json")
    ist = K.ist_mira()
    r_v, r_s = K.schitat(ist, v, div), K.schitat(ist, sb, div)
    ta, tb = _tablicy(v, r_v, tmp_path / "a"), _tablicy(sb, r_s, tmp_path / "b")
    assert ta[1].replace(imya, "ID") == tb[1].replace("sb", "ID")                       # Шарп по годам
    assert ta[2].replace(imya, "ID") == tb[2].replace("sb", "ID")                       # таблица бумаг
    kv, ks = (pd.read_csv(tmp_path / x / "T.csv", dtype={"hesh_varianta": str}) for x in "ab")
    assert list(kv.columns) == list(ks.columns) and (ks["variant"] == "sb").all()
    pd.testing.assert_frame_equal(kv.drop(columns=["variant", "hesh_varianta"]), ks.drop(columns=["variant", "hesh_varianta"]), check_exact=True)
    assert (kv["hesh_varianta"] != ks["hesh_varianta"]).all()                           # хэш сборки — свой
    assert ks["sdelok_vsego_S1"].iloc[0] > 0 and ks["sdelok_vsego_S2"].iloc[0] > 0
    lines_a, lines_b = ta[0].splitlines(), tb[0].splitlines()                          # побайтно, кроме id и хэша (последний столбец, перед ним — попытка)
    cut = lambda s, i: ",".join(s.split(",")[1:-1]) if i else s
    assert [cut(x, 1) for x in lines_a] == [cut(x, 1) for x in lines_b]
    pd.testing.assert_frame_equal(pd.DataFrame(para.momenty("X", r_v, "o")), pd.DataFrame(para.momenty("X", r_s, "o")), check_exact=True)       # моменты — те же
    for e in K.ES:
        for sid in ("S1", "S2"):
            a, b = getattr(r_v[e], sid), getattr(r_s[e], sid)
            for t in K.BUM3:
                for k in ("dni", "net", "q", "poz"):
                    assert np.array_equal(a.ryady[t][k], b.ryady[t][k])
            assert np.array_equal(a.sdelki, b.sdelki[:, :4]) and (b.sdelki[:, 4] == 1.0).all() and a.port.equals(b.port)


# --- известный ответ: сумма отдельных прогонов (независимый pandas-расчёт) ----------------------------------------------------------------------------

def _bary_chlena(ist, c, e, div, per=K.PER, bum=K.BUM3):
    p = getattr(c.variant, c.strategiya)
    return p, ps.barnye_ryady(ist, c.strategiya, p, (e,), per, bum, ps.KOMISSIYA, False, 0, per.nachalo, None, div, c.variant.den)


def _dni_chlena(ist, c, e, div, per=K.PER, bum=K.BUM3):
    """{тикер: DataFrame по дням: net, kom, gro, znak, abs} члена по барам существующего кода члена; дни периода [per.nachalo, per.konec]."""
    p, (pos, gro, kom, _) = _bary_chlena(ist, c, e, div, per, bum)
    out = {}
    for t in bum:
        vh = ist.ryad(p.tf_vhoda, p.sessii, t, False, c.variant.den)
        dni = pd.DatetimeIndex(np.asarray(vh.t).astype("datetime64[ns]")).normalize()
        v = (dni >= per.nachalo) & (dni <= per.konec)
        g = pd.DataFrame({"gro": gro[e][t], "kom": kom[e][t], "znak": pos[e][t], "abs": np.abs(pos[e][t])}, index=dni)[v].groupby(level=0)
        s = g[["gro", "kom"]].sum()
        s["net"] = s["gro"] - s["kom"]
        s["znak"], s["abs"] = g["znak"].mean(), g["abs"].mean()
        out[t] = s
    return out


def _summa(ist, chleny, e, div, per=K.PER, bum=K.BUM3):
    """{тикер: DataFrame} сборки: Σ ves · значение; |позиция| = |Σ ves·знак| + Σ ves·(abs − |знак|)."""
    chl = [(c.ves, _dni_chlena(ist, c, e, div, per, bum)) for c in chleny]
    out = {}
    for t in bum:
        dni = sorted(set().union(*[set(x[t].index) for _, x in chl]))
        z = pd.DataFrame(0.0, index=dni, columns=["net", "kom", "gro", "znak", "abs", "abs_znak"])
        for ves, x in chl:
            y = x[t].reindex(dni).fillna(0.0)
            for k in ("net", "kom", "gro", "znak", "abs"):
                z[k] += ves * y[k]
            z["abs_znak"] += ves * y["znak"].abs()
        z["poz"] = z["abs"] - (z["abs_znak"] - z["znak"].abs())
        out[t] = z
    return out


PARY = [([("d1", 1.0), ("w1", 1.0)], False), ([("d1", 1.0), ("r1", 0.5)], True), ([("d2", 0.25), ("r1", 1.0), ("w1", 2.0)], False),
        ([("d1", 1.0), ("d2", 1.0)], True)]


@pytest.mark.parametrize("sostav,div", PARY)
def test_dva_i_bolshe_chlenov_summa_otdelnyh_progonov(tmp_path, sostav, div):
    imena = sorted({i for i, _ in sostav})
    var = K.napisat(tmp_path / "var", *(K.karta(i) for i in imena), K.sborka("sb", [K.chlen(i, "S1", w) for i, w in sostav]))
    sb = sz.zagruzit(var / "sb.json")
    ist = K.ist_mira()
    rez = K.schitat(ist, sb, div)
    for e in K.ES:
        ref, rs = _summa(ist, sb.S1, e, div), rez[e].S1
        for t in K.BUM3:
            r, z = rs.ryady[t], ref[t]
            assert [str(pd.Timestamp(d).date()) for d in r["dni"]] == [str(d.date()) for d in z.index]
            for k in ("net", "kom", "gro", "poz"):
                assert np.allclose(r[k], z[k].values, rtol=1e-12, atol=1e-15), (t, e, k)
            assert r["kom"].sum() > 0 and r["poz"].max() > 0
            assert np.allclose(r["net"], r["gro"] - r["kom"], atol=1e-15)
        chisla = [sum(len(np.vstack(_bary_chlena(ist, c, e, div)[1][3][e][t])) for t in K.BUM3) for c in sb.S1]      # сделки членов
        ozhid = sum(c.ves * n for c, n in zip(sb.S1, chisla))
        assert pokazateli.chislo_sdelok(rs.sdelki, 1) == pytest.approx(ozhid, rel=1e-12) and ozhid > 0
        assert rs.sdelki.shape[1] == 5 and sorted(set(rs.sdelki[:, 4])) == sorted({w for _, w in sostav})
        assert len(rs.sdelki) == sum(chisla)                                            # склейка всех сделок всех членов


def test_ves_odnogo_chlena_masshtabiruet_ryady_i_chislo_sdelok(tmp_path):
    var = K.napisat(tmp_path / "var", K.karta("d1"), K.sborka("sb", [K.chlen("d1", "S1", 0.5)], [K.chlen("d1", "S2", 2.0)]))
    sb, v = sz.zagruzit(var / "sb.json"), sz.zagruzit(var / "d1.json")
    ist = K.ist_mira()
    rs, rv = K.schitat(ist, sb), K.schitat(ist, v)
    for t in K.BUM3:
        assert np.allclose(rs[0].S1.ryady[t]["net"], 0.5 * rv[0].S1.ryady[t]["net"], atol=1e-18)
        assert np.allclose(rs[0].S2.ryady[t]["poz"], 2.0 * rv[0].S2.ryady[t]["poz"], atol=1e-18)
    assert pokazateli.chislo_sdelok(rs[0].S1.sdelki) == pytest.approx(0.5 * len(rv[0].S1.sdelki))


# --- сложение на дневных рядах руками: известный ответ и мутанты --------------------------------------------------------------------------------------

def _chlen(dni, net, kom, znak, poz, q=None):
    d = np.array(dni, dtype="datetime64[D]")
    return {"dni": d, "net": np.array(net), "kom": np.array(kom), "gro": np.array(net) + np.array(kom), "znak": np.array(znak), "poz": np.array(poz),
            "q": np.array(q if q is not None else np.where(np.array(poz) > 0, poz, 1e-12))}


def stsenarii():
    """[(список [(ves, член)], ожидаемые ряды)]: 1) члены с разными днями; 2) A входит, B выходит в один день (разные знаки)."""
    a = _chlen(["2019-03-04", "2019-03-05", "2019-03-06"], [0.01, 0.02, 0.03], [0.001, 0.002, 0.003], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    b = _chlen(["2019-03-05", "2019-03-06", "2019-03-07"], [0.02, 0.03, 0.04], [0.002, 0.003, 0.004], [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])
    e1 = {"dni": ["2019-03-04", "2019-03-05", "2019-03-06", "2019-03-07"], "net": [0.01, 0.03, 0.045, 0.02], "kom": [0.001, 0.003, 0.0045, 0.002],
          "poz": [0.5, 0.25, 0.25, 0.25]}                   # день 1: |0,5 + 0,5·(−0,5)|, день 4: только B, вес 0,5
    c = _chlen(["2019-03-04", "2019-03-05", "2019-03-06"], [-0.0005, 0.01, 0.0], [0.0005, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0])
    d = _chlen(["2019-03-04", "2019-03-05", "2019-03-06"], [0.01, -0.0005, 0.0], [0.0, 0.0005, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    e2 = {"dni": ["2019-03-04", "2019-03-05", "2019-03-06"], "net": [0.0045, 0.00975, 0.0], "kom": [0.0005, 0.00025, 0.0], "poz": [0.5, 1.0, 0.0]}
    return [([(1.0, a), (0.5, b)], e1), ([(1.0, c), (0.5, d)], e2)]


def test_slozhenie_dnej_znakov_i_komissii_izvestnyj_otvet():
    for spisok, e in stsenarii():
        r = sborka_schet.slozhit_bumagu(spisok)
        assert [str(x) for x in r["dni"]] == e["dni"]
        for k in ("net", "kom", "poz"):
            assert np.allclose(r[k], e[k], atol=1e-15), k
        assert np.allclose(r["gro"], r["net"] + r["kom"]) and (r["q"] > 0).all()


MUTANTY = {
    "srednee_vmesto_summy": ('z["net"][i] += ves * d["net"]', 'z["net"][i] += ves * d["net"] / len(chleny)'),
    "ves_ne_k_komissii": ('z["kom"][i] += ves * d["kom"]', 'z["kom"][i] += d["kom"]'),
    "ves_ne_k_net": ('z["net"][i] += ves * d["net"]', 'z["net"][i] += d["net"]'),
    "vzaimozachet_komissii": ('"kom": z["kom"], "gro"', '"kom": np.abs(np.diff(z["znak"], prepend=0.0)) * 0.0005, "gro"'),
    "dni_bez_obshchego_dnya": ('np.unique(np.concatenate([d["dni"] for _, d in chleny]))', 'np.intersect1d(chleny[0][1]["dni"], chleny[1][1]["dni"])'),
    "znak_pozicii_teryaetsya": ('z["znak"][i] += ves * d["znak"]', 'z["znak"][i] += ves * np.abs(d["znak"])'),
    "poziciya_bez_vzaimozachyota": ('poz = z["abs"] - (z["abs_znak"] - np.abs(z["znak"]))', 'poz = z["abs"]'),
}


def _lovit(mut):
    """Мутант пойман: на одном из двух сценариев падает или даёт ряды, не равные верным."""
    for spisok, e in stsenarii():
        try:
            x = mut.slozhit_bumagu(spisok)
        except Exception:
            return True
        if len(x["dni"]) != len(e["dni"]) or not all(np.allclose(x[k], e[k], atol=1e-15) for k in ("net", "kom", "poz")):
            return True
    return False


@pytest.mark.parametrize("imya", sorted(MUTANTY))
def test_mutant_slozheniya_pojman(imya):
    assert not _lovit(sborka_schet)                                                     # верный код проходит
    assert _lovit(mutirovat(sborka_schet, *MUTANTY[imya]))
