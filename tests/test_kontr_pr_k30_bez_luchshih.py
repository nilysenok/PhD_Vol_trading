"""K30, G5: таблица «без лучших дней» (`bez_luchshih.py`). Известный ответ руками на ряду из 7 дней (Шарп без двух и без одного лучшего дня, доля, даты), мутанты «убираются худшие дни», «N − 1 дней»,
«дни удаляются, а не обнуляются» (число другое), порядок дней не зависит от ставки, равенство — ранний день, пустая доля при сумме ≤ 0, ошибки значения ключа, круг на синтетике: файл `_bez_luchshih`,
`sharpe` = числу основной таблицы, ключа нет — файла нет и остальные файлы побайтно прежние."""
import json
import statistics as st

import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import bez_luchshih as bl, krug, pokazateli_schet as ps, variant
from test_kontr_pr_k28_vorota import BARY, IND, sobytiya

TORG = [0.01, -0.02, 0.03, 0.0, 0.05, -0.01, 0.04]     # дневной результат портфеля; ФДР 0,0002, ставка 0,0003 — как у `metriki.portfel`: total = torg + 0,0002, excess = total − 0,0003
LET = 0.5                                              # G = 0,5 года: 7 дней → 14 наблюдений в год, множитель √14


def port(torg=TORG, fdr=0.0002, rf=0.0003):
    t = np.array(torg, float)
    return pd.DataFrame({"trading_ret": t, "total_ret": t + fdr, "excess_ret": t + fdr - rf, "ekspoziciya": 0.5}, index=pd.bdate_range("2015-03-02", periods=len(t)))


def sharpe_ruchnoj(torg, fdr=0.0002, rf=0.0003):
    tot = [x + fdr for x in torg]
    return st.mean(x - rf for x in tot) * 14 ** 0.5 / st.stdev(tot)


def test_izvestnyj_otvet_ruchnoj():
    """Два лучших дня — 0,05 (06.03) и 0,04 (10.03): сумма 0,09 из 0,10 — 90 %. Остальные дни: 0,01; −0,02; 0,03; 0; 0; −0,01; 0 (сумма 0,01). Шарп: mean(excess) · √14 / std(total, ddof = 1)."""
    sh, sb, dolya, daty = bl.bez_luchshih(port(), 2, LET)
    assert sh == pytest.approx(sharpe_ruchnoj(TORG)) == pytest.approx(2.01302165)
    assert sb == pytest.approx(sharpe_ruchnoj([0.01, -0.02, 0.03, 0.0, 0.0, -0.01, 0.0])) == pytest.approx(0.31590529)
    assert dolya == pytest.approx(90.0) and daty == ["2015-03-06", "2015-03-10"]
    sh1, sb1, d1, dt1 = bl.bez_luchshih(port(), 1, LET)
    assert (sh1, sb1, d1, dt1) == (pytest.approx(sh), pytest.approx(1.2325), pytest.approx(50.0), ["2015-03-06"])


def test_mutanty_lovyatsya():
    ver = bl.bez_luchshih(port(), 2, LET)
    hudshie = K_mut("np.argsort(-np.asarray(torg, float)", "np.argsort(np.asarray(torg, float)")
    assert hudshie.bez_luchshih(port(), 2, LET)[1:] != ver[1:] and hudshie.bez_luchshih(port(), 2, LET)[3] == ["2015-03-03", "2015-03-09"]
    n1 = K_mut('kind="stable")[:n]', 'kind="stable")[:n - 1]')
    assert n1.bez_luchshih(port(), 2, LET)[1] != ver[1] and n1.bez_luchshih(port(), 2, LET)[1] == pytest.approx(bl.bez_luchshih(port(), 1, LET)[1])


def K_mut(staroe, novoe):
    from kontr_pr_k25 import mutirovat
    return mutirovat(bl, staroe, novoe)


def test_udalenie_dnej_daet_drugoe_chislo():
    """Мутант «дни удаляются, а не обнуляются»: Шарп по пяти оставшимся дням (с числом наблюдений в год 14 · 5/7 не меняется по заданию G) ≠ Шарп с нулями — разница видна, значит условие её ловит."""
    udal = [x for i, x in enumerate(TORG) if i not in (4, 6)]
    assert sharpe_ruchnoj(udal) == pytest.approx(0.36958706) and sharpe_ruchnoj(udal) != pytest.approx(bl.bez_luchshih(port(), 2, LET)[1], abs=1e-3)


def test_poryadok_dnej_ne_zavisit_ot_stavki_i_fdr():
    a = bl.bez_luchshih(port(), 3, LET)
    b = bl.bez_luchshih(port(fdr=0.0009, rf=0.0001), 3, LET)
    assert a[2:] == b[2:] and a[1] != b[1]


def test_ravenstvo_ranni_den_i_kraevye_sluchai():
    p = port([0.02, 0.02, 0.02, 0.01, -0.01])
    assert bl.bez_luchshih(p, 1, LET)[3] == ["2015-03-02"] and bl.bez_luchshih(p, 2, LET)[3] == ["2015-03-02", "2015-03-03"]
    sh, sb, dolya, daty = bl.bez_luchshih(port([-0.01, -0.02, 0.0, 0.01]), 2, LET)       # сумма результата −0,02 ≤ 0 — доли нет
    assert dolya is None and daty == ["2015-03-04", "2015-03-05"] and np.isfinite(sb)
    assert bl.bez_luchshih(port([0.01, 0.02, 0.03]), 5, LET)[3] == ["2015-03-02", "2015-03-03", "2015-03-04"]      # N больше числа дней — все дни
    assert np.isnan(bl.bez_luchshih(port([0.01]), 1, LET)[0])


def test_oshibki_klyucha():
    assert bl.chislo({}) is None and bl.chislo({"bez_luchshih_dnej": 3}) == 3
    for x in (0, -1, 2.5, True, "3", None):
        with pytest.raises(ValueError):
            bl.chislo({"bez_luchshih_dnej": x})


VID = "kk30"
KART = {"id": VID, "dividendy": True, "den": "osnovnaya",
        "S1": {"tf_signala": "10m", "tf_vhoda": "10m", "napravleniya": "obe", "vyhod": {"srednyaya": {"tip": "net"}},
               "razryv_otkr": {"sila": "z", "okno": 10, "porog": 1.0, "cel": None, "vyhod_vremya": None}},
        "S2": {"tf_signala": "10m", "tf_vhoda": "10m", "napravleniya": "obe", "vyhod": {"srednyaya": {"tip": "net"}},
               "razryv_otkr": {"sila": "polosa_razryva", "okno": 10, "porog": 1.0, "cel": None, "vyhod_vremya": None}}}


def schitat(tmp_path, imya, **karta):
    var = tmp_path / imya / "var"
    var.mkdir(parents=True)
    (var / f"{VID}.json").write_text(json.dumps(KART), encoding="utf-8")
    (var / "KARTOCHKA_9.json").write_text(json.dumps({"karta": 9, "varianty": [VID], "opredelenie": "s_dividendami", "shkala": "kalendarnaya", **karta}), encoding="utf-8")
    ist = krug.istochnik(lambda tf: BARY, lambda tf: IND, sobytiya_tablica=sobytiya())
    out = tmp_path / imya / "out"
    (_, rez), = krug.schitat_kartochku(9, var, out, ist=ist, stavka_fn=S.stavka_const, log=lambda *a: None)
    return out, rez


def test_krug_pishet_tablicu_i_ne_menyaet_ostalnye_fajly(tmp_path):
    out, rez = schitat(tmp_path, "s", bez_luchshih_dnej=3)
    bez, _ = schitat(tmp_path, "b")
    assert not (bez / "KRUG_9_bez_luchshih.csv").exists()
    assert sorted(p.name for p in out.iterdir()) == sorted([p.name for p in bez.iterdir()] + ["KRUG_9_bez_luchshih.csv"])
    for p in bez.iterdir():
        assert (out / p.name).read_bytes() == p.read_bytes(), p.name              # прежние файлы побайтно прежние
    t = pd.read_csv(out / "KRUG_9_bez_luchshih.csv", dtype={"daty": str})
    assert len(t) == 8 and list(t.columns) == bl.KOLONKI and set(t["opredelenie"]) == {"s_dividendami", "bez_dividendov"}
    osn = pd.read_csv(out / "KRUG_9.csv")
    for e, isp in ((0, "zakrytie_t"), (1, "otkrytie_t1")):
        for sid in ("S1", "S2"):
            r = t[(t["opredelenie"] == "s_dividendami") & (t["ispolnenie"] == isp) & (t["strategiya"] == sid)].iloc[0]
            assert r["sharpe"] == pytest.approx(osn[osn["ispolnenie"] == isp].iloc[0][f"{sid}_sharpe_izbytochnyj"], rel=1e-8)
            assert len(r["daty"].split(";")) == 3 and r["n_dnej"] == 3 and r["sharpe_bez"] != r["sharpe"]
            p = getattr(rez[e], sid).port
            ozh = sorted(p.index[np.argsort(-p["trading_ret"].values, kind="stable")[:3]].strftime("%Y-%m-%d"))
            assert r["daty"].split(";") == ozh
            assert getattr(rez[e], sid).shest["sharpe_izbytochnyj"] == pytest.approx(r["sharpe"])


@pytest.mark.parametrize("x", [0, -2, 1.5, True, "3"])
def test_krug_oshibka_klyucha_do_scheta(tmp_path, x):
    var = tmp_path / "var"
    var.mkdir()
    (var / f"{VID}.json").write_text(json.dumps(KART), encoding="utf-8")
    (var / "KARTOCHKA_9.json").write_text(json.dumps({"karta": 9, "varianty": [VID], "bez_luchshih_dnej": x}), encoding="utf-8")
    with pytest.raises(ValueError, match="bez_luchshih_dnej"):
        krug.schitat_kartochku(9, var, tmp_path / "o", ist=object(), stavka_fn=S.stavka_const, log=lambda *a: None)
    assert not (tmp_path / "o").exists() or not list((tmp_path / "o").iterdir())


def test_sharpe_tablicy_raven_ps_shest_na_variante_bez_opredeleniya(tmp_path):
    """Круг без ключа `opredelenie`: одна строка на исполнение × стратегию, определение — по `dividendy` варианта."""
    var = tmp_path / "var"
    var.mkdir()
    (var / f"{VID}.json").write_text(json.dumps(KART), encoding="utf-8")
    (var / "KARTOCHKA_9.json").write_text(json.dumps({"karta": 9, "varianty": [VID], "bez_luchshih_dnej": 2}), encoding="utf-8")
    ist = krug.istochnik(lambda tf: BARY, lambda tf: IND, sobytiya_tablica=sobytiya())
    (v, rez), = krug.schitat_kartochku(9, var, tmp_path / "o", ist=ist, stavka_fn=S.stavka_const, log=lambda *a: None)
    t = pd.read_csv(tmp_path / "o" / "KRUG_9_bez_luchshih.csv")
    assert len(t) == 4 and set(t["opredelenie"]) == {"s_dividendami"} and (t["n_dnej"] == 2).all()
    assert ps.ISPOLNENIYA[0] in set(t["ispolnenie"]) and variant.hesh(v)
