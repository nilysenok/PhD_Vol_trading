"""K18, поле набора правил `ansambl` (усреднение по сетке параметров; определение — KARTOCHKA_6.md, «Определение ансамбля»).

Известный ответ: ансамбль из одного члена = обычный вариант побайтно; ансамбль из N членов = среднее N отдельных прогонов (net, позиция) на синтетике и на
разработке (пробный вариант вне списка F, 3 бумаги); сделок всего = сумма сделок членов / N без округления, средняя сделка — по сделкам членов, «сделок в год» и
экспозиция — по усреднённой дневной позиции. Честность: порча баров после t не меняет ряды ансамбля до t включительно. Мутанты: «комиссия по усреднённой позиции
со взаимозачётом» и «один член берёт параметр соседнего». Ошибки загрузки, хэш, ворота на синтетике во временном каталоге."""
import itertools
import json
import os
import subprocess
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr import metriki
from moex_volatility.kontr.pravila import ansambl, avtomat, dannye_tf, krug, pokazateli, pokazateli_schet as ps, signaly, srezy, variant, vorota
from test_kontr_pr_vorota import DANNYE, KOD, napisat_verify, sobytiya_sint

BUM3 = ("AFLT", "SBER", "LKOH")
PER = ps.Period(pd.Timestamp("2014-06-02"), pd.Timestamp("2018-12-31"), None, 0)        # 1d-мир S.bary_1d целиком (бары с первого дня)
SETKA = {"vhod.okno": [8, 15], "vhod.porog": [0.8, 1.2]}
TREND = {"rezhim": "po_trendu", "tf": "1d", "okno": 30}


def put(d, put_, v):
    ch = put_.split(".")
    for k in ch[:-1]:
        d = d[k]
    d[ch[-1]] = v


def vd(ans=None, okno=10, porog=1.0, napr="obe", trend=None, **verh):
    """Словарь карточки: S1 (z, выход |z| < 0,4) и S2 (полоса, выход — пересечение); оба с max_bar 5; `ans` — поле ansambl у обоих."""
    def ps_(vyhod):
        s = {"vhod": {"okno": okno, "porog": porog, "baza": "otnositelno_indeksa"}, "napravleniya": napr, "vyhod": vyhod}
        if trend:
            s["trend"] = dict(trend)
        if ans is not None:
            s["ansambl"] = {k: list(v) for k, v in ans.items()}
        return s
    return {"id": "t", "S1": ps_({"srednyaya": {"tip": "z", "z": 0.4}, "max_bar": 5}),
            "S2": ps_({"srednyaya": {"tip": "peresechenie"}, "max_bar": 5}), **verh}


def chleny_slovari(ans, **kw):
    """Обычные варианты (словари) по членам сетки — собраны здесь, без variant.chleny: ключи по алфавиту, декартово произведение."""
    kl = sorted(ans)
    out = []
    for c in itertools.product(*(ans[k] for k in kl)):
        d = vd(None, **kw)
        for sid in ("S1", "S2"):
            for k, v in zip(kl, c):
                put(d[sid], k, v)
        out.append(d)
    return out


def mir1d(n=700, seed=2):
    b = S.bary_1d(n, seed, bumagi=BUM3)
    ind = S.indeks_1d(n)
    return signaly.Istochnik(lambda tf: b, lambda tf: ind), b, ind


def schet(ist, d, bum=BUM3, per=PER):
    return ps.schitat_variant(ist, variant.iz_slovarya(d), per, S.stavka_const, es=(0, 1), bumagi=bum)


def pozicii_chlenov(ist, plain, sid, e, t):
    """Знаковая позиция члена по барам бумаги: прямой прогон автомата (без пайплайна показателей)."""
    v = variant.iz_slovarya(plain)
    p = getattr(v, sid)
    nab = signaly.gotovit(ist, t, sid, p, v.dividendy, v.den)
    x = avtomat.zapusk(nab, np.ones(len(nab.c), dtype=bool), 0, len(nab.c), avtomat.parametry(p, e, ps.KOMISSIYA))
    return x[0]


def rashozhdeniya(ist, ra, plain, bum=BUM3, per=PER):
    """Расхождения результата ансамбля `ra` ({e: Rezultat}) с ожиданием по N отдельным прогонам `plain` (словари обычных вариантов). Пусто — совпало."""
    rch = [schet(ist, d, bum, per) for d in plain]
    n = len(plain)
    bad = []
    for e in (0, 1):
        for sid in ("S1", "S2"):
            a, ms = getattr(ra[e], sid), [getattr(r[e], sid) for r in rch]
            if a.n_chlenov != n:
                bad.append((e, sid, "n_chlenov"))
            if len(a.sdelki) != sum(len(m.sdelki) for m in ms):
                bad.append((e, sid, "sdelki_vsego"))
            for i, t in enumerate(bum):
                vh = ist.ryad("1d", "osnovnaya", t, False, variant.iz_slovarya(plain[0]).den)
                a_, b_ = ps._granicy(vh.t.astype("datetime64[ns]").astype("datetime64[D]"), per.nachalo, per.konec)     # окно показателей (дневной бар = бар шага)
                poz = np.mean([pozicii_chlenov(ist, d, sid, e, t) for d in plain], axis=0)[a_:b_]  # знаковое среднее позиций членов
                net = np.mean([m.ryady[t]["net"] for m in ms], axis=0)                              # среднее net членов (комиссия у каждого своя)
                r = a.ryady[t]
                if not np.allclose(r["net"], net, rtol=1e-10, atol=1e-14):
                    bad.append((e, sid, t, "net"))
                if len(r["poz"]) != len(poz) or not np.allclose(r["poz"], np.abs(poz), rtol=1e-10, atol=1e-14):
                    bad.append((e, sid, t, "poz"))
                if len(a.sdelki_tik[t]) != sum(len(m.sdelki_tik[t]) for m in ms):
                    bad.append((e, sid, t, "sdelki_tik"))
                ap = np.abs(poz)
                q = np.where(((ap > 0) | (net != 0)) & (ap == 0), pokazateli.EPS_POZ, ap)
                mt = metriki.metriki_bumagi(q, net)                                                  # «сделок в год», экспозиция — по усреднённому ряду
                for k in ("sdelok_v_god", "ekspoziciya_pct", "dohodnost_pct", "prosadka_pct"):
                    if not np.isclose(a.met[i][k], mt[k], rtol=1e-9, atol=1e-12):
                        bad.append((e, sid, t, k))
            do = np.mean(np.vstack([m.sdelki for m in ms])[:, 2]) * 100
            pos_ = np.mean(np.vstack([m.sdelki for m in ms])[:, 2] - np.vstack([m.sdelki for m in ms])[:, 3]) * 100
            it = pokazateli.sdelki_itogi(a.sdelki, a.n_chlenov)
            if not (it[0] == sum(len(m.sdelki) for m in ms) / n and np.isclose(it[1], do) and np.isclose(it[2], pos_)):
                bad.append((e, sid, "itogi_sdelok"))
    return bad


# --- известный ответ ------------------------------------------------------------------------------------------------------------------

def test_ansambl_iz_odnogo_chlena_ravna_obychnomu_pobajtno(tmp_path):
    ist, _, _ = mir1d()
    for kw in (dict(), dict(napr="dlinnye", trend=TREND)):
        a = schet(ist, vd({"vhod.okno": [10]}, **kw))
        b = schet(ist, vd(None, **kw))
        for e in (0, 1):
            for sid in ("S1", "S2"):
                x, y = getattr(a[e], sid), getattr(b[e], sid)
                assert x.n_chlenov == 1 and x.shest == y.shest and np.array_equal(x.sdelki, y.sdelki)
                assert x.port.equals(y.port) and all(a_.keys() == b_.keys() for a_, b_ in ((x.ryady, y.ryady),))
                for t in BUM3:
                    for k in ("net", "poz", "q", "dni"):
                        assert np.array_equal(x.ryady[t][k], y.ryady[t][k]), (e, sid, t, k)
                    assert x.met[BUM3.index(t)] == y.met[BUM3.index(t)] and np.array_equal(x.sdelki_tik[t], y.sdelki_tik[t])
            assert a[e].korr == b[e].korr and a[e].gody == b[e].gody
        va, vb = variant.iz_slovarya(vd({"vhod.okno": [10]}, **kw)), variant.iz_slovarya(vd(None, **kw))
        ta, tb = krug.tablicy(va, a), krug.tablicy(vb, b)
        assert all({k: v for k, v in x.items() if k != "hesh_varianta"} == {k: v for k, v in y.items() if k != "hesh_varianta"} for x, y in zip(ta[0], tb[0]))
        assert ta[1] == tb[1] and ta[2] == tb[2]
        d = tmp_path / str(len(kw))
        krug.zapisat(d / "a", "K", *ta)
        krug.zapisat(d / "b", "K", *tb)
        for f in ("K_gody.csv", "K_tikery.csv"):
            assert (d / "a" / f).read_bytes() == (d / "b" / f).read_bytes()
        assert [x.split(",")[:-1] for x in (d / "a" / "K.csv").read_text().splitlines()] == [x.split(",")[:-1] for x in (d / "b" / "K.csv").read_text().splitlines()]


def test_ansambl_iz_dvuh_chlenov_ravna_sredhemu_dvuh_prognozov():
    ist, _, _ = mir1d()
    ans = {"vhod.okno": [8, 15]}
    for kw in (dict(napr="dlinnye", trend=TREND), dict(napr="obe")):                       # обе стороны: позиции членов разного знака в среднем гасят друг друга
        ra = schet(ist, vd(ans, **kw))
        assert rashozhdeniya(ist, ra, chleny_slovari(ans, **kw)) == [], kw
        assert sum(len(ra[0].S1.sdelki_tik[t]) for t in BUM3) > 0


def test_ansambl_iz_chetyreh_chlenov_i_sdelok_vsego_drobno():
    ist, _, _ = mir1d()
    ra = schet(ist, vd(SETKA, napr="dlinnye"))
    assert rashozhdeniya(ist, ra, chleny_slovari(SETKA, napr="dlinnye")) == []
    v = variant.iz_slovarya(vd(SETKA, napr="dlinnye"))
    krug_, gody, tik = krug.tablicy(v, ra)
    for e in (0, 1):
        for sid in ("S1", "S2"):
            rs = getattr(ra[e], sid)
            assert rs.n_chlenov == 4
            assert krug_[e][f"sdelok_vsego_{sid}"] == len(rs.sdelki) / 4                         # сумма сделок четырёх членов / 4, округления нет
            assert krug_[e][f"sdelok_vsego_{sid}"] != int(krug_[e][f"sdelok_vsego_{sid}"]) or len(rs.sdelki) % 4 == 0
    assert any(len(ra[e].S1.sdelki) % 4 or len(ra[e].S2.sdelki) % 4 for e in (0, 1))              # хоть где-то дробное: проверка не вырождена
    drobnye = [r["sdelok_vsego"] for r in tik if r["sdelok_vsego"] != int(r["sdelok_vsego"])]
    assert drobnye, "по бумагам тоже должны быть дробные"


def test_ansambl_ne_menyaet_pozicii_odnogo_pri_odinakovyh_chlenah():
    """Все члены одинаковы (сетка из одного значения, повторённого дважды) — ряды те же, что у обычного варианта, сделок вдвое больше, делённых на 2 — столько же."""
    ist, _, _ = mir1d()
    a = schet(ist, vd({"vhod.okno": [10, 10]}))
    b = schet(ist, vd(None))
    for e in (0, 1):
        for sid in ("S1", "S2"):
            x, y = getattr(a[e], sid), getattr(b[e], sid)
            assert len(x.sdelki) == 2 * len(y.sdelki) and x.n_chlenov == 2
            assert pokazateli.chislo_sdelok(x.sdelki, 2) == len(y.sdelki)
            for t in BUM3:
                assert np.allclose(x.ryady[t]["net"], y.ryady[t]["net"], rtol=1e-12, atol=1e-15)


# --- ансамбль при den = osnovnaya, baza = otnositelno_indeksa, dividendy = true ---------------------------------------------------------

def mir10m():
    b10 = S.bary_10m(150, 3, bumagi=BUM3)
    i10 = S.indeks_iz_10m(b10)["10m"]
    bary = lambda tf: b10 if tf == "10m" else pytest.fail(f"запрошен ТФ {tf}: при den = osnovnaya дневной файл не читается")
    ist0 = signaly.Istochnik(bary, lambda tf: i10)
    sob = {}
    for t in BUM3:
        r = ist0.ryad("1d", "osnovnaya", t, False, "osnovnaya")
        d64 = r.t.astype("datetime64[ns]").astype("datetime64[D]")
        sob[t] = [(d64[g - 1], 0.05 * r.c[g - 1]) for g in (50, 90, 130)]
    return signaly.Istochnik(bary, lambda tf: i10, sob)


def test_ansambl_pri_den_osnovnaya_baza_otnositelno_indeksa_i_dividendah():
    ist = mir10m()
    per = ps.Period(pd.Timestamp("2019-03-04"), pd.Timestamp("2019-09-30"), None, 0)
    ans = {"vhod.okno": [6, 10], "vhod.porog": [0.8, 1.2]}
    kw = dict(napr="dlinnye", den="osnovnaya", dividendy=True)
    ra = schet(ist, vd(ans, **kw), BUM3, per)
    assert rashozhdeniya(ist, ra, chleny_slovari(ans, **kw), BUM3, per) == []
    bez = schet(ist, vd(ans, **{**kw, "dividendy": False}), BUM3, per)
    assert any(not np.allclose(ra[0].S1.ryady[t]["net"], bez[0].S1.ryady[t]["net"]) for t in BUM3)      # дивиденды в ансамбле действуют
    assert sum(len(ra[e].S1.sdelki) for e in (0, 1)) > 0


def test_razrabotka_ansambl_probnyj_variant_ravnyj_sredhemu_chlenov():
    """Пробный вариант вне списка F (окно {30, 60} × порог {1,8; 2,2}, время 7, длинные, дивиденды, den = osnovnaya), 3 бумаги, данные разработки."""
    if not (dannye_tf.KATALOG / "razrabotka" / "bars_10m.parquet").exists():
        pytest.skip("нет out/pravila/razrabotka (сборка K12)")
    ist = krug.istochnik_razrabotki()
    ans = {"vhod.okno": [30, 60], "vhod.porog": [1.8, 2.2]}
    kw = dict(napr="dlinnye", den="osnovnaya", dividendy=True)
    bum = ("SBER", "LKOH", "MTLR")
    ra = schet(ist, vd(ans, **kw), bum, ps.RAZRABOTKA)
    assert rashozhdeniya(ist, ra, chleny_slovari(ans, **kw), bum, ps.RAZRABOTKA) == []
    assert ra[0].period.endswith("30.12.2021") and len(ra[0].S1.sdelki) > 0


# --- честность: порча баров после t не меняет ряды ансамбля до t ---------------------------------------------------------------------

def isportit_1d(b, ind, tc, seed=1):
    rng = np.random.default_rng(seed)
    def isp(df):
        d = df.copy()
        m = (d["datetime"] > tc).values
        f = np.exp(0.2 * rng.standard_normal(m.sum()))
        for c in ("open", "high", "low", "close"):
            d.loc[m, c] = d.loc[m, c].values * f
        return d
    return {t: isp(df) for t, df in b.items()}, isp(ind)


def test_chestnost_porcha_posle_t_ne_menyaet_ansambl_do_t():
    ist, b, ind = mir1d(400)
    tc = pd.Timestamp("2015-08-14")
    bp, ip = isportit_1d(b, ind, tc)
    istp = signaly.Istochnik(lambda tf: bp, lambda tf: ip)
    for kw in (dict(napr="obe"), dict(napr="dlinnye", trend=TREND)):
        a, p = schet(ist, vd(SETKA, **kw)), schet(istp, vd(SETKA, **kw))
        for e in (0, 1):
            for sid in ("S1", "S2"):
                for t in BUM3:
                    ra, rp = getattr(a[e], sid).ryady[t], getattr(p[e], sid).ryady[t]
                    do = ra["dni"] <= np.datetime64(tc, "D")
                    assert do.sum() > 200
                    assert np.array_equal(ra["net"][do], rp["net"][do]) and np.array_equal(ra["poz"][do], rp["poz"][do]), (kw, e, sid, t)
        assert any(not np.allclose(a[0].S1.ryady[t]["net"], p[0].S1.ryady[t]["net"]) for t in BUM3)         # контроль: после t порча результат меняет


# --- мутанты: определение карточки зафиксировано тестом --------------------------------------------------------------------------------

def test_mutant_komissiya_po_usrednyonnoj_pozicii_so_vzaimozachyotom_pojman(monkeypatch):
    ist, _, _ = mir1d()
    ans = {"vhod.okno": [8, 15], "vhod.porog": [0.8, 1.2]}
    plain = chleny_slovari(ans, napr="obe")
    assert rashozhdeniya(ist, schet(ist, vd(ans, napr="obe")), plain) == []                 # правка проходит
    orig = ansambl.usrednit

    def mutant(summa, n):
        pos, gro, _, sdel = orig(summa, n)
        kom = {e: {t: ps.KOMISSIYA * np.abs(np.diff(p, prepend=0.0)) for t, p in pos[e].items()} for e in pos}     # комиссия по среднему со взаимозачётом
        return pos, gro, kom, sdel
    monkeypatch.setattr(ansambl, "usrednit", mutant)
    bad = rashozhdeniya(ist, schet(ist, vd(ans, napr="obe")), plain)
    assert bad and any(x[-1] == "net" for x in bad)                                         # на мутанте net расходится со средним net членов


@pytest.mark.parametrize("pole,sosed", [("porog", 1), ("okno", 2)])
def test_mutant_odin_chlen_beryot_parametr_sosedyego_pojman(monkeypatch, pole, sosed):
    """Члены сетки: 0 = (окно 8, порог 0,8), 1 = (8; 1,2), 2 = (15; 0,8), 3 = (15; 1,2). Мутант: член 0 берёт порог члена 1 либо окно члена 2 (значение соседа
    отличается от собственного — мутант не пустой)."""
    ist, _, _ = mir1d()
    plain = chleny_slovari(SETKA, napr="dlinnye")
    assert rashozhdeniya(ist, schet(ist, vd(SETKA, napr="dlinnye")), plain) == []
    orig = variant.chleny
    assert getattr(orig(variant.iz_slovarya(vd(SETKA)).S1)[0].vhod, pole) != getattr(orig(variant.iz_slovarya(vd(SETKA)).S1)[sosed].vhod, pole)

    def mutant(p):
        c = orig(p)
        if p.ansambl is not None:
            c[0] = replace(c[0], vhod=replace(c[0].vhod, **{pole: getattr(c[sosed].vhod, pole)}))        # член 0 берёт параметр соседа
        return c
    monkeypatch.setattr(variant, "chleny", mutant)
    bad = rashozhdeniya(ist, schet(ist, vd(SETKA, napr="dlinnye")), plain)
    assert bad and any(x[-1] in ("net", "poz") for x in bad)


# --- загрузка: умолчание, хэш, ошибки ------------------------------------------------------------------------------------------------

def test_umolchanie_null_heshi_i_chleny():
    v0 = variant.iz_slovarya(vd(None))
    vn = variant.iz_slovarya({**vd(None), "S1": {**vd(None)["S1"], "ansambl": None}})
    assert v0.S1.ansambl is None and variant.hesh(v0) == variant.hesh(vn)
    assert "ansambl" not in json.dumps(variant._bez_novyh_umolchanij(variant.v_slovar(v0)))
    va = variant.iz_slovarya(vd({"vhod.okno": [20, 50]}))
    assert variant.hesh(va) != variant.hesh(v0)
    assert variant.hesh(va) != variant.hesh(variant.iz_slovarya(vd({"vhod.okno": [20, 100]})))
    assert variant.chleny(v0.S1) == [v0.S1]
    c = variant.chleny(variant.iz_slovarya(vd({"vhod.porog": [1.5, 2.0], "vhod.okno": [20, 50, 100]})).S1)
    assert [(x.vhod.okno, x.vhod.porog) for x in c] == [(o, p) for o in (20, 50, 100) for p in (1.5, 2.0)]        # ключи по алфавиту: okno, porog
    assert all(x.ansambl is None for x in c)
    assert [x.vhod.okno for x in variant.chleny(variant.iz_slovarya(vd({"vhod.okno": [100, 20]})).S1)] == [100, 20]    # порядок значений — как в карточке
    assert len(variant.chleny(variant.iz_slovarya(vd({"vhod.okno": list(range(10, 60))})).S1)) == 50


@pytest.mark.parametrize("izm,tekst", [
    (lambda d: d["S1"].update(parametry={"rezhim": "svoi", "setka": {"vhod.okno": [10, 20]}}, ansambl={"vhod.porog": [1.0, 2.0]}), "несовместим"),
    (lambda d: d["S1"].update(otbor={"n_sil": 2}, ansambl={"vhod.porog": [1.0, 2.0]}), "n_sil"),
    (lambda d: d["S2"].update(otbor={"pribylnost": {"okno_let": 2, "min_summa": 0.0}}, ansambl={"vhod.porog": [1.0]}), "pribylnost"),
    (lambda d: d["S1"].update(ansambl={"vhod.okno": list(range(10, 61))}), "51 членов"),
    (lambda d: d["S1"].update(ansambl={"vhod.okno": list(range(10, 16)), "vhod.porog": [1.0 + i / 10 for i in range(9)]}), "54 членов"),
    (lambda d: d["S1"].update(ansambl={}), "пустой"),
    (lambda d: d["S1"].update(ansambl={"vhod.okno": []}), "непустой список"),
    (lambda d: d["S1"].update(ansambl={"vhod.okno": 20}), "непустой список"),
    (lambda d: d["S1"].update(ansambl={"vhod.okno": ["a"]}), "числа"),
    (lambda d: d["S1"].update(ansambl={"vhod.okno": [True]}), "числа"),
    (lambda d: d["S1"].update(ansambl={"vhod.okno": [20.5]}), "целое"),
    (lambda d: d["S1"].update(ansambl={"vhod.okno": [1000]}), "вне 2..500"),
    (lambda d: d["S1"].update(ansambl={"vhod.net_takogo": [1]}), "нет поля"),
    (lambda d: d["S1"].update(ansambl={"tf_signala": [1]}), "не числовое"),
    (lambda d: d["S1"].update(ansambl={"vhod.razvorot": [0, 1]}), "не числовое"),
    (lambda d: d["S1"].update(ansambl={"dop.serija.n": [3, 4]}), "равен null"),
    (lambda d: d["S1"].update(ansambl=[1, 2]), "ожидался объект"),
    (lambda d: d["S2"].update(ansambl={"vhod.porog": [0.0, 1.0]}), "vhod.porog"),
])
def test_oshibki_zagruzki_ansambl(izm, tekst):
    d = vd(None)
    izm(d)
    with pytest.raises(variant.VariantOshibka, match=tekst):
        variant.iz_slovarya(d)


def test_ansambl_dopustimo_i_opisano():
    assert "ansambl" in dict(variant.opisanie_poley()) and "ansambl" in variant.puti()
    v = variant.iz_slovarya(vd({"vhod.okno": list(range(10, 20)), "vhod.porog": [1.0, 1.5, 2.0, 2.5, 3.0]}))        # ровно 50 членов — допустимо
    assert len(variant.chleny(v.S1)) == 50


# --- ворота: тот же код (синтетика во временном каталоге) ---------------------------------------------------------------------------

VID = "vans"


@pytest.fixture
def sreda_vorot(tmp_path):
    doc, kat, var = tmp_path / "doc", tmp_path / "kat", tmp_path / "var"
    for d in (doc, kat, var):
        d.mkdir()
    (kat / "vorota").mkdir()
    b10 = S.bary_10m(100, 5, start="2025-09-01")
    pd.concat([dannye_tf.agregirovat(df, "10m").assign(ticker=t) for t, df in b10.items()], ignore_index=True).to_parquet(kat / "vorota" / "bars_10m.parquet")
    ind = S.indeks_iz_10m(b10)["10m"]
    ind.assign(ticker="IMOEX").to_parquet(kat / "vorota" / "indeks_10m.parquet")
    subprocess.run(["git", "init", "-q"], cwd=doc, check=True)
    (doc / "KARTOCHKA_9.md").write_text(f"Карточка круга 9\nВарианты: {VID}\n", encoding="utf-8")
    subprocess.run(["git", "add", "KARTOCHKA_9.md"], cwd=doc, check=True)
    s = {"vhod": {"okno": 10, "porog": 1.0}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 5},
         "ansambl": {"vhod.okno": [6, 10, 14], "vhod.porog": [0.8, 1.2]}}
    (var / f"{VID}.json").write_text(json.dumps({"id": VID, "S1": s, "S2": s, "den": "osnovnaya"}), encoding="utf-8")
    napisat_verify(doc, VID, var / f"{VID}.json")
    reestr = tmp_path / "VOROTA_REESTR.csv"
    ist = vorota.realnyj_istochnik(katalog=kat, reestr=reestr, doc=doc, kod=KOD, dannye_=DANNYE)
    sob = sobytiya_sint(start="2025-09-01", n=100, s="2025-09-15", dlina=70, shag=20)             # K19: синтетические выплаты вместо dividendy.csv
    return dict(var=var, ist=ist, out=tmp_path / "out", b10=b10, ind=ind, sob=sob)


def test_vorota_schitayut_variant_s_ansamblem_tem_zhe_kodom(sreda_vorot):
    s = sreda_vorot
    os.environ.pop(dannye_tf.TOKEN_ENV, None)
    rez = vorota.zapusk(VID, s["out"], istochnik=s["ist"], varianty_dir=s["var"], stavka_fn=S.stavka_const, sobytiya_tablica=s["sob"])
    assert set(rez) == {0, 1} and os.environ.get(dannye_tf.TOKEN_ENV) is None
    v = variant.zagruzit(s["var"] / f"{VID}.json")
    assert len(variant.chleny(v.S1)) == 6
    b10 = {tk: dannye_tf.agregirovat(df, "10m") for tk, df in s["b10"].items()}
    ist = krug.istochnik(lambda tf: b10, lambda tf: s["ind"], dannye_tf.VOROTA_KONEC, s["sob"])
    drobnye = torgovali = 0
    for suf, div in (("", True), ("_bezdiv", False)):                              # K19: основное определение — с дивидендами, справочное — без
        t = pd.read_csv(s["out"] / f"VOROTA_{VID}{suf}.csv", dtype={"hesh_varianta": str})
        vd = replace(v, dividendy=div)
        assert list(t["srez"]) == ["osnovnoj"] * 2 + ["2022_2025"] * 2 + ["2026_01_02"] * 2 and (t["hesh_varianta"] == variant.hesh(vd)[:16]).all()
        pryamo = ps.schitat_variant(ist, vd, ps.VOROTA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
        a, _, _ = srezy.tablicy(vd, pryamo)
        assert len(a) == 6
        for i, row in enumerate(a):
            assert t.loc[i, "srez"] == row["srez"]
            for k in ("S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj", "S1_dohodnost_pct", "S2_prosadka_pct", "korrelyaciya", "sdelok_vsego_S1",
                      "sdelok_vsego_S2", "sr_sdelka_posle_pct_S1"):
                pusto = row[k] is None or (isinstance(row[k], float) and np.isnan(row[k]))            # K20: в срезе 2026_01_02 часть показателей пуста
                assert (pd.isna(t.loc[i, k]) if pusto else np.isclose(t.loc[i, k], row[k], rtol=1e-8, equal_nan=True)), (suf, i, k)
            if i < 2:                                                              # срез osnovnoj: сумма по членам / N
                assert np.isclose(t.loc[i, "sdelok_vsego_S1"], len(pryamo[i].S1.sdelki) / 6)
        xs = t["sdelok_vsego_S1"].dropna().tolist() + t["sdelok_vsego_S2"].dropna().tolist()
        torgovali += sum(xs)
        drobnye += any(x != int(x) for x in xs)
    assert torgovali > 0
    assert drobnye                                                                 # сумма / N не округляется
