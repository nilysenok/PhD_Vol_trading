"""K10, круг 6: известный ответ для критериев Q01–Q07 (маленькие сетки) и сверка с независимой реализацией «в лоб» на синтетическом кубе (Шарп — прямо из позиций и цен, без ячеек куба)."""
from unittest import mock

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug3_sborka, krug6_chestnost as c6, krug6_varianty as kv, krug6_vybor as v6, krug_chestnost as kc, tri_ispolneniya as isp

TICKERY = kc.TICKERY


def _setka(sg, rg, eg):
    return mock.patch.object(dvizhok, "seti", lambda sid: (sg, rg, eg))


def _sig(xs, ys=(None,)):
    return [{"x": x, "y": y} for x in xs for y in ys]


# ---------- известный ответ на маленьких сетках ----------

def test_znacheniya_porjadok_pervogo_poyavleniya_i_otkaz_ne_proizvedeniyu():
    V, nval = v6.znacheniya([{"a": 5, "b": None}, {"a": 5, "b": 1.0}, {"a": 2, "b": None}, {"a": 2, "b": 1.0}])
    assert nval == [2, 2] and V.tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
    with pytest.raises(ValueError):
        v6.znacheniya([{"a": 1, "b": 1}, {"a": 1, "b": 2}, {"a": 2, "b": 1}])


def test_sosedi_signalov_reshetka_3x3_ugol_rebro_centr():
    sg = [{"p": p, "q": q} for p in (10, 20, 30) for q in (1.5, 2.0, 2.5)]
    nb = v6.sosedi_signalov(sg)
    assert [len(x) for x in nb] == [2, 3, 2, 3, 4, 3, 2, 3, 2]
    assert sorted(nb[4]) == [1, 3, 5, 7] and sorted(nb[0]) == [1, 3]                        # диагонали не соседи
    nb2 = v6.sosedi_signalov(list(reversed(sg)))                                           # порядок в сетке не важен: шаг по упорядоченным значениям
    assert sorted(nb2[0]) == [1, 3] and sorted(nb2[8]) == [5, 7]                             # [0] = (30; 2,5): соседи (30; 2,0) и (20; 2,5)


def test_ocenka_sosedej_izvestnyj_otvet_s_krayami():
    sg, rg, eg = _sig([1, 2, 3, 4]), [{"r": 0}, {"r": 1}], [{"e": 0}, {"e": 1}]
    sh = np.arange(16, dtype=float) ** 2 / 10                                              # k = (i·2 + j)·2 + l; сигнал i — блок из 4 комбинаций
    with _setka(sg, rg, eg):
        sc = v6.ocenka_sosedej(sh, "S1").reshape(4, 4)
    a = sh.reshape(4, 4)
    assert np.allclose(sc[0], (a[0] + a[1]) / 2, rtol=0, atol=1e-9)                        # край: сам + один сосед
    assert np.allclose(sc[1], (a[0] + a[1] + a[2]) / 3, rtol=0, atol=1e-9)                 # середина: сам + два
    assert np.allclose(sc[3], (a[2] + a[3]) / 2, rtol=0, atol=1e-9)


def test_ocenka_sosedej_sglazhivanie_menyaet_vybor_otnositelno_syrogo_maksimuma():
    """Одинокий пик (сосед плохой) проигрывает плато из хороших соседей."""
    sg, rg, eg = _sig([1, 2, 3, 4, 5]), [{"r": 0}], [{"e": 0}]
    sh = np.array([0.5, 0.5, 0.5, -0.5, 0.9])
    with _setka(sg, rg, eg):
        sc = v6.ocenka_sosedej(sh, "S1")
    assert int(np.argmax(sh)) == 4 and int(np.argmax(sc)) == 0, (sh, sc)                     # оценки 0,5 · 0,5 · 0,167 · 0,3 · 0,2: ничья 0 и 1 — меньший индекс


def test_luchshaya_po_otdelnosti_izvestnyj_otvet_i_otlichie_ot_polnogo_maksimuma():
    sg, rg, eg = _sig([1, 2, 3], (10, 20)), [{"w": 0}, {"w": 1}], [{"q": 5}, {"q": 6}, {"q": 7}]
    fx, fy, fw, fq = [0.0, 3.0, 1.0], [2.0, 0.0], [0.0, -1.0], [1.0, 5.0, 2.0]
    sh = np.zeros(36)
    for k in range(36):
        i, rest = divmod(k, 6)
        sh[k] = fx[i // 2] + fy[i % 2] + fw[rest // 3] + fq[rest % 3]
    with _setka(sg, rg, eg):
        k = v6.luchshaya_po_otdelnosti(sh, "S1")
        k2 = v6.luchshaya_po_otdelnosti(np.stack([sh, sh * 0.5]), "S1")                       # общие на две бумаги: масштаб не меняет выбор
    assert k == k2 == 13 and int(np.argmax(sh)) == 13                                          # x = 2-е, y = 10, w = 0, q = 6 → k = ((2·2 + 0)·... ) = 13
    sh2 = sh.copy()
    sh2[11] += 20.0                                                                            # пик в комбинации (x = 1-е, y = 20, w = 1, q = 7): полный максимум уходит туда
    with _setka(sg, rg, eg):
        k3 = v6.luchshaya_po_otdelnosti(sh2, "S1")
    assert int(np.argmax(sh2)) == 11 and k3 == 16                                              # по отдельности: x2 (3), y1 (2), w1 (−1 + 20/18 > 0), q2 (5) → k = (2·2 + 1)·3 + 1 = 16


def test_plato_bumagi_i_plato_obshchij_izvestnyj_otvet():
    sg, rg, eg = _sig([1, 2, 3]), [{"r": 0}, {"r": 1}], [{"e": 0}, {"e": 1}]                 # блок сигнала — 4 комбинации
    a = np.array([3, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0], float)                                  # A: средние блоков 0,75 · 1 · 0 (пик 3 в сигнале 0 не делает плато)
    b = np.array([0, 0, 0, 0, 2, 2, 2, 2, 1, 1, 1, 1], float)                                  # B: 0 · 2 · 1
    c = np.array([0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0], float)                                  # C: 0 · 0 · 1,25
    with _setka(sg, rg, eg):
        ra, rb = v6.plato_bumagi(a, "S1", n=2), v6.plato_bumagi(b, "S1", n=2)
        ob_ab = v6.plato_obshchij(np.stack([a, b]), "S1", n=2)
        ob_ac = v6.plato_obshchij(np.stack([a, c]), "S1", n=2)
    assert ra["ks"].tolist() == [4, 5] and rb["ks"].tolist() == [4, 5]                         # сигнал 1: наибольшее среднее блока (ничья внутри блока — меньший индекс); пик 3 у A в сигнале 0 плато не делает
    assert [r["ks"].tolist() for r in ob_ab] == [[4, 5], [4, 5]]                                # общий: средние по бумагам 0,375 · 1,5 · 0,5 → сигнал 1
    assert [r["ks"].tolist() for r in ob_ac] == [[8, 9], [8, 9]]                                # общий: 0,375 · 0,5 · 0,625 → сигнал 2 и у A (сам A выбрал бы сигнал 1)


def test_vo_vremeni_dva_etapa_izvestnyj_otvet():
    sh1 = np.array([9, 8, 7, 6, 6, 6, 1, 0, 0, 0], float)                                      # 5 лучших: 0, 1, 2 и две из трёх шестёрок — меньшие индексы 3, 4
    sh2 = np.array([0, 1, 2, 3, 4, 9, 9, 9, 9, 9], float)
    r = v6.vo_vremeni(sh1, sh2, n1=5, n2=2)
    assert r["ks"].tolist() == [4, 3] and r["ocenki"].tolist() == [4.0, 3.0]                  # индексы 5–9 с большим sh2 отсечены первым шагом
    assert v6.vo_vremeni(sh1, np.zeros(10), n1=5, n2=2)["ks"].tolist() == [0, 1]              # ничья на втором шаге — меньший индекс


def test_postoyanstvo_porog_rastet_po_10_punktov():
    K = 20
    def god(top):                                                                              # комбинации из top — наивысшие по убыванию, остальные ниже (ничьи по индексу)
        s = np.zeros(K)
        for r, k in enumerate(top):
            s[k] = 100 - r
        return s
    shs = [god([0, 1, 4, 5]), god([1, 2, 4, 6]), god([1, 3, 4, 7])]
    ks, p = v6.postoyanstvo(shs, min_n=2)
    assert p == 20 and ks.tolist() == [1, 4]                                                    # при 10 % (2 комбинации) пересечение {1}: меньше 2 → 20 % (4): {1, 4}
    ks, p = v6.postoyanstvo(shs, min_n=1)
    assert p == 10 and ks.tolist() == [1]
    ks, p = v6.postoyanstvo([np.arange(15.0)] * 3, min_n=2)                                    # ⌈15·10/100⌉ = 2
    assert p == 10 and ks.tolist() == [13, 14]
    ks, p = v6.postoyanstvo([np.arange(15.0), -np.arange(15.0), np.arange(15.0)], min_n=3)      # противоположные годы: пересечение 2n−15 комбинаций; ≥ 3 при n = 9, то есть 60 %
    assert p == 60 and ks.tolist() == [6, 7, 8]


# ---------- сверка с независимой реализацией «в лоб» на синтетическом кубе ----------

def sharpe_pryamo(kub, sid, t, e, a, b, ic=0):
    """Шарп комбинаций по строкам [a, b): чистая доходность из позиций и цен (isp.chistaya), без ячеек куба."""
    P, c = np.asarray(kub.poz(sid, t), float), kub.ceny(t)
    net = isp.chistaya(P[:, :b], e, c["lr"][:b], c["lo"][:b], c["lc"][:b], isp.KOMISSII[ic])[:, a:b]
    sd = net.std(axis=1, ddof=1)
    return np.round(np.where(sd > 1e-12, net.mean(axis=1) * np.sqrt(252) / np.where(sd > 0, sd, 1.0), 0.0), 9)


def okna(kub, t, god):
    """Строки: «okno» — расширяющееся окно года god; «do_y2» — до конца god−2 целиком; «y1» — год god−1 без последней сессии; «y2», «y3» — годы god−2, god−3 целиком."""
    g = lambda y: kub.granicy_goda(t, y)
    a0 = g(kub.goda[0])[0]
    return {"okno": (a0, g(god - 1)[1] - 1), "do_y2": (a0, g(god - 2)[1]), "y1": (g(god - 1)[0], g(god - 1)[1] - 1), "y2": g(god - 2), "y3": g(god - 3)}


def ref_vybor(kub, poisk, sid, t, god, e, sg, rg, eg):
    ns, nr, ne = len(sg), len(rg), len(eg)
    K, m = ns * nr * ne, nr * ne
    yr = lambda tt, y: sharpe_pryamo(kub, sid, tt, e, *okna(kub, tt, god)[y])
    ok = {tt: yr(tt, "okno") for tt in TICKERY}
    luchshie = lambda x, n: sorted(range(len(x)), key=lambda k: (-x[k], k))[:n]
    if poisk in ("q01", "q02"):
        h = list(ok.values()) if poisk == "q01" else [ok[t]]
        sr = [round(float(np.mean([np.mean(x[i * m:(i + 1) * m]) for x in h])), 9) for i in range(ns)]
        i = max(range(ns), key=lambda i: (sr[i], -i))
        top = [i * m + j for j in luchshie(ok[t][i * m:(i + 1) * m], 50)]
        return top, [ok[t][k] for k in top]
    if poisk in ("q03", "q04"):
        hm = ok[t] if poisk == "q03" else np.mean([ok[tt] for tt in TICKERY], axis=0)
        kombo = [(sg[k // m], rg[(k // ne) % nr], eg[k % ne]) for k in range(K)]
        vyb = {}
        for b, key in [(b, key) for b, bl in enumerate((sg, rg, eg)) for key in sorted(bl[0])]:
            znach = []
            for it in (sg, rg, eg)[b]:
                if it[key] not in znach:
                    znach.append(it[key])
            sred = [round(float(np.mean([hm[k] for k in range(K) if kombo[k][b][key] == u])), 9) for u in znach]
            vyb[(b, key)] = znach[max(range(len(znach)), key=lambda q: (sred[q], -q))]
        k = next(k for k in range(K) if all(kombo[k][b][key] == u for (b, key), u in vyb.items()))
        return [k], [ok[t][k]]
    if poisk == "q05":
        def sosedi(i):
            res = []
            for j in range(ns):
                razn = [key for key in sg[0] if sg[i][key] != sg[j][key]]
                if len(razn) == 1:
                    vals = sorted({s[razn[0]] for s in sg})
                    if abs(vals.index(sg[i][razn[0]]) - vals.index(sg[j][razn[0]])) == 1:
                        res.append(j)
            return res
        sc = [round(float(np.mean([ok[t][k]] + [ok[t][j * m + k % m] for j in sosedi(k // m)])), 9) for k in range(K)]
        top = luchshie(sc, 50)
        return top, [sc[k] for k in top]
    if poisk == "q06":
        cand = sorted(luchshie(yr(t, "do_y2"), 100))
        y1 = yr(t, "y1")
        top = [cand[j] for j in luchshie([y1[k] for k in cand], 20)]
        return top, [y1[k] for k in top]
    ys = [yr(t, "y3"), yr(t, "y2"), yr(t, "y1")]
    for p in range(10, 101, 10):
        pere = sorted(set.intersection(*[set(luchshie(y, -(-K * p // 100))) for y in ys]))
        if len(pere) >= 10:
            return pere, [float(np.mean([y[k] for y in ys])) for k in pere]


@pytest.fixture(scope="module")
def stend(tmp_path_factory):
    return kc.Stend(tmp_path_factory.mktemp("stend6v"), 2018)


@pytest.mark.parametrize("v", list(kv.KARTA_6), ids=lambda v: v.nomer)
def test_vybor_sovpadaet_s_nezavisimoj_realizaciej_v_lob(stend, v):
    kub = stend.kuby["chistyj"]
    a, b, c = c6.nastrojki()
    with a, b, c:
        for e in (0, 1, 2):
            for sid in ("S1", "S2"):
                sg, rg, eg = dvizhok.seti(sid)
                for t in TICKERY:
                    r = v6.vybor(kub, v.klyuch_vybora, sid, t, 2018, e, list(TICKERY))
                    ks, oc = ref_vybor(kub, v.poisk, sid, t, 2018, e, sg, rg, eg)
                    assert [int(k) for k in r["ks"]] == [int(k) for k in ks], (v.nomer, e, sid, t)
                    assert np.allclose(r["ocenki"], oc, rtol=0, atol=2e-9), (v.nomer, e, sid, t)       # оценки округлены до 9 знаков: независимая сумма вправе перевернуть последнюю цифру (разбор: max |разность| = 1,0e-9 на Q05)


def test_okno_Q06_i_Q07_strok_sovpadayut_s_pryamym_raschetom(stend):
    """Шарп шагов Q06 / годов Q07 из `krug6_vybor` равен прямому расчёту по строкам: до конца Y−2 — целиком, Y−1 — без последней сессии."""
    kub = stend.kuby["chistyj"]
    for e in (0, 1, 2):
        o = okna(kub, "Y", 2018)
        assert np.allclose(v6._sharpe_do_y2(kub, "S1", "Y", 2018, e, 0), sharpe_pryamo(kub, "S1", "Y", e, *o["do_y2"]), rtol=0, atol=1e-9)
        assert np.allclose(v6._sharpe_goda_y1(kub, "S1", "Y", 2018, e, 0), sharpe_pryamo(kub, "S1", "Y", e, *o["y1"]), rtol=0, atol=1e-9)
        assert np.allclose(np.round(kub.sharpe_goda("S1", "Y", 2016, e, 0), 9), sharpe_pryamo(kub, "S1", "Y", e, *o["y2"]), rtol=0, atol=1e-9)
    a1, b1 = o["y1"]
    assert b1 == kub.granicy_goda("Y", 2017)[1] - 1                                              # последняя сессия Y−1 в год Y−1 не входит


def test_pozicija_goda_usrednenie_i_odna_kombinaciya(stend):
    kub = stend.kuby["chistyj"]
    a, b, c = c6.nastrojki()
    with a, b, c:
        r2 = v6.vybor(kub, kv.KARTA_6[1].klyuch_vybora, "S1", "X", 2018, 0, list(TICKERY))
        r3 = v6.vybor(kub, kv.KARTA_6[2].klyuch_vybora, "S1", "X", 2018, 0, list(TICKERY))
    lo, hi = kub.granicy_goda("X", 2018)
    P = np.asarray(kub.poz("S1", "X"), float)
    assert np.allclose(krug3_sborka.pozicija_goda(kub, "S1", "X", 2018, r2, "usr"), P[r2["ks"], lo:hi].mean(axis=0))
    assert np.array_equal(krug3_sborka.pozicija_goda(kub, "S1", "X", 2018, r3, "usr"), P[r3["ks"][0], lo:hi])
