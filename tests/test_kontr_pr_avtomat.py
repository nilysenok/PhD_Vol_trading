"""G2 и часть G1/G5: автомат позиции. Известные ответы (ручной счёт), сверка быстрого (numba) с медленным (чистый Python) на случайных данных,
мутанты «комиссия не берётся при частичном выходе» и «стоп и цель в одном баре → цель» (подмена исходника, обязаны ловиться)."""
import math
import re
from pathlib import Path

import numpy as np
import pytest

from moex_volatility.kontr.pravila import avtomat, avtomat_medl

PAKET = Path(avtomat.__file__).resolve().parent
COMM = 0.001
LOG = math.log


def par(e=0, sl=0.0, tp=0.0, maxh=0, pauza=0, dolya=0.0, q=0.0, lvl=0.0, zakr=0, yakor=0, comm=COMM):
    return np.array([e, comm, sl, tp, maxh, pauza, dolya, q, lvl, zakr, yakor], dtype=float)


def sc(n, C=None, O=None, H=None, L=None, A=2.0, sig=None, vyh=None, zz=None, dop=None):
    """Сценарий: массивы по барам. Умолчания: цена 100 без движения, ATR 2, сигналов нет."""
    C = np.full(n, 100.0) if C is None else np.asarray(C, float)
    O = np.r_[C[0], C[:-1]] if O is None else np.asarray(O, float)
    H = np.maximum(O, C) if H is None else np.asarray(H, float)
    L = np.minimum(O, C) if L is None else np.asarray(L, float)
    s = np.zeros(n, np.int8)
    for i, v in (sig or {}).items():
        s[i] = v
    y = np.zeros(n, bool)
    for i in (vyh or []):
        y[i] = True
    z = np.full(n, np.nan)
    for i, v in (zz or {}).items():
        z[i] = v
    a = np.full(n, A) if np.isscalar(A) else np.asarray(A, float)
    d = np.ones(n, bool) if dop is None else np.asarray(dop, bool)
    return O, H, L, C, a, s, y, z, d


def bystro(sc_, a, b, p):
    n = len(sc_[3])
    pos, g, k = np.zeros(n), np.zeros(n), np.zeros(n)
    tr = np.zeros((n + 2, 4))
    m = avtomat.prognat(*sc_, a, b, p, pos, g, k, tr)
    return pos, g, k, tr[:m]


def medlenno(sc_, a, b, p, modul=avtomat_medl):
    return modul.prognat_medlenno(*sc_, a, b, p)


# --- известные ответы: список (имя, сценарий, a, b, параметры, ожидаемые pos, gross, kom, сделки) --------------------------------

def otvety():
    out = []
    # 1. вход по сигналу на закрытии бара 1, выход по «к средней» на баре 3; бар 2 растёт, бар 3 растёт
    C = [100, 100, 101, 102, 102]
    out.append(("vyhod_po_signalu", sc(5, C=C, sig={1: 1}, vyh=[3]), 0, 5, par(),
                [0, 1, 1, 0, 0], [0, 0, LOG(1.01), LOG(102 / 101), 0], [0, COMM, 0, COMM, 0], [(1, 1, LOG(1.02), 2 * COMM)]))
    # 2. стоп 1 ATR при ATR=2: уровень 98; бар 2 открывается 99, low 97 → исполнение по 98
    out.append(("stop_po_urovnyu", sc(4, C=[100, 100, 97.5, 97.5], O=[100, 100, 99, 97.5], H=[100, 100, 99.5, 97.5], L=[100, 100, 97, 97.5],
                                      sig={1: 1}), 0, 4, par(sl=1.0),
                [0, 1, 0, 0], [0, 0, LOG(98 / 100), 0], [0, COMM, COMM, 0], [(1, 1, LOG(0.98), 2 * COMM)]))
    # 3. разрыв вниз через стоп: открытие 96 < 98 → исполнение по открытию
    out.append(("stop_razryv", sc(4, C=[100, 100, 95, 95], O=[100, 100, 96, 95], H=[100, 100, 96.5, 95], L=[100, 100, 94.5, 95],
                                  sig={1: 1}), 0, 4, par(sl=1.0),
                [0, 1, 0, 0], [0, 0, LOG(0.96), 0], [0, COMM, COMM, 0], [(1, 1, LOG(0.96), 2 * COMM)]))
    # 4. цель 1 ATR (102) достигнута, стоп не задет
    out.append(("cel_po_urovnyu", sc(4, C=[100, 100, 101, 101], O=[100, 100, 100, 101], H=[100, 100, 102.5, 101], L=[100, 100, 99.5, 101],
                                     sig={1: 1}), 0, 4, par(sl=1.0, tp=1.0),
                [0, 1, 0, 0], [0, 0, LOG(1.02), 0], [0, COMM, COMM, 0], [(1, 1, LOG(1.02), 2 * COMM)]))
    # 5. в одном баре задеты и стоп (98), и цель (102): считается стоп
    out.append(("stop_i_cel_v_odnom_bare", sc(4, C=[100, 100, 100, 100], O=[100, 100, 100, 100], H=[100, 100, 103, 100], L=[100, 100, 97, 100],
                                              sig={1: 1}), 0, 4, par(sl=1.0, tp=1.0),
                [0, 1, 0, 0], [0, 0, LOG(0.98), 0], [0, COMM, COMM, 0], [(1, 1, LOG(0.98), 2 * COMM)]))
    # 6. исполнение «открытие t+1»: сигнал на баре 1 → вход по открытию бара 2 (101), доход бара 2 = ln(C/O); выход «к средней» на баре 3 → по открытию бара 4
    C = [100, 100, 102, 103, 104, 104]
    O = [100, 100, 101, 102.5, 103.5, 104]
    out.append(("ispolnenie_otkrytie", sc(6, C=C, O=O, H=np.maximum(O, C), L=np.minimum(O, C), sig={1: 1}, vyh=[3]), 0, 6, par(e=1),
                [0, 0, 1, 1, 0, 0], [0, 0, LOG(102 / 101), LOG(103 / 102), LOG(103.5 / 103), 0], [0, 0, COMM, 0, COMM, 0],
                [(2, 1, LOG(102 / 101) + LOG(103 / 102) + LOG(103.5 / 103), 2 * COMM)]))
    # 7. частичный выход: цель 3 ATR (106), первый уровень 1 ATR (102), доля 0.5; закрытие бара 2 = 103
    out.append(("chastichnyj", sc(4, C=[100, 100, 103, 103], O=[100, 100, 100, 103], H=[100, 100, 103.5, 103], L=[100, 100, 99.9, 103],
                                  sig={1: 1}, vyh=[3]), 0, 4, par(tp=3.0, q=0.5, lvl=1.0),
                [0, 1, 0.5, 0], [0, 0, LOG(1.02) + 0.5 * LOG(103 / 102), 0], [0, COMM, 0.5 * COMM, 0.5 * COMM],
                [(1, 1, LOG(1.02) + 0.5 * LOG(103 / 102), 2 * COMM)]))
    # 8. выход по времени: max_bar=2 → выход на закрытии бара 3
    out.append(("vyhod_po_vremeni", sc(5, C=[100, 100, 101, 102, 103], sig={1: 1}), 0, 5, par(maxh=2),
                [0, 1, 1, 0, 0], [0, 0, LOG(1.01), LOG(102 / 101), 0], [0, COMM, 0, COMM, 0], [(1, 1, LOG(1.02), 2 * COMM)]))
    # 9. пауза после стопа 2 бара: стоп на баре 2, сигналы на барах 2, 3, 4, 5 — новый вход разрешён на баре 4
    out.append(("pauza", sc(7, C=[100, 100, 97, 97, 97, 97, 97], O=[100, 100, 98.5, 97, 97, 97, 97], H=[100, 100, 98.5, 97, 97, 97, 97],
                            L=[100, 100, 96.5, 97, 97, 97, 97], sig={1: 1, 2: 1, 3: 1, 4: 1, 5: 1}), 0, 7, par(sl=1.0, pauza=2),
                [0, 1, 0, 0, 1, 1, 1], [0, 0, LOG(98 / 100), 0, 0, 0, 0], [0, COMM, COMM, 0, COMM, 0, 0],
                [(1, 1, LOG(0.98), 2 * COMM), (4, 1, 0.0, COMM)]))
    # 10. разворот позиции на одном баре (выход и вход в обратную сторону): комиссия обоих
    out.append(("razvorot_na_bare", sc(4, C=[100, 100, 100, 100], sig={1: 1, 2: -1}, vyh=[2]), 0, 4, par(),
                [0, 1, -1, -1], [0, 0, 0, 0], [0, COMM, 2 * COMM, 0], [(1, 1, 0.0, 2 * COMM), (2, -1, 0.0, COMM)]))
    # 11. принудительное закрытие на последнем баре отрезка и отсутствие входа на нём
    out.append(("zakrytie_v_konce", sc(5, C=[100, 100, 101, 102, 103], sig={1: 1, 4: 1}), 0, 5, par(zakr=1),
                [0, 1, 1, 1, 0], [0, 0, LOG(1.01), LOG(102 / 101), LOG(103 / 102)], [0, COMM, 0, 0, COMM], [(1, 1, LOG(1.03), 2 * COMM)]))
    # 12. выход по доле пути z: вход при z=−2, доля 0.5 → выход, когда z >= −1 (бар 3)
    out.append(("doliya_puti", sc(5, C=[100, 100, 101, 102, 103], sig={1: 1}, zz={1: -2.0, 2: -1.5, 3: -0.9}), 0, 5, par(dolya=0.5),
                [0, 1, 1, 0, 0], [0, 0, LOG(1.01), LOG(102 / 101), 0], [0, COMM, 0, COMM, 0], [(1, 1, LOG(1.02), 2 * COMM)]))
    # 13. допуск входов (отбор N): вход запрещён маской на баре 1, разрешён на баре 2
    out.append(("dopusk", sc(4, C=[100, 100, 100, 101], sig={1: 1, 2: 1}, dop=[1, 0, 1, 1]), 0, 4, par(),
                [0, 0, 1, 1], [0, 0, 0, LOG(1.01)], [0, 0, COMM, 0], [(2, 1, LOG(1.01), COMM)]))
    # 14. короткая позиция, стоп выше входа: вход 100, ATR 2, стоп 1 → 102; бар 2 high 103 при open 101 → исполнение 102
    out.append(("korotkaya_stop", sc(4, C=[100, 100, 102.5, 102.5], O=[100, 100, 101, 102.5], H=[100, 100, 103, 102.5], L=[100, 100, 100.5, 102.5],
                                     sig={1: -1}), 0, 4, par(sl=1.0),
                [0, -1, 0, 0], [0, 0, -LOG(1.02), 0], [0, COMM, COMM, 0], [(1, -1, -LOG(1.02), 2 * COMM)]))
    return out


@pytest.mark.parametrize("imya,scen,a,b,p,pos,g,k,tr", otvety(), ids=[x[0] for x in otvety()])
def test_izvestnyj_otvet(imya, scen, a, b, p, pos, g, k, tr):
    for f in (bystro, medlenno):
        rpos, rg, rk, rtr = f(scen, a, b, p)
        assert np.allclose(rpos, pos, atol=1e-12), (f.__name__, "pos", rpos)
        assert np.allclose(rg, g, atol=1e-12), (f.__name__, "gross", rg)
        assert np.allclose(rk, k, atol=1e-12), (f.__name__, "kom", rk)
        assert len(rtr) == len(tr), (f.__name__, "сделки", rtr)
        for r, e in zip(rtr, tr):
            assert (r[0], r[1]) == (e[0], e[1]) and r[2] == pytest.approx(e[2], abs=1e-12) and r[3] == pytest.approx(e[3], abs=1e-12)


def test_yakor_stop_po_zakrytiyu():
    """В режиме якоря стоп исполняется по закрытию бара, комиссия — по изменению позиции конца бара (выход и вход на одном баре — 0)."""
    scen = sc(4, C=[100, 100, 97.5, 97.5], O=[100, 100, 99, 97.5], H=[100, 100, 99.5, 97.5], L=[100, 100, 97, 97.5], sig={1: 1})
    for f in (bystro, medlenno):
        pos, g, k, _ = f(scen, 0, 4, par(sl=1.0, yakor=1))
        assert np.allclose(g, [0, 0, LOG(0.975), 0]) and np.allclose(k, [0, COMM, COMM, 0])
    scen = sc(4, C=[100, 100, 101, 101], sig={1: 1, 2: 1}, vyh=[2])     # выход и повторный вход в ту же сторону на баре 2
    for f in (bystro, medlenno):
        assert np.allclose(f(scen, 0, 4, par(yakor=1))[2], [0, COMM, 0, 0])
        assert np.allclose(f(scen, 0, 4, par(yakor=0))[2], [0, COMM, 2 * COMM, 0])


# --- сверка быстрого с медленным ------------------------------------------------------------------------------------------------

def sluchajnyj(rng, n=260):
    c = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n)))
    o = np.r_[c[0], c[:-1]] * np.exp(0.004 * rng.standard_normal(n))
    h = np.maximum(o, c) * np.exp(np.abs(0.006 * rng.standard_normal(n)))
    l = np.minimum(o, c) * np.exp(-np.abs(0.006 * rng.standard_normal(n)))
    a = np.where(np.arange(n) < 5, np.nan, 0.015 * c * (0.5 + rng.random(n)))
    sig = rng.choice([-1, 0, 0, 0, 1], size=n).astype(np.int8)
    vyh = rng.random(n) < 0.12
    zz = np.where(rng.random(n) < 0.05, np.nan, rng.standard_normal(n) * 1.5)
    dop = rng.random(n) < 0.85
    return o, h, l, c, a, sig, vyh, zz, dop


def sluchajnye_parametry(rng):
    tp = float(rng.choice([0, 2, 3]))
    lvl = float(rng.choice([0, 1])) if tp != 1 else 0.0
    return par(e=int(rng.integers(0, 2)), sl=float(rng.choice([0, 1, 1.5])), tp=tp, maxh=int(rng.choice([0, 4, 9])),
               pauza=int(rng.choice([0, 3])), dolya=float(rng.choice([0, 0.5, 1.0])), q=float(rng.choice([0, 0.5, 0.3])) if lvl else 0.0,
               lvl=lvl, zakr=int(rng.integers(0, 2)), yakor=int(rng.integers(0, 2)) if rng.random() < 0.2 else 0)


def test_bystryj_raven_medlennomu():
    rng = np.random.default_rng(12345)
    schet_sdelok = 0
    for i in range(320):
        scen = sluchajnyj(rng, int(rng.integers(40, 300)))
        n = len(scen[3])
        a = int(rng.integers(0, 10))
        b = int(rng.integers(n // 2, n + 1))
        p = sluchajnye_parametry(rng)
        x, y = bystro(scen, a, b, p), medlenno(scen, a, b, p)
        for u, v, imya in zip(x, y, ("pos", "gross", "kom", "sdelki")):
            assert u.shape == v.shape and np.array_equal(u, v), (i, imya, p)
        schet_sdelok += len(x[3])
    assert schet_sdelok > 1500         # сверка содержательная: сделок много


# --- мутанты --------------------------------------------------------------------------------------------------------------------

def _mutant(fajl, zamena, medlennyj):
    src = (PAKET / fajl).read_text(encoding="utf-8").replace("cache=True", "cache=False")
    for staroe, novoe in zamena:
        assert src.count(staroe) == 1, staroe
        src = src.replace(staroe, novoe)
    ns = {}
    exec(compile(src, f"<mutant:{fajl}>", "exec"), ns)
    if medlennyj:
        return lambda sc_, a, b, p: ns["prognat_medlenno"](*sc_, a, b, p)
    return lambda sc_, a, b, p: _obertka(ns["prognat"], sc_, a, b, p)


def _obertka(fn, sc_, a, b, p):
    n = len(sc_[3])
    pos, g, k = np.zeros(n), np.zeros(n), np.zeros(n)
    tr = np.zeros((n + 2, 4))
    m = fn(*sc_, a, b, p, pos, g, k, tr)
    return pos, g, k, tr[:m]


def _padayut(f, imena):
    """Имена известных ответов, на которых реализация f не совпадает с ожиданием."""
    plokhie = []
    for imya, scen, a, b, p, pos, g, k, tr in otvety():
        if imya not in imena:
            continue
        rpos, rg, rk, rtr = f(scen, a, b, p)
        if not (np.allclose(rpos, pos) and np.allclose(rg, g) and np.allclose(rk, k)):
            plokhie.append(imya)
    return plokhie


MUTANTY = {
    "komissiya_chastichnyj": ("chastichnyj", {
        "avtomat.py": [("                        x = abs(ps) * comm\n", "                        x = 0.0 * comm\n")],
        "avtomat_medl.py": [("                self.komissiya(chast)\n", "                pass\n")]}),
    "stop_i_cel_celyu": ("stop_i_cel_v_odnom_bare", {
        "avtomat.py": [("            if hit_sl or hit_tp:\n", "            if hit_tp:\n                hit_sl = False\n            if hit_sl or hit_tp:\n")],
        "avtomat_medl.py": [("        if sl_ or tp_:\n", "        if tp_:\n            sl_ = False\n        if sl_ or tp_:\n")]}),
}


@pytest.mark.parametrize("imya", sorted(MUTANTY))
def test_mutant_pojman_v_medlennom(imya):
    stsenarij, zameny = MUTANTY[imya]
    f = _mutant("avtomat_medl.py", zameny["avtomat_medl.py"], True)
    assert stsenarij in _padayut(f, {stsenarij}), f"мутант {imya} (медленный) не пойман"


@pytest.mark.parametrize("imya", sorted(MUTANTY))
def test_mutant_pojman_v_bystrom(imya):
    stsenarij, zameny = MUTANTY[imya]
    f = _mutant("avtomat.py", zameny["avtomat.py"], False)
    assert stsenarij in _padayut(f, {stsenarij}), f"мутант {imya} (быстрый) не пойман"


def test_chestnye_realizacii_ne_padayut():
    assert _padayut(bystro, {x[0] for x in otvety()}) == [] and _padayut(medlenno, {x[0] for x in otvety()}) == []
