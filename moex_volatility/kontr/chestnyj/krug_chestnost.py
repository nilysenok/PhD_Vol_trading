"""K7: тест честности вариантов на синтетическом кубе (3 бумаги, мини-сетка; без сети). Им пользуются и счётчик (признак в таблице), и pytest.

Честность (PRAVILA): всё, что выбирается для года Y, не зависит ни от одной цены с первой сессии года Y. Проверка: три куба — чистый, «порча всех цен с первой
сессии Y» и «порча только первой сессии Y» — и ТОТ ЖЕ код выбора, что в счётчике (`krug_vybor.vybor`); набор комбинаций, оценки и веса должны совпасть.
Позиции синтетики — причинные функции цен (позиция строки d зависит от цен ≤ d), поэтому порча цен с Y меняет только строки с Y.
Мутанты окна: «включает последнюю сессию Y−1» и «включает год Y» — правило окна подменяется, проверка обязана увидеть расхождение.
"""
import dataclasses
import json
from unittest import mock

import numpy as np
import pandas as pd

from . import dvizhok, krug_okno, krug_vybor, kub as kub_mod, tri_ispolneniya as isp
from .krug_varianty import LITERATURA, NEJTRAL_RISK
from .kub_chtenie import Kub

GODA = list(range(2013, 2019))
TICKERY = ("X", "Y", "Z")
N_KOMB_POZ = 432
_SETI = dvizhok.seti


def mini_seti(sid):
    """Мини-сетка 3 × 6 × 24: точка из литературы + 2 сигнала, нейтральный риск + 5 рисков, весь слой (K = 432)."""
    sg, rg, eg = _SETI(sid)
    sig = [LITERATURA[sid]] + [s for s in sg if s != LITERATURA[sid]][3:5]
    risk = [NEJTRAL_RISK] + [r for r in rg if r != NEJTRAL_RISK][:5]
    return sig, risk, eg


def seriya(zerno, portit_s=None, tolko_pervaya=False, sigma=.012):
    """Даты, open, close; с даты portit_s — все цены другие (или только первая сессия с этой даты)."""
    d = pd.bdate_range("2012-06-01", "2019-03-29")
    rng = np.random.default_rng(zerno)
    cl = 100 * np.exp(np.cumsum(rng.normal(0, sigma, len(d))))
    op = cl * np.exp(rng.normal(0, .004, len(d)))
    if portit_s is not None:
        m = d >= pd.Timestamp(portit_s)
        if tolko_pervaya:
            m = np.zeros(len(d), bool)
            m[int(np.argmax(d >= pd.Timestamp(portit_s)))] = True
        cl, op = cl.copy(), op.copy()
        cl[m] *= np.exp(np.random.default_rng(zerno + 99).normal(0, .3, m.sum()))
        op[m] *= np.exp(np.random.default_rng(zerno + 98).normal(0, .3, m.sum()))
    return d, op, cl


def pozicii(cl, sigma=.012):
    """Причинные позиции (K, n) int8: знак движения за L баров с порогом; позиция строки d зависит от цен ≤ d; до бара 200 — 0."""
    k = np.arange(N_KOMB_POZ)
    L, znak = 2 + (k * 7) % 38, np.where(k % 5 == 0, -1, 1)
    thr = sigma * np.sqrt(L) * 0.25 * ((k * 3) % 9)
    lc = np.log(cl)
    p = np.zeros((N_KOMB_POZ, len(cl)), np.int8)
    for i in range(N_KOMB_POZ):
        r = lc[L[i]:] - lc[:-L[i]]
        p[i, L[i]:] = znak[i] * ((r > thr[i]).astype(int) - (r < -thr[i]).astype(int))
    p[:, :200] = 0
    return p


def postroit(papka, portit_s=None, tolko_pervaya=False, sigma=.012):
    """Мини-куб (S1, S2 × X, Y, Z) в каталоге papka (тот же формат, что у `kub.py`); возвращает Kub. seti должна быть подменена (`stend`)."""
    papka.mkdir(parents=True, exist_ok=True)
    n_strok = {}
    for zerno, t in enumerate(TICKERY, 11):
        d, op, cl = seriya(zerno, portit_s, tolko_pervaya, sigma)
        lr = np.zeros(len(cl))
        lr[:-1] = np.log(cl[1:] / cl[:-1])
        lo, lc = isp.ceny_otkrytie(op, cl)
        p = pozicii(cl, sigma)
        gran = dvizhok.granicy_godov(d, GODA)
        np.savez(papka / f"ceny_{t}.npz", dates=d.values.astype("datetime64[ns]").astype(np.int64), open=op, close=cl, lr=lr, lo=lo, lc=lc)
        yach = kub_mod.yacheyki_bloka(p, {"lr": lr, "lo": lo, "lc": lc}, gran)
        for sid in dvizhok.STRATEGII:
            np.save(papka / f"poz_{sid}_{t}.npy", p)
            np.save(papka / f"yach_{sid}_{t}.npy", yach)
        n_strok[t] = len(cl)
    (papka / "MANIFEST.json").write_text(json.dumps({"goda": GODA, "warmup": 200, "bumagi_n_strok": n_strok}))
    return Kub(papka)


class Stend:
    """Три куба для года порчи god: чистый, порча всех цен с первой сессии года, порча только первой сессии года."""

    def __init__(self, papka, god, sigma=.012):
        self.god = god
        s = f"{god}-01-01"
        with mock.patch.object(dvizhok, "seti", mini_seti):
            self.kuby = {"chistyj": postroit(papka / "a", sigma=sigma), "vse_ceny": postroit(papka / "b", s, sigma=sigma),
                         "pervaya_sessiya": postroit(papka / "c", s, True, sigma)}


def adapt(v, god):
    """Вариант «один раз по окну до конца года» в синтетике: окно до конца года god−1."""
    return dataclasses.replace(v, okno=("fiks", god - 1)) if v.okno[0] == "fiks" else v


_PRAVILO = krug_okno.pravilo_okna
_KESH = {}


def _vybor(kub, klyuch, sid, t, god, e):
    """`krug_vybor.vybor` с памятью для честного правила окна (V08–V10 делят выбор с V01); при подменённом правиле (мутант) — без памяти."""
    if krug_okno.pravilo_okna is not _PRAVILO:
        return krug_vybor.vybor(kub, klyuch, sid, t, god, e, list(TICKERY))
    k = (str(kub.papka), klyuch, sid, t, god, e)
    if k not in _KESH:
        _KESH[k] = krug_vybor.vybor(kub, klyuch, sid, t, god, e, list(TICKERY))
    return _KESH[k]


def vybor_i_ves(kub, v, god, e, sid):
    """Выбранные комбинации (по рангу, до v.top), их оценки, флаг резерва и веса сборки — по всем бумагам синтетики (общие — один набор)."""
    out = []
    for t in TICKERY:
        r = _vybor(kub, v.klyuch_vybora, sid, t, god, e)
        top = r["top10"]
        ks = None if top is None else tuple(k for k, _ in top[:v.top])
        sc = None if top is None else tuple(s for _, s in top[:v.top])
        out.append((t, ks, sc, r["rezerv"], None if ks is None else tuple(krug_vybor.ves(v.sborka, len(ks)))))
    return out


def ravny(a, b):
    """Наборы, веса и флаги — равны точно; оценки — до 1e-9 (сумма ячеек минус последняя строка даёт шум 1e-16)."""
    for (t, k1, s1, r1, w1), (_, k2, s2, r2, w2) in zip(a, b):
        if (k1, r1, w1) != (k2, r2, w2):
            return False
        if s1 is not None and not np.allclose(s1, s2, rtol=0, atol=1e-9, equal_nan=True):
            return False
    return True


def _gody_vybora(v, god):
    return (god, god + 1) if v.okno[0] == "fiks" else (god,)


def chesten(v, stend, e=(0, 1, 2), sidy=("S1", "S2")):
    """Порча цен с Y не меняет выбор Y (и для «один раз» — Y+1): True/False и описание первого расхождения."""
    v = adapt(v, stend.god)
    with mock.patch.object(dvizhok, "seti", mini_seti):
        for ee in e:
            for sid in sidy:
                for g in _gody_vybora(v, stend.god):
                    ch = vybor_i_ves(stend.kuby["chistyj"], v, g, ee, sid)
                    for nazv in ("vse_ceny", "pervaya_sessiya"):
                        if not ravny(ch, vybor_i_ves(stend.kuby[nazv], v, g, ee, sid)):
                            return False, f"{v.nomer}: выбор года {g} (e={ee}, {sid}) изменился при порче «{nazv}»"
    return True, ""


def bez_dannyh(v):
    """Варианты без отбора: выбор не должен читать куб вообще — подаётся kub=None."""
    with mock.patch.object(dvizhok, "seti", mini_seti):
        return all(krug_vybor.vybor(None, v.klyuch_vybora, sid, "X", 2018, 0) for sid in dvizhok.STRATEGII)


def mutanty():
    orig = krug_okno.pravilo_okna
    return {
        "okno_vklyuchaet_poslednyuyu_sessiyu_Y-1": lambda kub, god, okno: (lambda y0, yl, m: (y0, yl, False))(*orig(kub, god, okno)),
        "okno_vklyuchaet_god_Y": lambda kub, god, okno: (lambda y0, yl, m: (y0, god, m))(*orig(kub, god, okno)),
    }


def lovit_mutant(v, stend, mutant):
    """Мутант пойман: при подменённом правиле окна выбор с порчей цен Y отличается от выбора без порчи."""
    with mock.patch.object(krug_okno, "pravilo_okna", mutanty()[mutant]):
        ok, _ = chesten(v, stend)
    return not ok
