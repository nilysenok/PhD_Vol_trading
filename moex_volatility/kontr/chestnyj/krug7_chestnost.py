"""K11: честность видов круга 7 (T01–T09) на синтетическом кубе `krug_chestnost` (3 бумаги, мини-сетка K = 432; без сети). Им пользуются и счётчик, и pytest.

Сравниваются набор `ks`, оценки (до 1e-9) и полный вектор ключей ранжирования по всей сетке — тем же кодом выбора, что в счётчике (`krug7_vybor.vybor`).
T05 («один раз»): окно подменяется на «до конца года Y−1», выбор проверяется для лет Y и Y+1. T06 — общий набор по трём бумагам синтетики. Мутанты окна — те же (`krug_chestnost.mutanty`).
"""
import dataclasses
from unittest import mock

import numpy as np

from . import dvizhok, krug7_vybor as kv7, krug_chestnost as kc, krug_okno


def adapt(v, god):
    """T05 в синтетике: окно «до конца года god−1» (на настоящем кубе — до конца 2021, выбор в год 2022)."""
    return dataclasses.replace(v, okno=("fiks", god - 1)) if v.fiks else v


def gody_vybora(v, god):
    return (god, god + 1) if v.fiks else (god,)


def vybor_podpis(kub, v, god, e, sid):
    """[(бумага, индексы по рангу, оценки, ключи по сетке)] по бумагам синтетики."""
    out, bumagi = [], list(kc.TICKERY)
    for t in bumagi:
        r = kv7.vybor(kub, sid, t, god, e, v.klyuch, v.n, bumagi, polnyj=True)
        out.append((t, tuple(int(k) for k in r["ks"]), np.asarray(r["ocenki"], float), np.asarray(r["polnyj"], float)))
    return out


def ravny(a, b):
    return all(k1 == k2 and np.allclose(s1, s2, rtol=0, atol=1e-9, equal_nan=True) and np.allclose(p1, p2, rtol=0, atol=1e-9, equal_nan=True)
               for (_, k1, s1, p1), (_, k2, s2, p2) in zip(a, b))


def chesten(v, stend, e=(0, 1, 2), sidy=("S1", "S2")):
    """Порча цен с Y не меняет выбор Y (и для «один раз» — Y+1): True/False и описание первого расхождения."""
    v = adapt(v, stend.god)
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for ee in e:
            for sid in sidy:
                for g in gody_vybora(v, stend.god):
                    ch = vybor_podpis(stend.kuby["chistyj"], v, g, ee, sid)
                    for nazv in ("vse_ceny", "pervaya_sessiya"):
                        if not ravny(ch, vybor_podpis(stend.kuby[nazv], v, g, ee, sid)):
                            return False, f"{v.nomer}: выбор года {g} (e={ee}, {sid}) изменился при порче «{nazv}»"
    return True, ""


def proverit(v, stend):
    return chesten(v, stend)


def lovit_mutant(v, stend, mutant):
    """Мутант пойман: при подменённом правиле окна выбор с порчей цен Y отличается от выбора без порчи."""
    with mock.patch.object(krug_okno, "pravilo_okna", kc.mutanty()[mutant]):
        ok, _ = proverit(v, stend)
    return not ok
