"""K10: честность видов круга 5 (Z01–Z09) на синтетическом кубе `krug_chestnost` (3 бумаги, мини-сетка; без сети). Им пользуются и счётчик, и pytest.

Сравниваются набор `ks`, оценки (до 1e-9) и полный вектор ключей ранжирования по всей сетке — выбор Z-видов может отличаться от прежнего только в оценках, поэтому полный вектор
строже, чем один набор. Мутанты окна — те же (`krug_chestnost.mutanty`): правило окна подменяется, проверка обязана увидеть расхождение.
"""
from unittest import mock

import numpy as np

from . import dvizhok, krug5_vybor, krug_chestnost as kc, krug_okno


def vybor_podpis(kub, v, god, e, sid):
    """[(бумага, индексы по рангу, оценки, ключи по сетке)] по бумагам синтетики — тем же кодом выбора, что в счётчике."""
    out = []
    for t in kc.TICKERY:
        r = krug5_vybor.vybor(kub, sid, t, god, e, v.kriterij, polnyj=True)
        out.append((t, tuple(int(k) for k in r["ks"]), np.asarray(r["ocenki"], float), np.asarray(r["polnyj"], float)))
    return out


def ravny(a, b):
    return all(k1 == k2 and np.allclose(s1, s2, rtol=0, atol=1e-9, equal_nan=True) and np.allclose(p1, p2, rtol=0, atol=1e-9, equal_nan=True)
               for (_, k1, s1, p1), (_, k2, s2, p2) in zip(a, b))


def chesten(v, stend, e=(0, 1, 2), sidy=("S1", "S2")):
    """Порча цен с Y не меняет выбор Y: True/False и описание первого расхождения."""
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for ee in e:
            for sid in sidy:
                ch = vybor_podpis(stend.kuby["chistyj"], v, stend.god, ee, sid)
                for nazv in ("vse_ceny", "pervaya_sessiya"):
                    if not ravny(ch, vybor_podpis(stend.kuby[nazv], v, stend.god, ee, sid)):
                        return False, f"{v.nomer}: выбор года {stend.god} (e={ee}, {sid}) изменился при порче «{nazv}»"
    return True, ""


def proverit(v, stend):
    return chesten(v, stend)


def lovit_mutant(v, stend, mutant):
    """Мутант пойман: при подменённом правиле окна выбор с порчей цен Y отличается от выбора без порчи."""
    with mock.patch.object(krug_okno, "pravilo_okna", kc.mutanty()[mutant]):
        ok, _ = proverit(v, stend)
    return not ok
