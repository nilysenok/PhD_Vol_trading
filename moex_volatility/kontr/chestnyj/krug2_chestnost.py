"""K8: честность допуска бумаги (W11, W12) на синтетическом кубе `krug_chestnost`: порча цен с первой сессии Y / только первой сессии Y не меняет допуск года Y.

Честность самого выбора (наборы, веса, оценки, резерв) проверяет `krug_chestnost.chesten` — тот же код выбора, что в счётчике; для новых видов он вызывается без изменений.
Допуск считается тем же кодом, что в счётчике (`krug2_dopusk.dopusk`), выбор прошлых лет — тем же `krug_vybor.vybor`.
"""
from unittest import mock

import numpy as np

from . import dvizhok, krug2_dopusk, krug_chestnost as kc


def dopusk_po_bumagam(kub, v, god, e, sid):
    """[(бумага, допуск, сумма прошлого, годы)] по бумагам синтетики."""
    out = []
    for t in kc.TICKERY:
        d, s, gody = krug2_dopusk.dopusk(kub, v, sid, t, god, e, lambda y, t=t: kc._vybor(kub, v.klyuch_vybora, sid, t, y, e))
        out.append((t, d, s, tuple(gody)))
    return out


def ravny(a, b):
    return all((t1, d1, g1) == (t2, d2, g2) and np.isclose(s1, s2, rtol=0, atol=1e-12) for (t1, d1, s1, g1), (t2, d2, s2, g2) in zip(a, b))


def dopusk_chesten(v, stend, e=(0, 1, 2), sidy=("S1", "S2")):
    """Допуск года Y одинаков на чистом кубе и при порче цен с первой сессии Y (всех / только первой сессии)."""
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for ee in e:
            for sid in sidy:
                ch = dopusk_po_bumagam(stend.kuby["chistyj"], v, stend.god, ee, sid)
                for nazv in ("vse_ceny", "pervaya_sessiya"):
                    if not ravny(ch, dopusk_po_bumagam(stend.kuby[nazv], v, stend.god, ee, sid)):
                        return False, f"{v.nomer}: допуск года {stend.god} (e={ee}, {sid}) изменился при порче «{nazv}»"
    return True, ""


def lovit_mutant_dopuska(v, stend, mutant):
    """Мутант допуска пойман: при подменённом правиле лет допуск с порчей цен Y отличается от допуска без порчи."""
    with mock.patch.object(krug2_dopusk, "pravilo_dopuska", krug2_dopusk.mutanty()[mutant]):
        ok, _ = dopusk_chesten(v, stend)
    return not ok


def proverit(v, stend):
    """Полная проверка варианта круга 2: выбор (как в круге 1) и, если есть, допуск бумаги."""
    ok, msg = kc.chesten(v, stend)
    return (dopusk_chesten(v, stend) if ok and v.dopusk else (ok, msg))
