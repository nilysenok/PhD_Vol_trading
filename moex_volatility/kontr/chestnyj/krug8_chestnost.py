"""K11: честность видов круга 8 (U01–U08) на синтетическом кубе `krug_chestnost` (3 бумаги, мини-сетка K = 432; без сети). Им пользуются и счётчик, и pytest.

Сравниваются набор `ks` (с повторами, в порядке выбора), оценки (до 1e-9), все использованные векторы критериев по сетке (`polnyj`), порог `procent` (U03), флаг `rezerv` (U08)
и все 50 розыгрышей U07 — тем же кодом выбора, что в счётчике (`krug8_vybor.vybor`). Мутанты окна — те же (`krug_chestnost.mutanty`): правило окна подменяется, проверка обязана увидеть расхождение.
"""
from unittest import mock

import numpy as np

from . import dvizhok, krug8_vybor, krug_chestnost as kc, krug_okno


def vybor_podpis(kub, v, god, e, sid):
    """[(бумага, ks, оценки, векторы критериев, процент, резерв, розыгрыши U07)] по бумагам синтетики — тем же кодом выбора, что в счётчике."""
    out = []
    for t in kc.TICKERY:
        r = krug8_vybor.vybor(kub, sid, t, god, e, v.kriterij, polnyj=True)
        kp = r.get("ks_povtorov")
        out.append((t, tuple(int(k) for k in r["ks"]), np.asarray(r["ocenki"], float), np.asarray(r["polnyj"], float), r.get("procent"), r["rezerv"],
                    None if kp is None else tuple(map(tuple, kp.tolist()))))
    return out


def ravny(a, b):
    return all((k1, p1, z1, kp1) == (k2, p2, z2, kp2) and len(s1) == len(s2) and np.allclose(s1, s2, rtol=0, atol=1e-9, equal_nan=True)
               and np.allclose(f1, f2, rtol=0, atol=1e-9, equal_nan=True) for (_, k1, s1, f1, p1, z1, kp1), (_, k2, s2, f2, p2, z2, kp2) in zip(a, b))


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
    """Мутант окна пойман: при подменённом правиле выбор с порчей цен Y отличается от выбора без порчи."""
    with mock.patch.object(krug_okno, "pravilo_okna", kc.mutanty()[mutant]):
        ok, _ = proverit(v, stend)
    return not ok
