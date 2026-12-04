"""K9: честность видов круга 3 на синтетическом кубе `krug_chestnost` (3 бумаги, мини-сетка; без сети). Им пользуются и счётчик, и pytest.

Для видов круга 3 (`POISKI_KRUGA_3`) сравниваются полный набор `ks`, оценки (до 1e-9) и флаг резерва — выбор может быть больше 50 комбинаций, поэтому
`krug_chestnost.chesten` (он смотрит только `top10`) не годится. Сочетания прежних признаков (X03, X04, X05, X11) проверяет прежний `krug_chestnost.chesten`.
Мутанты окна — те же (`krug_chestnost.mutanty`): правило окна подменяется, проверка обязана увидеть расхождение.
"""
from unittest import mock

import numpy as np

from . import dvizhok, krug2_chestnost, krug_chestnost as kc, krug_okno
from .krug3_vybor import POISKI_KRUGA_3


def vybor_podpis(kub, v, god, e, sid):
    """[(бумага, индексы по рангу, оценки, резерв)] по бумагам синтетики — тем же кодом выбора, что в счётчике."""
    out = []
    for t in kc.TICKERY:
        r = kc._vybor(kub, v.klyuch_vybora, sid, t, god, e)
        out.append((t, tuple(int(k) for k in r["ks"]), np.asarray(r["ocenki"], float), r["rezerv"]))
    return out


def ravny(a, b):
    return all((k1, r1) == (k2, r2) and len(s1) == len(s2) and np.allclose(s1, s2, rtol=0, atol=1e-9) for (_, k1, s1, r1), (_, k2, s2, r2) in zip(a, b))


def chesten(v, stend, e=(0, 1, 2), sidy=("S1", "S2")):
    """Порча цен с Y не меняет выбор Y (набор, оценки, резерв): True/False и описание первого расхождения."""
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for ee in e:
            for sid in sidy:
                ch = vybor_podpis(stend.kuby["chistyj"], v, stend.god, ee, sid)
                for nazv in ("vse_ceny", "pervaya_sessiya"):
                    if not ravny(ch, vybor_podpis(stend.kuby[nazv], v, stend.god, ee, sid)):
                        return False, f"{v.nomer}: выбор года {stend.god} (e={ee}, {sid}) изменился при порче «{nazv}»"
    return True, ""


def proverit(v, stend):
    """Полная проверка варианта круга 3."""
    return chesten(v, stend) if v.poisk in POISKI_KRUGA_3 else krug2_chestnost.proverit(v, stend)


def lovit_mutant(v, stend, mutant):
    """Мутант окна пойман: при подменённом правиле выбор с порчей цен Y отличается от выбора без порчи."""
    with mock.patch.object(krug_okno, "pravilo_okna", kc.mutanty()[mutant]):
        ok, _ = proverit(v, stend)
    return not ok
