"""K10: честность видов круга 4 на синтетическом кубе `krug_chestnost` (3 бумаги, мини-сетка; без сети). Им пользуются и счётчик, и pytest.

Сравниваются полный набор `ks` (в порядке ранга), оценки (до 1e-9) и флаг резерва — выбор может быть сотни комбинаций, поэтому `krug_chestnost.chesten`
(он смотрит только `top10`) не годится. Выбор — тот же код, что в счётчике (`krug4_vybor.vybor`). Y07 («один раз»): окно «до конца года Y−1», выбор Y и Y+1.
Мутанты окна — те же (`krug_chestnost.mutanty`): правило окна подменяется, проверка обязана увидеть расхождение.
"""
from unittest import mock

import numpy as np

from . import dvizhok, krug3_chestnost, krug4_vybor, krug_chestnost as kc, krug_okno


def vybor_podpis(kub, v, god, e, sid):
    """[(бумага, индексы по рангу, оценки, резерв)] по бумагам синтетики — тем же кодом выбора, что в счётчике (общий вид получает все бумаги)."""
    out = []
    for t in kc.TICKERY:
        r = krug4_vybor.vybor(kub, v.klyuch_vybora, sid, t, god, e, list(kc.TICKERY))
        out.append((t, tuple(int(k) for k in r["ks"]), np.asarray(r["ocenki"], float), r["rezerv"]))
    return out


def chesten(v, stend, e=(0, 1, 2), sidy=("S1", "S2")):
    """Порча цен с Y не меняет выбор Y (для «один раз» — и Y+1): True/False и описание первого расхождения."""
    v = kc.adapt(v, stend.god)
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for ee in e:
            for sid in sidy:
                for g in kc._gody_vybora(v, stend.god):
                    ch = vybor_podpis(stend.kuby["chistyj"], v, g, ee, sid)
                    for nazv in ("vse_ceny", "pervaya_sessiya"):
                        if not krug3_chestnost.ravny(ch, vybor_podpis(stend.kuby[nazv], v, g, ee, sid)):
                            return False, f"{v.nomer}: выбор года {g} (e={ee}, {sid}) изменился при порче «{nazv}»"
    return True, ""


def proverit(v, stend):
    """Полная проверка варианта круга 4."""
    return chesten(v, stend)


def lovit_mutant(v, stend, mutant):
    """Мутант окна пойман: при подменённом правиле выбор с порчей цен Y отличается от выбора без порчи."""
    with mock.patch.object(krug_okno, "pravilo_okna", kc.mutanty()[mutant]):
        ok, _ = proverit(v, stend)
    return not ok
