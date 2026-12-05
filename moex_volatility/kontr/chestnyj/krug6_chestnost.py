"""K10, круг 6: честность видов Q01–Q07 на синтетическом кубе `krug_chestnost` (3 бумаги, мини-сетка; без сети) и мутанты. Им пользуются и счётчик, и pytest.

Порча всех цен с первой сессии года Y и порча только первой сессии Y не меняют набор `ks`, оценки (до 1e-9) и порог Q07 — через тот же код выбора, что в счётчике
(`krug6_vybor.vybor`). Мини-сетка: сигналы — по одному параметру (3 значения; у Q05 есть соседи), риск 3 × 2, слой 24 (K = 432 = размер синтетических позиций).
На K = 432 порог Q06 «500 → 50» ничего не отбирает, поэтому в проверке Q06 берёт 100 → 20. Мутанты окна — те же, что в `krug_chestnost.mutanty`.
"""
from unittest import mock

import numpy as np

from . import dvizhok, krug6_vybor as kv6, krug_chestnost as kc, krug_okno

TICKERY = kc.TICKERY


def mini_seti6(sid):
    """Мини-сетка 3 × 6 × 24, каждый блок — произведение значений: сигнал = 3 значения одного параметра, риск = sl_mult (3) × tp_mult (2), слой — весь."""
    sg, rg, eg = kc._SETI(sid)
    sig = [s for s in sg if (s.get("ma_window") == 20 and s.get("z_exit") == 0.5) or ("bb_window" in s and s["bb_window"] == 20)]
    risk = [r for r in rg if r["breakeven_trigger"] is None and r["cooldown_bars"] == 0 and r["max_hold"] == 30 and r["tp_mult"] in (2.0, 5.0)]
    assert len(sig) == 3 and len(risk) == 6, (len(sig), len(risk))
    return sig, risk, eg


def vybor_podpis(kub, v, god, e, sid):
    """[(бумага, индексы по рангу, оценки, порог Q07)] по бумагам синтетики — тем же кодом выбора, что в счётчике."""
    out = []
    for t in TICKERY:
        r = kv6.vybor(kub, v.klyuch_vybora, sid, t, god, e, list(TICKERY))
        out.append((t, tuple(int(k) for k in r["ks"]), np.asarray(r["ocenki"], float), r.get("procent")))
    return out


def ravny(a, b):
    return all((k1, p1) == (k2, p2) and len(s1) == len(s2) and np.allclose(s1, s2, rtol=0, atol=1e-9) for (_, k1, s1, p1), (_, k2, s2, p2) in zip(a, b))


def nastrojki():
    """Синтетика: мини-сетка круга 6 и укороченные пороги Q06 (100 → 20)."""
    return (mock.patch.object(dvizhok, "seti", mini_seti6), mock.patch.object(kv6, "N1", 100), mock.patch.object(kv6, "N2", 20))


def chesten(v, stend, e=(0, 1, 2), sidy=("S1", "S2")):
    """Порча цен с Y не меняет выбор Y (набор, оценки, порог): True/False и описание первого расхождения."""
    a, b, c = nastrojki()
    with a, b, c:
        for ee in e:
            for sid in sidy:
                ch = vybor_podpis(stend.kuby["chistyj"], v, stend.god, ee, sid)
                for nazv in ("vse_ceny", "pervaya_sessiya"):
                    if not ravny(ch, vybor_podpis(stend.kuby[nazv], v, stend.god, ee, sid)):
                        return False, f"{v.nomer}: выбор года {stend.god} (e={ee}, {sid}) изменился при порче «{nazv}»"
    return True, ""


def razmery_naborov(v, stend):
    """Размеры наборов на чистом кубе по всем (e, стратегия, бумага) — сравнение пустого с пустым ничего не доказывает."""
    a, b, c = nastrojki()
    with a, b, c:
        return [len(x[1]) for e in (0, 1, 2) for sid in ("S1", "S2") for x in vybor_podpis(stend.kuby["chistyj"], v, stend.god, e, sid)]


def lovit_mutant(v, stend, mutant):
    """Мутант окна пойман: при подменённом правиле выбор с порчей цен Y отличается от выбора без порчи."""
    with mock.patch.object(krug_okno, "pravilo_okna", kc.mutanty()[mutant]):
        ok, _ = chesten(v, stend)
    return not ok


def lovit_sharpe_goda_Y(v, stend):
    """Нечестный выбор: Шарп окна подменён Шарпом самого года Y — проверка обязана это увидеть."""
    with mock.patch.object(krug_okno, "sharpe_vektor", lambda kub, sid, t, god, okno, e, ic: np.round(kub.sharpe_goda(sid, t, god, e, ic), 9)):
        ok, _ = chesten(v, stend)
    return not ok
