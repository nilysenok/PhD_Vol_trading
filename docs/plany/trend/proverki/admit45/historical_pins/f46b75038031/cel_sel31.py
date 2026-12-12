"""Т-009, Л63: правила круга 31 (CEL_KARTOCHKA.md, «Круг 31 — сетка разработки», объявлена 09.12.2026 до счёта) — три правила соединения полосы Supertrend H4 и канала Дончиана H1 на месте `uDN50` (объединение, max).
Полоса и канал — те же ряды состояний, из которых у основы S4w строится `uDN50` (`cel_sel16.bar_states16`: полоса `cel_run4.states`, канал `cel_sel14.donchian_on`, под фильтром рынка `mf` — `mf_apply(.., "e")` у обоих);
меняется только соединение; затем `xd`, правило состояния и множитель неполного входа `e5` — по состоянию после соединения (как у `aDN`, `cel_sel23.and_states`). Состояние на баре i — по данным до бара i включительно
(цикл идёт вперёд, бар i + 1 не читается); позиция бара — после его закрытия, исполнение — как у основы. Плеча нет: сумма весов считается в `cel_sel25` (`cel_sel12.check_leverage`).

eDN (Г66). Вход — на баре, где длинные и полоса, и канал; держится, пока длинный канал (состояние полосы после входа не важно); бар, где канал перестал быть длинным, — выход; новый вход — снова на баре, где длинные оба.
hDN (Г67). Вход — на баре, где длинные оба; держится, пока длинный хотя бы один; выход — на баре, где не длинный ни один; новый вход — снова по обоим.
kDN (Г68, в сетку не включено — остановка до счёта, см. CEL_KRUG31.md). Вход — на баре, где длинный хотя бы один; если за время позиции (включая бар входа) канал был длинным хотя бы на одном баре — выход на первом баре, где канал
  не длинный, иначе — на первом баре, где не длинная полоса. На баре выхода позиции нет (по букве карточки: немедленный вход на том же баре невозможен); на следующем баре вход снова по общему условию. Если на баре выхода по каналу
  полоса ещё длинная, на следующем баре вход происходит сразу: правило отличается от объединения лишь одиночными барами выхода (`kdn_state`, тест `test_kdn_differs_from_union_only_on_isolated_exit_bars`)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_run4 as R4  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel14 as S14  # noqa: E402
import cel_sel15 as S15  # noqa: E402
import cel_sel16 as S16  # noqa: E402

KINDS = ("eDN", "hDN", "kDN")


def edn_state(band, chan):
    """eDN: вход — длинные оба; держится, пока длинный канал; bool по барам."""
    out, on = np.zeros(len(band), bool), False
    for i in range(len(band)):
        on = bool(chan[i]) if on else bool(band[i] and chan[i])
        out[i] = on
    return out


def hdn_state(band, chan):
    """hDN: вход — длинные оба; держится, пока длинный хотя бы один; bool по барам."""
    out, on = np.zeros(len(band), bool), False
    for i in range(len(band)):
        on = bool(band[i] or chan[i]) if on else bool(band[i] and chan[i])
        out[i] = on
    return out


def kdn_state(band, chan):
    """kDN: вход — длинный хотя бы один; если за время позиции канал был длинным — выход на первом баре с недлинным каналом, иначе — на первом баре с недлинной полосой; на баре выхода позиции нет."""
    out, on, seen = np.zeros(len(band), bool), False, False
    for i in range(len(band)):
        if on:
            seen = seen or bool(chan[i])
            on = bool(chan[i]) if seen else bool(band[i])
        elif band[i] or chan[i]:
            on, seen = True, bool(chan[i])
        out[i] = on
    return out


COMBINE = {"eDN": edn_state, "hDN": hdn_state, "kDN": kdn_state}


def raw_states(mk, pt, cache=None):
    """{бумага: (полоса bool по барам, канал bool по барам)} точки с `dn`: полоса `cel_run4.states`, канал `cel_sel14.donchian_on`; фильтр рынка `mf` (режим `e`) — к обоим, как у `bar_states16`."""
    out = {}
    for t, s0 in R4.states(mk, pt, cache).items():
        b = mk.bars[pt.tf][t]
        s, ch = np.asarray(s0, float), S14.donchian_on(mk, pt, t, b).astype(float)
        if pt.mf:
            fl = S12.flag_of(mk, pt, pt.mf[0], t)
            s, ch = S11.mf_apply(s, fl, "e"), S11.mf_apply(ch, fl, "e")
        out[t] = (s > 0, ch > 0)
    return out


def states31(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, множитель по барам)} точки круга 31 (`pt.ag` — eDN | hDN | kDN, канал — `pt.dn`): соединение, затем `xd`, правило состояния и неполный вход по состоянию после соединения."""
    assert pt.ag in KINDS and pt.dn, "круг 31: правило соединения и канал dn"
    out = {}
    for t, (band, chan) in raw_states(mk, pt, cache).items():
        b = mk.bars[pt.tf][t]
        s = COMBINE[pt.ag](band, chan).astype(float)
        s = S16.rule_state(b, S15.xe_state(b, s, pt.xe) if pt.xe else s, pt)
        out[t] = (s > 0, S12.entry_mult(s, S12.flag_of(mk, pt, pt.e5[0], t), pt.e5[1]) if pt.e5 else np.ones(len(s)))
    return out


GROUPS = ("both", "band", "chan", "none")


def day_groups(b, band, chan):
    """(дни сессий бумаги, группа на каждый день): по состоянию полосы и канала на последнем баре ПРЕДЫДУЩЕЙ сессии (оно известно к открытию дня): 0 — оба длинные, 1 — только полоса, 2 — только канал, 3 — ни один
    (позиция дня возникает внутри дня; у первого дня — тоже 3)."""
    last = np.r_[b.day[1:] != b.day[:-1], True]
    bd, cd = np.asarray(band)[last], np.asarray(chan)[last]
    g = np.where(bd & cd, 0, np.where(bd, 1, np.where(cd, 2, 3)))
    return b.day[last], np.r_[3, g[:-1]]


if __name__ == "__main__":
    band = np.array([1, 1, 0, 0, 1, 1, 0, 1, 0], bool)
    chan = np.array([0, 1, 1, 0, 0, 1, 1, 1, 0], bool)
    assert list(edn_state(band, chan)) == [0, 1, 1, 0, 0, 1, 1, 1, 0] and list(hdn_state(band, chan)) == [0, 1, 1, 0, 0, 1, 1, 1, 0]
    assert list(kdn_state(band, chan)) == [1, 1, 1, 0, 1, 1, 1, 1, 0]
    print("OK")
