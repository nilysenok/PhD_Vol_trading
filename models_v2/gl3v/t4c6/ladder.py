"""Р5-T4C6R: окончательная лестница гибрида цикла 6 по h — единый перечень id, слотов, входов, контролей и пометок мощности.

Источник — карточки `T4/C6/C6_CARD_h{1,5,22}.md` (разд. 3, 4, 8), решения кодеров ступеней `T4/C6/G_h*.md`; K1 не регистрируется (вопрос 2 пакета 29.11 10:00 без ответа, (79)).
Перечень общий для регистрации (`reg`), счёта (`run*`) и отчётов (`rep*`).

Слот = (ступень, простая версия, контроли). Вход слота: первый — B0, второй — выход принятой ступени первого слота (иначе B0).
Простая версия — допустимый контроль ступени (RBlin, AG0, ZYpool): ступень принимается, если прошла R1 против неё; не прошла, а простая прошла R1 против плацебо — принимается простая (карточки, «Условие принятия»).
Контроли-плацебо и CL — во всех слотах контроль ступени и простой версии. Слоёв Λ нет: Λ = КЛ0 объявлен, вклад калибровки 0 (разд. 6).
"""
from __future__ import annotations

HS = (1, 5, 22)
PREFIX = {1: "T4C6H1.", 5: "T4C6H5.", 22: "T4C6H22."}
SLOTS = {
    1: [("N1", None, ("N1p",)), ("G2", None, ("G2p",))],
    5: [("RB", "RBlin", ("RBp",)), ("AG", "AG0", ("AGp",))],
    22: [("ZY", "ZYpool", ("CL",)), ("SB", None, ("SBp",))],
}
# диагностические абляции (справочно, на выбор не влияют; в full не идут): id -> условие
DIAG = {1: {"F.ablD1": "хотя бы одна ступень принята: цепочка над L вместо B0 (F без D1)"}, 5: {"F.ablRB67": "RB принята: без признаков 6–7 (рынок)", "F.ablRB3": "RB принята: без признака 3 (рычаг)"}, 22: {}}
DEFERRED = {"K1": "ждёт ответа владельца (вопрос 2 пакета 29.11, (79))", "K1p": "плацебо K1: то же"}
LAM_NOTE = "Λ = КЛ0 (объявлено): Λ(B0) ≡ B0, Λ(F) ≡ F, вклад калибровки 0"
# мощность до счёта: (нижняя, верхняя граница ожидаемого Δ %, MDE %) — карточки разд. 4; MDE h5 0,9–1,1 → 1,0; h22 3,3–6,5 → нижняя граница 3,3 (мягче к ступени)
POWER = {"N1": (0.3, 1.2, 0.9), "G2": (0.0, 0.8, 0.9), "RB": (0.3, 1.5, 1.0), "RBlin": (0.0, 0.8, 1.0), "AG": (-0.5, 0.5, 1.0), "AG0": (-0.5, 0.5, 1.0),
         "ZY": (0.0, 2.0, 3.3), "ZYpool": (0.0, 2.0, 3.3), "SB": (-2.0, 2.0, 3.3)}
POWER_NOTE = "мощность недостаточна при ожидаемом эффекте"


def power_flag(step: str) -> str:
    """Пометка до счёта: верхняя граница ожидаемого эффекта меньше MDE — «недостаточна»; нижняя меньше, верхняя ≥ MDE — «на грани»."""
    lo, hi, mde = POWER[step]
    if hi < mde:
        return POWER_NOTE
    return "на грани (нижняя граница ожидания ниже MDE)" if lo < mde else "достаточна"


def steps(h: int) -> list:
    return [s for s, _, _ in SLOTS[h]]


def simple_of(h: int, name: str) -> str | None:
    return next((sm for s, sm, _ in SLOTS[h] if s == name), None)


def plac_of(h: int, name: str) -> tuple:
    """Контроли-плацебо (и уровня) слота ступени или её простой версии."""
    return next(c for s, sm, c in SLOTS[h] if name in (s, sm))


def ctls_of(h: int, name: str) -> list:
    """Контроли ступени в R1: простая версия (если есть) и плацебо слота; у простой версии — только плацебо."""
    sm = simple_of(h, name)
    return ([sm] if sm else []) + list(plac_of(h, name))


def slot_names(h: int, k: int) -> list:
    s, sm, c = SLOTS[h][k]
    return [s] + ([sm] if sm else []) + list(c)


def ids(h: int) -> list:
    """Id регистрации горизонта (без префикса): B0, ступени слотов с простыми версиями и контролями, F, абляции по числу слотов, к1, к2, диагностические абляции."""
    out = ["B0"]
    for k in range(len(SLOTS[h])):
        out += slot_names(h, k)
    out += ["F"] + [f"F.abl{k}" for k in range(1, len(SLOTS[h]) + 1)] + ["C1k", "C2k"] + list(DIAG[h])
    return out


def full_ids(h: int, chain: list) -> list:
    """Пары full: принятая цепочка; пустая цепочка — новых пар нет (F ≡ B0)."""
    if not chain:
        return []
    out = ["F", "C1k", "C2k"] + [f"F.abl{k}" for k in range(1, min(len(chain), len(SLOTS[h])) + 1)]
    return [PREFIX[h] + i + ".full" for i in out]


def status_of(h: int, i: str) -> str:
    base = {"B0", *(n for k in range(len(SLOTS[h])) for n in slot_names(h, k))}
    if i in DIAG[h]:
        return "диагностика (условная): " + DIAG[h][i]
    return "исполняется" if i in base else "условная: по принятию цепочки"


def registered(h: int) -> list:
    return [PREFIX[h] + i for i in ids(h)]


def all_registered() -> list:
    return [(i, h) for h in HS for i in registered(h)]
