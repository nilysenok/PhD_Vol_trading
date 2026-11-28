"""Р5-C7E, K7-10: окончательная лестница гибрида цикла 7 по h — единый перечень id, ролей, рецептов, правила принятия и пометок мощности (до счёта).

Источник — карточки `T4/C7/C7_CARD_h{1,5,22}.md` (разд. 3, 4, 5, 8) и ARH7 разд. 6; правка кодера — разд. 11 карточек. Перечень общий для регистрации (`reg`), счёта (`run`) и отчётов (`rep`).
Пар в реестре (dev): h1 — 18, h5 — 17, h22 — 12 (всего 47). K1 и K1p не регистрируются: вопрос 2 пакета 29.11 10:00 без ответа (79); при «да» добавятся 2 пары на h.
Рецепт id — как собрать вариант для `walk`: kind (anc | lin | gbm), blocks — блоки x в LIN (порядок столбцов кадра — `BLOCKS`), use_ell, shift ("x": все блоки x сдвинуты на 252 сессии
бумаги без переноса, ℓ и ядро — нет; "tree": сдвинуты все входы деревьев, LIN-часть прежняя), tree_drop — блоки, убранные из входов деревьев; контроль «perm» — C2k, «mean» — C1k;
«F.abl_<блок>» — принятая ступень без блока (k3, (42)). Правило принятия — `RULES` (ARH7 6.2), порог p = 0,10 (R1 — `t4c2/rule.py`, не двигается)."""
from __future__ import annotations

HS = (1, 5, 22)
PREFIX = {h: f"T4C7H{h}." for h in HS}
P_LIM = 0.10
SHIFT = 252
BLOCKS = {1: (("ER", 1), ("CMP", 2), ("SUR", 1), ("ROB", 1), ("r", 1)),                     # порядок столбцов X кадра (`feat_h1.COLS`)
          5: (("CMP5", 3), ("AGG5", 4), ("LEV", 1), ("r", 1)),
          22: (("ER22", 1), ("ROB22", 1), ("CMP22", 1))}
IDS = {1: ("B0", "ANC", "LIN", "LINk", "GBM", "GBMp", "F", "C1k", "C2k", "D1H", "GBM.nr", "F.abl_ℓ", "F.abl_ER", "F.abl_CMP", "F.abl_SUR", "F.abl_ROB", "F.abl_r", "G"),
       5: ("B0", "ANC", "LIN", "LINk", "GBM", "GBMp", "F", "C1k", "C2k", "GBM.nr", "LIN.cp", "F.abl_ℓ", "F.abl_CMP5", "F.abl_AGG5", "F.abl_LEV", "F.abl_r", "G"),
       22: ("B0", "ANC", "LIN", "LINk", "F", "C1k", "C2k", "F.abl_ℓ", "F.abl_ER22", "F.abl_ROB22", "F.abl_CMP22", "G")}
DEFERRED = {"K1": "ждёт ответа владельца (вопрос 2 пакета 29.11, (79))", "K1p": "плацебо K1: то же"}
ROLE = {"B0": "base", "ANC": "step", "LIN": "step", "GBM": "step", "LINk": "ctl", "GBMp": "ctl", "C1k": "ctl", "C2k": "ctl", "F": "final"}
RUNS = ("B0", "ANC", "LIN", "LINk", "GBM", "GBMp")
CHAIN = {1: ("GBM", "LIN", "ANC"), 5: ("GBM", "LIN", "ANC"), 22: ("LIN", "ANC")}              # порядок проверки принятия (ARH7 6.2)
RULES = {"GBM": dict(r1="а–е против входа слота", better=("LIN", "ANC", "LINk", "GBMp")),     # DM p < P_LIM против каждого
         "LIN": dict(r1="а–е против входа слота", better=("ANC", "LINk")),
         "ANC": dict(r1="а–д против входа слота", better=())}
GATE = {1: "B0", 5: None, 22: "B0"}                                                          # ворота замены: R1 (а)–(д) против B0; h5 — ядро = B0, ворота совпадают с S1
POWER_H22 = "мощность недостаточна — объявлено до счёта (108)"
# (сравнение, нижняя и верхняя граница ожидаемого Δ %, MDE от и до %, пометка карточки дословно) — разд. 4 карточек
POWER = {(1, "ANC"): [("ANC к F⁰", 2.3, 3.0, 0.8, 1.0, "достаточна")], (1, "LIN"): [("LIN к ANC", 1.4, 1.9, 0.8, 1.0, "достаточна")],
         (1, "GBM"): [("GBM к LIN", 0.0, 0.4, 0.37, 0.4, "на грани / недостаточна")], (1, "F"): [("F к B0 (ворота)", 0.5, 0.8, 0.8, 1.0, "на грани")],
         (5, "ANC"): [("ANC к F⁰", 0.0, 1.0, 1.1, 1.9, "недостаточна")],
         (5, "LIN"): [("LIN к F⁰ (ворота)", 0.0, 1.6, 1.1, 1.9, "на грани"), ("LIN к ANC", 0.0, 0.8, 1.1, 1.9, "недостаточна при ожидаемом эффекте")],
         (5, "GBM"): [("GBM к LIN", 0.0, 0.5, 0.4, 1.1, "недостаточна при ожидаемом эффекте")],
         (22, "ANC"): [("ANC к F⁰", 1.0, 3.0, 3.8, 5.8, "недостаточна")], (22, "LIN"): [("LIN к ANC", 0.0, 0.3, 3.8, 5.8, "заведомо недостаточна")],
         (22, "F"): [("F к B0 = L (ворота)", 0.0, 2.0, 3.8, 5.8, "заведомо недостаточна")]}


def ids(h: int) -> list:
    return list(IDS[h])


def block_names(h: int) -> tuple:
    return tuple(n for n, _ in BLOCKS[h])


def cols(h: int, names) -> list:
    """Индексы столбцов X кадра для набора блоков (в порядке кадра)."""
    out, i = [], 0
    for n, w in BLOCKS[h]:
        out += list(range(i, i + w)) if n in names else []
        i += w
    return out


def role_of(i: str) -> str:
    return ROLE.get(i, "diag")


def recipe(h: int, i: str) -> dict | None:
    """Рецепт варианта для `walk` / контроля; None — id без собственного ряда (B0 — ряд цикла 5, F — принятая ступень, G — Г-расчёты)."""
    if i not in IDS[h]:
        return None
    allb, base = block_names(h), dict(kind="lin", use_ell=True, shift=None, tree_drop=())
    table = {"ANC": dict(base, kind="anc", blocks=()), "LIN": dict(base, blocks=allb), "LINk": dict(base, blocks=allb, shift="x"),
             "GBM": dict(base, kind="gbm", blocks=allb), "GBMp": dict(base, kind="gbm", blocks=allb, shift="tree"),
             "GBM.nr": dict(base, kind="gbm", blocks=allb, tree_drop=("r",)), "D1H": dict(base, blocks=("ER",), use_ell=False),
             "LIN.cp": dict(base, blocks=("CMP5",)),
             "C1k": dict(kind="mean"), "C2k": dict(kind="perm", blocks=allb, block_len=66 if h == 22 else 22, seeds=tuple(range(1, 20)))}
    if i.startswith("F.abl_"):
        return dict(kind="abl", drop=i[len("F.abl_"):])
    return table.get(i)


def n_params(h: int, i: str, trees: int = 0) -> int:
    """Сложность для `pick` (42): ANC = 1, LIN = 1 + число столбцов x, GBM = LIN + 3·деревьев; свободные члены бумаг не считаются."""
    k = 1 + sum(w for _, w in BLOCKS[h])
    return {"ANC": 1, "LIN": k, "GBM": k + 3 * trees}[i]


def status_of(h: int, i: str) -> str:
    if i == "B0":
        return "исполняется (ряд цикла 5, не считается)"
    if i in ("ANC", "LIN", "GBM", "LINk", "GBMp"):
        return "исполняется"
    if i == "G":
        return "диагностика (Г-расчёты, читают y)"
    if i.startswith("F.abl_"):
        return "диагностика (k3): условная: по принятию цепочки"
    if role_of(i) == "diag":
        return "диагностика: исполняется, на выбор не влияет"
    return "условная: по принятию цепочки"


def power_of(h: int, i: str) -> str:
    """Пометка мощности до счёта для id (пусто, если у id нет собственного сравнения); h22 — объявление (108) у каждой строки."""
    txt = "; ".join(f"{c}: ожидание +{lo:g}…+{hi:g} %, MDE {m1:g}–{m2:g} %, {t}" for c, lo, hi, m1, m2, t in POWER.get((h, i), []))
    return (txt + "; " if txt else "") + POWER_H22 if h == 22 else txt


def note_of(h: int, i: str) -> str:
    p = power_of(h, i)
    return status_of(h, i) + (f"; {p}" if p else "")


def registered(h: int) -> list:
    return [PREFIX[h] + i for i in IDS[h]]


def all_registered() -> list:
    return [(i, h) for h in HS for i in registered(h)]
