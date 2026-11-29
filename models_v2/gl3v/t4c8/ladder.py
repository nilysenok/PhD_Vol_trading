"""Р6-K8C, K8-3: единый перечень лестниц цикла 8 по h — id пар, формулы-описания, роли и условия (до счёта).

Источник — карточки `T4/C8/C8_CARD_h{1,5,22}.md` (разд. 3, 5, 8) и ARH8 разд. 3–5; правка кодера — раздел «правка кодера K8C» в ARH8.
Роли: main — ступень лестницы и итог F; ctrl — база B0, контроли и плацебо (к1, к2, ½-контроли, сдвиг 252); abl — абляции; diag — диагностика, на выбор не влияет.
Абляций (abl) в карточках C8 нет: их перечень пуст, пары не заводятся. K1 и K1p не регистрируются (умолчание (111)).
Пар в реестре (dev): h1 — 14, h5 — 11, h22 — 11 (всего 36); из них Г-пары — 3 (по одной на h). Общий перечень для регистрации (`reg`), счёта (`run`) и отчётов (`rep`)."""
from __future__ import annotations

HS = (1, 5, 22)
PREFIX = {h: f"T4C8H{h}." for h in HS}
SERIES = ".r2"                                                     # серия перерегистрации ((118)); серия без суффикса — первая регистрация 11:55:03, не используется
REREG_NOTE = "перерегистрация: code_sha изменён до счёта (гонка K8-2/K8-3, (118))"
ROLES = ("main", "ctrl", "abl", "diag")
DIAG_DIR = "docs/otchety/gl3v/T4/C8/diag"
G_NOTE = "диагностика, посчитано до регистрации (Р6-ARH8)"
G_SCRIPTS = {1: ("d1_mix.py", "d2_chan.py", "d3_h22.py"), 5: ("d1_mix.py", "d2_chan.py", "d3_h22.py"), 22: ("d2_chan.py", "d3_h22.py")}
POWER_NOTE = {22: "мощность: M22, P22 — на грани; HK22 — заведомо недостаточна"}

# id -> (роль, условная ступень (по принятию предыдущей), параметров, формула-описание); порядок — как в карточках
_S = {
    1: {
        "B0": ("ctrl", False, 0, "база: D1 над L (T4C4K.F), ряд единицы C5"),
        "HH": ("main", False, 18, "ln F = ln F_B0 + S_i(a_i + w·ℓ_HH), ℓ_HH = ln F_LIN − ln F_B0, w ∈ [0, 1], R"),
        "HH½": ("main", True, 0, "ln F = ½ ln F_B0 + ½ ln F_LIN (S1′, если HH не принят)"),
        "HHk": ("ctrl", False, 18, "контроль HH: ℓ_K = ln F⁰ − ln F_B0 (без поправки C7)"),
        "HHk½": ("ctrl", True, 0, "контроль HH½: √(F_B0·F⁰)"),
        "HHp": ("ctrl", False, 18, "плацебо HH: ℓ = ln F⁰ + ln A_LIN(−252) − ln F_B0, первые 252 сессии A = 1"),
        "HH½p": ("ctrl", True, 0, "плацебо HH½: √(F_B0·F⁰·A_LIN(−252)), первые 252 сессии A = 1"),
        "HHi": ("main", True, 17, "ln F = ln F_B0 + S_i(a_i + (w + δ_i)·ℓ_HH), штраф λΣδ², R: λ ∈ {10; 1; 0,1}, θ = 0 ⇔ δ ≡ 0 (S2, над принятым S1/S1′)"),
        "F": ("main", False, 0, "итог цикла: принятая ступень или B0 (своего ряда нет)"),
        "C1k": ("ctrl", False, 0, "контроль к1: ряд единицы C5/C7"),
        "C2k": ("ctrl", False, 0, "контроль к2: 19 перестановок ln A_LIN блоками по 22, seed 1…19, без np.roll"),
        "G": ("diag", False, 0, "Г-пара: диагностики Р6-ARH8, посчитанные до регистрации"),
        "HHg": ("diag", False, 18, "HH с GBM C7 вместо LIN"),
        "HH.2018": ("diag", False, 18, "HH, пул только из пар t⁺ ≥ 2018-02-01 (LIN активен)"),
    },
    5: {
        "B0": ("ctrl", False, 0, "база: C7 ANC, ряд единицы C7 h5"),
        "ANC-L": ("main", False, 18, "ln F = ln F⁰ + S_i(a_i + w·ln(L/F⁰)), w ∈ [0, 1], R"),
        "ANC-Lp": ("ctrl", False, 18, "плацебо ANC-L: ln(L/F⁰) сдвинут на 252 сессии бумаги, F⁰ текущий; первые 252 — запасной ряд (ℓ = 0)"),
        "ANC-Ly": ("main", True, 18, "ANC-L, переоценка w в первый торговый день января"),
        "P5½": ("main", True, 0, "ln F = ½ ln F⁰ + ½ ln L, без S и R"),
        "P5½p": ("ctrl", True, 0, "плацебо P5½: √(F⁰·L(−252)); первые 252 сессии L := F⁰"),
        "F": ("main", False, 0, "итог цикла: ANC-L / ANC-Ly / P5½ по правилу карточки или ANC (своего ряда нет)"),
        "C1k": ("ctrl", False, 0, "контроль к1: ряд единицы C7 h5"),
        "C2k": ("ctrl", False, 0, "контроль к2: 19 перестановок ln(L/F⁰) блоками по 22, seed 1…19, без np.roll"),
        "G": ("diag", False, 0, "Г-пара: диагностики Р6-ARH8, посчитанные до регистрации"),
        "ANC-Lк": ("diag", False, 18, "ln F = ln L + S_i(a_i + w·ln(F⁰/L)): вклад уровня ядра"),
    },
    22: {
        "B0": ("ctrl", False, 0, "база: резерв LightGBM T3c3.F3 = L, ряд единицы C5"),
        "P22": ("main", False, 18, "ln F = ln L + S_i(a_i + w·ln(M/L)), M = √(X·L), w ∈ [0, 1], R"),
        "P22p": ("ctrl", False, 18, "плацебо P22: ln X сдвинут на 252 сессии бумаги, L текущий; первые 252 — X := L"),
        "M22": ("main", True, 0, "ln F = ½ ln X + ½ ln L, без S и R (S1′, если P22 не принят)"),
        "M22p": ("ctrl", True, 0, "плацебо M22: √(X(−252)·L); первые 252 сессии X := L"),
        "HK22": ("main", True, 18, "ln F = ln F_S1 + S_i(a_i + w·ln(F⁰₂₂/F_S1)), R (S2, над принятым S1/S1′)"),
        "HK22p": ("ctrl", True, 18, "плацебо HK22: ln F⁰₂₂ сдвинут на 252 сессии; первые 252 — F⁰₂₂ := F_S1"),
        "F": ("main", False, 0, "итог цикла: принятая ступень или B0 (своего ряда нет)"),
        "C1k": ("ctrl", False, 0, "контроль к1: ряд единицы C7 h22"),
        "C2k": ("ctrl", False, 0, "контроль к2: 19 перестановок ln X блоками по 22, seed 1…19, без np.roll"),
        "G": ("diag", False, 0, "Г-пара: диагностики Р6-ARH8, посчитанные до регистрации"),
    },
}
IDS = {h: tuple(_S[h]) for h in HS}
ROLE = {h: {i: v[0] for i, v in _S[h].items()} for h in HS}
COUNTS = {1: 14, 5: 11, 22: 11}                                    # объявлено карточками разд. 8 (h1 — 12 + 2 диагностики)


def ids(h: int) -> list:
    return list(IDS[h])


def role_of(h: int, i: str) -> str:
    return _S[h][i][0]


def formula_of(h: int, i: str) -> str:
    return _S[h][i][3]


def n_params(h: int, i: str) -> int:
    return _S[h][i][2]


def is_conditional(h: int, i: str) -> bool:
    return _S[h][i][1]


def g_paths(h: int) -> list:
    return [f"{DIAG_DIR}/{s}" for s in G_SCRIPTS[h]]


def note_of(h: int, i: str) -> str:
    """Пометка строки реестра: цикл, роль, условность, формула; для Г-пары — статус и путь скрипта; для h22 — объявление мощности (до счёта)."""
    role = role_of(h, i)
    if i == "G":
        txt = f"{G_NOTE}; путь: {'; '.join(g_paths(h))}"
    else:
        txt = f"гибрид цикл 8 (шкала О), dev; роль {role}{'; условная: по принятию предыдущей ступени' if is_conditional(h, i) else ''}; {formula_of(h, i)}"
    return f"{REREG_NOTE}; " + txt + (f"; {POWER_NOTE[h]}" if h in POWER_NOTE and i != "G" else "")


def pid(h: int, i: str) -> str:
    """Полный id пары реестра серии `.r2` по короткому id ступени."""
    return PREFIX[h] + i + SERIES


def base_id(h: int, rid: str) -> str:
    """Короткий id ступени по полному id реестра (серия `.r2` или первая)."""
    s = rid[len(PREFIX[h]):]
    return s[:-len(SERIES)] if s.endswith(SERIES) else s


def registered(h: int) -> list:
    return [pid(h, i) for i in IDS[h]]


def all_registered() -> list:
    return [(i, h) for h in HS for i in registered(h)]
