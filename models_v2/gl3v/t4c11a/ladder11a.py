"""Р7-K11A, K11A-2: единый перечень пар цикла 11А h1 — id, роли, формулы-описания (до счёта). Источник — карточка `T4/C11/A/C11_CARD_h1.md` (разд. 3, 5, 7) и `ARH11_A.md`.

Роли: main — ступень (S1 HGN, S2 A3N) и итог F; ctrl — база B0 = HG (вердикт Р7-VC10 «воспроизведено»), контроли (плацебо 252, к1, к2); abl — абляции HGt, HGtm, HGtS (вклад ёмкости, помесячной, S);
mech — строки механизма A3, INL; diag — Г-пара (диагностика, посчитано до регистрации Р7-ARH-A). K1 не регистрируется (умолчание (111)).
Пар dev — 14. N Холма цикла — пары без B0, G и C2k (11: HGN, HGNp, HGt, HGtm, HGtS, A3N, A3Np, A3, INL, C1k, F); к2 «не в N Холма» (карточка разд. 7)."""
from __future__ import annotations

H = 1
PREFIX = "T4C11AH1."
DIAG_DIR = "docs/otchety/gl3v/T4/C11/A/diag"
CARD_DIR = "docs/otchety/gl3v/T4/C11/A"
G_SCRIPTS = ("a0_int.py", "a1_hyp.py")
G_NOTE = "диагностика, посчитано до регистрации (Р7-ARH-A)"
G_DESC = ("31 вариант на dev (6 плацебо), потолок: HGN к HG +1,05 % (p 0,127), к HH½ +3,32 % (p 0,032); A3N к HG +0,70 %, к HH½ +2,98 %; A3 к HH½ +1,03 % (p 0,006); "
          "INT к HH½ −0,02 %: ноль поправки — ядро, а не гибрид; HGd = HG побитно; HGNp −3,01 % к HG; HGtm +0,82 %, HGtS +0,69 %, HGt +0,53 % к HG; доверие по состоянию TRs −0,57 % к HG")
VC10_VERDICT = "Р7-VC10 «воспроизведено» (docs/otchety/gl3v/VERIFY_C10.md, 30.11.2026 17:5x, ряды побитно, HG принят, full 0,3488)"
POWER = "мощность: HGN к HG 0,44 в точке, 0,23–0,34 при ожидании (недостаточна); A3N к HG 0,29 / 0,17–0,22; к HH½ 0,72 / 0,67"
ROLES = ("main", "ctrl", "abl", "mech", "diag")
NOT_HYP = ("B0", "G", "C2k")

# id -> (роль, параметров, формула-описание); порядок — как в карточке, разд. 7
_S = {
    "B0": ("ctrl", 0, "база R1: HG цикла 10 (ряд единицы `T4C10H1`, PIN sha; HH½ + деревья по 13 признакам, 50…400 деревьев под R); вердикт VC10 в note"),
    "HGN": ("main", 13, "S1: ln F = ln HH½ + S_i(g_n(x₁₃)); g — LightGBM gamma, init_score = ln HH½, 13 входов; n ∈ {0; 200; 400; 800; 1600} под R (1 января); помесячная переоценка в точке года; S по бумаге на пуле подгонки"),
    "HGNp": ("ctrl", 13, "плацебо HGN: 13 входов сдвинуты на 252 сессии бумаги без переноса (первые 252 — NaN); опора не трогается"),
    "HGt": ("abl", 13, "абляция: как HG, но n ∈ {0; 200; 400; 800; 1600}, годовая, без S (вклад ёмкости)"),
    "HGtm": ("abl", 13, "абляция: HGt + помесячная переоценка (вклад помесячной)"),
    "HGtS": ("abl", 13, "абляция: HGt + S, годовая (вклад S при годовой)"),
    "A3N": ("main", 36, "S2 (условная): ln INL = ln LIN + clip(θᵀx̃₂₃, ±1,5), θ под R (λ ∈ {10; 1; 0,1; 0,01; 0,001}, θ = 0 в сетке), годовая; ln A3 = ½ ln B0c8 + ½ ln INL; ln F = ln A3 + S_i(g_n(x₁₃)), корректор как у HGN, init_score = ln A3"),
    "A3Np": ("ctrl", 36, "плацебо A3N: 23 и 13 входов сдвинуты на 252 сессии бумаги без переноса (LIN: NaN → 0); опора LIN, B0c8 не трогается"),
    "A3": ("mech", 23, "строка механизма: ln A3 = ½ ln B0c8 + ½ ln INL (поправка ядра с нулём на LIN); θ = 0 ⇒ HH½"),
    "INL": ("mech", 23, "строка механизма: ln INL = ln LIN + clip(θᵀx̃₂₃, ±1,5); θ = 0 ⇒ LIN побитно"),
    "C1k": ("ctrl", 0, "контроль к1 («ничего не знающий» вход): ряд единицы C8 h1, как в C8–C10"),
    "C2k": ("ctrl", 0, "контроль к2: 19 блочных перестановок входов корректора (блок 22 сессии внутри бумаги, seed 1…19; для A3N — и 23 входов INL); опора не трогается, R перезапускается; не в N Холма"),
    "F": ("main", 0, "итог правила разд. 5: HGN, A3N или B0 (своего ряда нет)"),
    "G": ("diag", 0, "Г-пара: диагностики Р7-ARH-A, посчитанные до регистрации"),
}
IDS = tuple(_S)
COUNT = len(IDS)
# ступень -> (база сравнения R1, контроли (е) по точке); порядок решения — ORDER (HGN, затем A3N вместо неё только при выигрыше по DM)
CTLS = {"HGN": ("B0", ("HGNp",)), "A3N": ("B0", ("A3Np",))}
ORDER = ("HGN", "A3N")
# строки механизма и справочных сравнений: (кто, против кого); печатаются всегда, в решение не входят
MECH = (("A3", "HH"), ("INL", "LIN"), ("HGN", "HH"), ("A3N", "HH"), ("HGN", "HGtm"), ("HGN", "HGtS"), ("HGN", "HGt"), ("HGtm", "B0"), ("HGtS", "B0"), ("HGt", "B0"), ("A3N", "HGN"), ("A3", "B0"))
N_PERM = 19
CHAINS = ("HGN", "A3N")


def role_of(i: str) -> str:
    return _S[i][0]


def n_params(i: str) -> int:
    return _S[i][1]


def formula_of(i: str) -> str:
    return _S[i][2]


def g_paths() -> list:
    return [f"{DIAG_DIR}/{s}" for s in G_SCRIPTS]


def note_of(i: str) -> str:
    """Пометка строки реестра: цикл, роль, формула; B0 — вердикт VC10; G — статус, пути скриптов, описание; объявление мощности (до счёта) — у ступеней."""
    if i == "G":
        return f"{G_NOTE}; путь: {'; '.join(g_paths())}; {G_DESC}"
    extra = f"; вердикт: {VC10_VERDICT}" if i == "B0" else (f"; {POWER}" if role_of(i) == "main" and i != "F" else "")
    return f"гибрид цикл 11А (шкала О), dev; роль {role_of(i)}; {formula_of(i)}{extra}"


def pid(i: str) -> str:
    return PREFIX + i


def base_id(rid: str) -> str:
    return rid[len(PREFIX):]


def registered() -> list:
    return [pid(i) for i in IDS]


def all_registered() -> list:
    return [(i, H) for i in registered()]


def n_comparisons() -> int:
    """N Холма цикла: пары без B0, G и C2k."""
    return sum(1 for i in IDS if i not in NOT_HYP)
