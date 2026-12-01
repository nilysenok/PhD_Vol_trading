"""Р8d-K1S: перечень пар строгой замены K1s до счёта (толкование (133)). Единица N — пара (id, h). Ряды — `T4K1SH{h}.<id>`.

На каждый h (3): K1 (кандидат K1s: дата доступности — утверждение собранием, `events.py`), K1m1, K1p1, K1p (контроли (е)), C2k, CTk (перестановки, печатаются рядом). K1v (свод как есть, чувствительность к Д8) не повторяется.
Справочно «модель + K1s» (точные версии самостоятельных): h1 — 3, h5 — 4, h22 — 3 = 10 пар `X.<модель>`. Простая версия гибрида (`Ks`, h5 — F5s, h22 — HS22ss): слой над ней, справочно, без R1. Всего 9 + 11 + 10 = 30.
**Раскрытие (114):** эффект строгой версии на dev уже видел проверяющий (`VERIFY_K1.md`: h22 ≈ 0, h5 5,34 %, h1 без изменений); пары K1s зарегистрированы после этого просмотра, первая цифра — потолок.
Порог «строк t⁺ = гэп ≥ 100» (`MIN_ROWS`) — как в `T4/K1/K1_CARD.md` разд. 5, не меняется после просмотра: на h5 строгий набор даёт 99 строк, на h22 — 0, ступень на этих h не исполняется (решение о пороге — класс A).
Full — только принятых на dev: `T4K1SH{h}.K1.full` и `T4K1SH{h}.X.<сильнейшая точная, выбрана на dev>.full`."""
from __future__ import annotations

from models_v2.gl3v.t4k1 import inp, ladder as L0

HS = inp.HS
PREFIX = {h: f"T4K1SH{h}." for h in HS}
MAIN = ("K1", "K1m1", "K1p1", "K1p", "C2k", "CTk")
CTLS, PERM, N_PERM, MIN_ROWS = L0.CTLS, L0.PERM, L0.N_PERM, L0.MIN_ROWS
SIMPLE = "Ks"
DISCLOSE = "эффект строгой версии на dev видел проверяющий VERIFY_K1 (h22 ≈ 0, h5 5,34 %, h1 без изменений); пары K1s зарегистрированы после этого просмотра"
NOTE = {
    "K1": "кандидат K1s: ln F = ln(F⁰ + g²) на строках t⁺ = дата гэпа; событие входит, только если утверждено собранием к d (реестр − 10 дней ≤ d, ст. 42 п. 3 закона об АО) и рекомендация известна (announce_pit ≤ d); строгий набор Д8; DPS VTBR × 5000; параметров 0",
    "K1m1": "контроль (е): дата гэпа −1 сессия общего календаря (№ 34), g² тот же",
    "K1p1": "контроль (е): дата гэпа +1 сессия общего календаря (№ 34), g² тот же",
    "K1p": "контроль (е): плацебо, g² на дате + 10 сессий своей бумаги",
    "C2k": "к2: 19 перестановок события в случайный день того же года своей бумаги (seed 1…19, без np.roll); печатается рядом, в решение не входит",
    "CTk": "кT: 19 перестановок бумаг событий внутри года, доходность DPS/P(гэп − 1) сохраняется (seed 1…19); печатается рядом",
    SIMPLE: "справочно: тот же слой над простой версией гибрида; без R1",
}


def refs(h: int) -> list:
    return [f"X.{n}" for n in inp.MODELS_OF[h]]


def simples(h: int) -> list:
    return [SIMPLE] if inp.base_ids(h, "simple") else []


def ids(h: int) -> list:
    return list(MAIN) + refs(h) + simples(h)


def pid(h: int, i: str) -> str:
    return PREFIX[h] + i


def registered(h: int) -> list:
    return [pid(h, i) for i in ids(h)]


def all_registered() -> list:
    return [(i, h) for h in HS for i in registered(h)]


def base_of(h: int, i: str) -> str:
    return inp.base_ids(h, "simple")[0] if i == SIMPLE else inp.base_ids(h, "main")[0]


def note_of(h: int, i: str) -> str:
    if i.startswith("X."):
        return (f"S-K1s (замена K1, (133)) h{h} (шкала О), dev; справочно «модель + K1s» (класс B): тот же слой над точной версией {inp.MODEL_NAMES[i[2:]]} манифеста FIX, потери усредняются по зёрнам; "
                f"в решение R1 не входит; исследовательская; {DISCLOSE}")
    return (f"S-K1s (замена K1, (133)) h{h} (шкала О), dev; база {base_of(h, i)}; {NOTE[i]}; исследовательская; {DISCLOSE}; первая цифра — потолок")


def n_pairs() -> int:
    return sum(len(ids(h)) for h in HS)
