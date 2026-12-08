"""Лист ИТ-Л4: раздел 5 (результаты) описания итоговой модели — таблицы из csv построителей `st37_run` (сравнение с HAR-J K14, вклад, годы, бумаги) и `st39_run` (два периода) и цели из `CELI_K11.csv`.
Числа — только из файлов (`st40_src`, csv `itog_x026/`); текст между таблицами строится из тех же чисел, таблицы — моноширинные блоки не шире 60 знаков."""
from __future__ import annotations

from .consts import HORIZONS
from .st40_src import Src, csv_rows, num, targets
from .st40_tabl import block, pv, ru, sg
from .st44_tri import OPORA, stroki_text, tri_text

WIN = {"full": "full А", "bez2022": "без 2022", "2019": "2019", "t19sep": "2019 отд.", "fullB": "full Б"}
WIN_V = {"full": "full А", "bez2022": "без 2022", "2019": "2019", "dev": "dev"}
STEP_BASE = {("опора", "K14"), ("версия", "опора")}  # шаги: опора против K14, версия против опоры (в форме версии); шаги «опора*» (лучшая по dev форма) в описание не входят


def load(src: Src) -> dict:
    """Строки csv по ключам: sr[(h, окно)] — сравнение с K14; vu[(h, ряд, окно)] — М17 ряда; vs[(h, ряд, окно)] — шаг; go[(h, год)] — по годам; tk[h] — по бумагам; pe — два периода."""
    sr = {(int(r["h"]), r["okno"]): r for r in csv_rows(src, "sravn")}
    vu = {(int(r["h"]), r["ryad"], r["okno"]): r for r in csv_rows(src, "vklad") if r["tip"] == "uroven"}
    vs = {(int(r["h"]), r["ryad"], r["okno"]): r for r in csv_rows(src, "vklad") if r["tip"] == "shag" and (r["ryad"], r["baza"]) in STEP_BASE}
    go = {(int(r["h"]), int(r["god"])): r for r in csv_rows(src, "godam")}
    tk = {h: [r for r in csv_rows(src, "tikery") if int(r["h"]) == h] for h in HORIZONS}
    return {"sr": sr, "vu": vu, "vs": vs, "go": go, "tk": tk, "pe": csv_rows(src, "period", ","), "tri": csv_rows(src, "tri"), "stroki": csv_rows(src, "stroki"), "vy": csv_rows(src, "vyhod")}


def t_targets(src: Src) -> str:
    rows = [[lab, ru(goal, 3), ru(fact, 6), ru(m, 2)] for lab, h, goal, fact, m in targets(src)]
    return block(["число", "цель", "факт", "запас, %"], rows)


def t_readings(C: dict) -> str:
    rows = [[f"h{h}", C["ver"][h]["forma"]] + [ru(C["ver"][h][k], 6) for k in ("full_a", "full_b", "t2019", "dev")] for h in HORIZONS]
    return block(["h", "форма", "full А", "full Б", "2019", "dev"], rows, left=2)


def t_dm(L: dict, h: int) -> str:
    rows = [[WIN[o], ru(num(L["sr"][(h, o)]["m17_versiya"]), 4), ru(num(L["sr"][(h, o)]["m17_k14"]), 4), sg(num(L["sr"][(h, o)]["razn_pct"])), pv(num(L["sr"][(h, o)]["p_nw"])),
             pv(num(L["sr"][(h, o)]["p_proekt"]))] for o in WIN]
    return block(["окно", "версия", "K14", "разн,%", "p_NW", "p_пр"], rows)


def t_holm(L: dict) -> str:
    rows = [[WIN[o], f"h{h}", pv(num(L["sr"][(h, o)]["p_nw_holm"])), pv(num(L["sr"][(h, o)]["p_proekt_holm"]))] for o in ("full", "bez2022", "2019") for h in HORIZONS]
    return block(["окно", "h", "p_NW Холм", "p_пр Холм"], rows)


def t_level(L: dict, h: int) -> str:
    rows = [[lab] + [ru(num(L["vu"][(h, ry, o)]["m17"]), 4) for o in WIN_V] for lab, ry in (("K14", "K14"), ("опора", "опора"), ("версия", "версия"))]
    return block(["ряд"] + list(WIN_V.values()), rows)


def t_steps(L: dict) -> str:
    rows = []
    for h in HORIZONS:
        for lab, ry in (("K14>опора", "опора"), ("опора>версия", "версия")):
            for o in ("full", "bez2022", "2019"):
                r = L["vs"][(h, ry, o)]
                rows.append([f"h{h}", lab, WIN_V[o], sg(num(r["razn_pct"])), pv(num(r["p_nw"])), pv(num(r["p_proekt"]))])
    return block(["h", "шаг", "окно", "разн,%", "p_NW", "p_пр"], rows, left=3)


def t_years(L: dict) -> str:
    ys = sorted({y for _, y in L["go"]})
    rows = [[str(y)] + [sg(num(L["go"][(h, y)]["versiya_k14_pct"])) for h in HORIZONS] for y in ys]
    return block(["год", "h1", "h5", "h22"], rows)


def t_period(L: dict) -> str:
    pe = [r for r in L["pe"] if r["blok"] == "tsel_versii"]
    rows = [[r["chislo"], r["tsel"].replace(".", ","), ru(num(r["versiya_do2025"]), 6), ru(num(r["versiya_do0302"]), 6), "да" if r["status_do2025"] == r["status_do0302"] == "vzyata" else "нет"] for r in pe]
    return block(["число", "цель", "до 2025", "до 03.02", "взята"], rows)


def t_period_k14(L: dict) -> str:
    pe = [r for r in L["pe"] if r["blok"] == "tsel_versii" and "full+" not in r["chislo"]]
    rows = [[r["chislo"], ru(num(r["versiya_do0302"]), 4), ru(num(r["k14_do0302"]), 4), sg(num(r["delta_do0302_pct"]), 2)] for r in pe]
    jf = [r for r in L["pe"] if r["blok"] == "yanv_fev_2026"]
    rows2 = [[f"h{r['h']}", r["strok"], ru(num(r["versiya_do0302"]), 4), ru(num(r["k14_do0302"]), 4), sg(num(r["delta_do0302_pct"]), 2)] for r in jf]
    return block(["число", "версия", "K14", "разн,%"], rows) + "\n\nЯнварь — начало февраля 2026 (даты прогноза 2026 года, цель не позже 03.02.2026):\n\n" + block(["h", "строк", "версия", "K14", "разн,%"], rows2)


def sec5(C: dict, R) -> str:
    L, src = C["L"], C["src"]
    r = lambda *ks: "".join(R(k) for k in ks)  # noqa: E731
    taken = all(fact <= goal for _, _, goal, fact, _ in targets(src))
    ver = C["ver"]
    return "\n\n".join([
        "## 5. Результаты",
        "Метрика — M17: среднее по 17 бумагам среднего QLIKE бумаги; QLIKE — среднее r − ln r − 1, где r = RV / прогноз RV; меньше — лучше. Чтение А (основное): строка относится к году ДАТЫ прогноза 2017–2025, цель RV > 0, "
        "в том числе строки конца декабря 2025, цель которых закрыта в январе 2026. Чтение Б (прежнее определение пакета): цель не позже 31.12.2025. Тест 2019 — даты прогноза 2019 года из общего прогона. "
        "dev — цель не позже 31.12.2021. Все цифры — потолок: версия выбрана среди многих открытых пар (раздел 6).",
        "### 5.1. Шесть чисел и две дополнительные цели (чтение А)",
        f"Цели владельца: full и тест 2019 на каждом горизонте и дополнительно full не выше {ru(C['goals'][('full_plus', 5)], 3)} на h5 и не выше {ru(C['goals'][('full_plus', 22)], 3)} на h22 (факт не выше цели — цель взята). "
        f"Взяты все восемь: {'да' if taken else 'нет'}. Запас — доля цели, на которую факт ниже цели.\n\n{t_targets(src)}",
        f"### 5.2. Чтение А и чтение Б рядом\n\n{t_readings(C)}\n\nВерсия по горизонтам задана файлом `krug_11/VYBOR_K11.csv`; форма прогноза — раздел 3.5.",
        "### 5.3. Сравнение с HAR-J K14 и тест Дибольда — Мариано",
        f"Тест Дибольда — Мариано проверяет, отличается ли средняя разность потерь двух прогнозов от нуля. Дневная разность d_t — сумма по бумагам даты (потеря версии − потеря K14), делённая на 17 и число наблюдений бумаги; "
        f"сумма ряда равна разности M17 {r('dm_d')}. Отрицательная разность — версия лучше. p_NW — p-значение с поправкой Ньюи — Уэста, p_пр — тест проекта, оба двусторонние {r('dm_def')}. "
        "Окна: full А; без 2022 — full без дат 2022 года; 2019 — общий прогон K14; 2019 отд. — справка: отдельный прогон HAR-J на 2019 год; full Б — чтение Б.\n\n"
        + "\n\n".join(f"h{h}:\n\n{t_dm(L, h)}" for h in HORIZONS)
        + f"\n\nПоправка Холма по трём горизонтам {r('holm')}:\n\n{t_holm(L)}",
        "### 5.4. Вклад опоры и деревьев",
        f"Три ряда в одной форме прогноза (форма версии): HAR-J K14; опора без деревьев ({OPORA}); версия (опора и деревья). Шаг «K14>опора» — что даёт опора относительно HAR-J K14; шаг «опора>версия» — что добавляют деревья "
        "относительно опоры (отрицательная разность — улучшение).\n\n" + "\n\n".join(f"h{h}:\n\n{t_level(L, h)}" for h in HORIZONS) + f"\n\n{t_steps(L)}",
        f"### 5.5. По годам\n\nРазность M17 версии и K14 по годам даты прогноза, % (отрицательная — версия лучше).\n\n{t_years(L)}",
        f"### 5.6. Два периода\n\nКроме 2017–2025 версия посчитана на периоде до 03.02.2026: якорь 2026 — обучение на парах с целью до 01.01.2026. Версия зафиксирована до этих строк, поэтому строки 2026 года — новый просмотр, "
        f"а не выбор.\n\n{t_period(L)}\n\n{t_period_k14(L)}",
        "### 5.7. Таблица «K14, опора без деревьев, версия»",
        f"Обязательная таблица блока X-032 (п. 4 решений владельца 08.12.2026): три ряда на каждом горизонте. «K14» — базовая HAR-J; «опора» — опора без деревьев ({OPORA}) в форме прогноза версии; «версия» — опора и деревья. "
        "M17, чтение А: год даты прогноза 2017–2025, rv > 0; «full Б» — цель не позже 31.12.2025; «без 2022» — full без дат 2022 года; «2019» — даты 2019 года общего прогона K14; dev — цель не позже 31.12.2021 (без теста). "
        "Шаг: отрицательный процент — первый ряд лучше; p — тест разности потерь (Ньюи — Уэст с лагом max(5, h − 1) и тест проекта). Числа совпадают с `VKLAD.csv` до шести знаков; полные таблицы — `zakrytie/TRI_STROKI.md`. "
        f"Все цифры — потолок (выбор среди многих открытых пар, раздел 6).\n\n{tri_text(L['tri'])}",
        "### 5.8. Три строки сравнения",
        "Три строки сравнения блока X-032 показывают, что даёт опора и откуда берётся выигрыш; все пары уже были открыты в `POPYTKI.csv` до блока, новых пар не открыто. Выбор внутри строки — только по dev (правило карточки круга 11) "
        "или условием строки; по full и тесту 2019 не выбрано ничего. «Цели» — сколько из восьми целей владельца взято (full, тест 2019 и две дополнительные full). full и тест 2019 — потолок. Пары (ступень, форма) — в `zakrytie/STROKI_SRAVNENIYA.md` и в приложении.\n\n"
        f"{stroki_text(L['stroki'])}",
    ]) + "\n"
