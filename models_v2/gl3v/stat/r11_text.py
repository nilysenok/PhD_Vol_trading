"""Р8-STAT (Ж-324 п. 5, 8, 3; толкование (131)): сборка текста и CSV отчёта R11 из снимка (часть `stat.r11_znach`; поведение не менялось при выносе из него)."""
from __future__ import annotations

import csv
import io

from . import final_stat as FS
from . import r9_znach as Z
from . import r11_calc as C

P, SRC, COLS = Z.P, Z.SRC, Z.COLS
SNAP = P + "STAT/INPUTS/r11_znach_ZH.json"
KAL = P + "KAL/KAL_OSN.csv"
FAM_NEW = "сильнейшие модели главы вне четырёх основных (отдельное семейство, Холм m = 8)"
NEW_FAM_KEY = "strong"
OOS_COLS = ["М17 гибрида, 2022–2025", "М17 базы, 2022–2025", "Δ, %, 2022–2025", "p, 2022–2025", "p Холма, 2022–2025", "p бутстрапа (блоки по h), 2022–2025", "p бутстрапа с Холмом, 2022–2025",
            "Статус, 2022–2025", "MDE(0,5), % М17 базы, 2022–2025", "MDE(0,8), %, 2022–2025", "MDE(0,8) при α/m, %, 2022–2025", "Эффект ниже MDE окна", "Мощность окна 2022–2025",
            "Δ, %, стресс 2020-02…04 (изученный период, справочно)", "p (база лучше), full", "p (база лучше), 2022–2025"]
ALL_COLS = COLS + OOS_COLS
NOTE_OOS = ("Окно 2022–2025 (толкование (127)): пары с t⁺ ≥ 01.01.2022 — вне окна выбора (dev: t⁺ ≤ 31.12.2021); последние сессии 2021 года с целью в 2022 входят. Это не отложенная выборка 2026. "
            "Статус окна — тем же критерием (45), что и full: p Холма < 0,05 и p бутстрапа < 0,05; основной статус — по full (столбец «Статус»), строка окна — доказательство, критерии не меняются. "
            "Бутстрап окна — стационарный совместный по датам, средняя длина блока max(22, 2h) сессий (h1 — 22, h5 — 22, h22 — 44), B = 9999, seed 2811 (объявлено до счёта). "
            "MDE окна — по `pow.mde` (DM, лаг, HLN, Стьюдент T − 1) при одностороннем α = 0,05: эффект, который тест на этом окне замечает с вероятностью 0,5 и 0,8; третье число — при α/m (худший случай Холма). "
            "«Эффект ниже MDE окна»: 0 < Δ < MDE(0,5) — незначимость здесь недостаток мощности, а не доказательство отсутствия эффекта. Стресс 2020-02…04 — период, уже изученный при выборе: историческая стресс-проверка, не независимая выборка.")


def _oos_cells(o: dict | None, strong: bool) -> list:
    n = len(OOS_COLS)
    if not o or o.get("data") != "да":
        return ["—"] * n
    f, p = Z._f, Z._p  # noqa: SLF001
    rev_full = p(1.0 - o["full"]["p1"]) if strong else "—"
    rev_oos = p(1.0 - o["p1"]) if strong else "—"
    return [f(o["m17_new"]), f(o["m17_base"]), f(o["delta_pct"], 3), p(o["p1"]), p(o["p_holm"]), p(o["p_boot"]), p(o["p_boot_holm"]), o["status_oos"], f(o["mde50_pct"], 3), f(o["mde80_pct"], 3),
            f(o["mde80_holm_pct"], 3), "да" if o["below_mde"] else "нет", o["power"], f(o["stress_pct"], 3), rev_full, rev_oos]


def build_rows(inp: dict) -> list:
    idx = {(r["h"], r["hyp"]): r for r in inp["OOS"]["rows"] if r["family"] != NEW_FAM_KEY}
    rows = [r + (_oos_cells(idx.get((r[1], r[3])), False) if r[0] == "full" else ["—"] * len(OOS_COLS)) for r in Z.build_rows(inp)]
    f, p = Z._f, Z._p  # noqa: SLF001
    for o in sorted((r for r in inp["OOS"]["rows"] if r["family"] == NEW_FAM_KEY), key=lambda r: (int(r["h"]), r["hyp"])):
        if o.get("data") != "да":
            rows.append(["full", o["h"], FAM_NEW, o["hyp"], o["hybrid"].split(":")[0], o["base"]] + ["—"] * (len(ALL_COLS) - 6))
            continue
        fu = o["full"]
        st = FS.status_of(fu["p_holm"], fu["p_boot"])
        rows.append(["full", o["h"], FAM_NEW, o["hyp"], o["hybrid"].split(":")[0], o["base"], f(fu["m17_new"]), f(fu["m17_base"]), f(fu["delta_pct"], 3), f(fu["dm_hln"], 3), p(fu["p1"]),
                     p(fu["p_holm"]), p(fu["p_boot_holm"]), str(C.NEW_M), st] + _oos_cells(o, True))
    return rows


def _count(rows: list) -> list:
    """Сколько строк значимо по p Холма < 0,05: full и 2022–2025 по семействам (для вывода «один значимый из девяти»)."""
    out = []
    fams = sorted({r[2] for r in rows if r[0] == "full"})
    num = lambda s: float(str(s).replace(",", "."))  # noqa: E731
    for fam in fams:
        g = [r for r in rows if r[0] == "full" and r[2] == fam]
        a = sum(num(r[11]) < C.ALPHA for r in g)
        g2 = [r for r in g if r[len(COLS) + 4] != "—"]
        b = sum(num(r[len(COLS) + 4]) < C.ALPHA for r in g2)
        out.append(f"| {fam} | {len(g)} | {a} | {len(g2)} | {b} |")
    return out


def _mde_by_h(rows: list) -> list:
    out = []
    for h in ("1", "5", "22"):
        g = [r for r in rows if r[0] == "full" and r[1] == h and r[len(COLS) + 8] != "—"]
        if not g:
            continue
        v = lambda i: [float(str(r[len(COLS) + i]).replace(",", ".")) for r in g]  # noqa: E731
        a, b = v(8), v(9)
        out.append(f"| {h} | {len(g)} | {min(a):.2f} – {max(a):.2f} | {min(b):.2f} – {max(b):.2f} |".replace(".", ","))
    return out


def text(inp: dict, head: str) -> tuple:
    rows = build_rows(inp)
    live = sorted(k for k in inp if k in SRC)
    rel = inp["RELEASE"]
    new = [r for r in rows if r[2] == FAM_NEW]
    L = [f"# R11 — значимость гибрида: семейства R10, новое семейство «сильнейшие модели вне четырёх основных», окно 2022–2025 (Ж-324 п. 5, 8; толкование (131))", "",
         f"Статус: **разработка, после аудита.** Выпуск FIX R{rel} (номер — из манифеста). Окно full — 2017–2025 (просмотр); dev — 2017–2021; рядом с full — окно 2022–2025 (t⁺ ≥ 01.01.2022, вне окна выбора). "
         "Гибрид — канал блока `hybrid` манифеста (подпись канала — в `STAT/FINAL_ZH1.csv`).",
         f"Код: git {head}; модули `models_v2/gl3v/stat/r11_znach.py`, `r11_calc.py`, `r11_known.py`, `r10_oos.py`. Генератор: `python3 -W ignore -m models_v2.gl3v.stat.r11_znach --write | --check | --check-known`.",
         "Входы (sha256, 12 знаков): " + "; ".join(f"`{SRC[k]}` {inp[k]['sha'][:12]}" for k in live) + f"; `{KAL}` {inp['KAL_SHA'][:12]}; строки окна 2022–2025 и нового семейства (расчёт при `--write`) {inp['OOS']['sha'][:12]}; снимок `{SNAP}`.", "",
         "Методика — `STAT/STAT_CARD.md`: DM Харви–Ледбеттера–Ньюбольда на разности потерь QLIKE (по бумаге-дню, лаг по горизонту), одностороннее «гибрид лучше»; Холм — внутри семейства и окна. "
         "Основное семейство — точные версии (толкования (98), (121), (126)), рекомендованные простые и GJR / LSTM / GRU (КЛ0) — отдельные семейства с отдельным Холмом (m = 9 у каждого). "
         "Новое семейство (Ж-324 п. 5; (131)) — HAR-C h5 и h22 с КЛ1, GRU и LSTM на трёх горизонтах с КЛ из таблицы (а) отчёта (`KAL/KAL_OSN.csv`): восемь гипотез, Холм m = 8 внутри семейства, не вместе с основным; "
         "сравнения с четырьмя основными моделями не изменены. Столбец «p (база лучше)» — справочно (обратное направление теста, без поправки): он показывает, где сильнейшая модель превосходит гибрид.", "", NOTE_OOS, "",
         "## Число значимых сравнений (p Холма < 0,05) по семействам", "", "| Семейство | строк full | значимо на full | строк 2022–2025 | значимо на 2022–2025 |", "|---|---|---|---|---|", *_count(rows), "",
         "## MDE окна 2022–2025 по горизонтам (пары основных семейств и нового, % М17 базы, α = 0,05 односторонне)", "", "| h | пар | MDE(0,5), % | MDE(0,8), % |", "|---|---|---|---|", *_mde_by_h(rows), "",
         f"## Новое семейство: {FAM_NEW}", "",
         "| Окно | h | Семейство | Гипотеза | Канал гибрида | База | М17 гибрида | М17 базы | Δ, % | DM (HLN) | p | p Холма (m = 8) | p бутстрапа с Холмом | m | Статус | " + " | ".join(OOS_COLS) + " |",
         "|" + "---|" * len(ALL_COLS)]
    L += ["| " + " | ".join(str(c).replace("|", "¦") for c in r) + " |" for r in new]
    L += ["", "## Все сравнения (dev, full; семейства R10 и новое)", "", "| " + " | ".join(ALL_COLS) + " |", "|" + "---|" * len(ALL_COLS)]
    L += ["| " + " | ".join(str(c).replace("|", "¦") for c in r) + " |" for r in rows] + [""]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(ALL_COLS)
    w.writerows(rows)
    return "\n".join(L), buf.getvalue()
