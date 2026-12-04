"""HARJ-K3: тексты выходов — VYBOR.md (ход правила 4.1; время записи — по `date` Мака) и REZULTAT.md (первой строкой — есть ли ступень в коридоре на всех трёх горизонтах и какая выбрана)."""
from __future__ import annotations

import json
import re
from datetime import datetime

import pandas as pd

from models_v2.gl3v.harj_h1 import metr
from models_v2.gl3v.harj_k2 import spec as S2

from . import k3_reg as reg, k3_spec as S, k3_vybor as V

# Ожидания карточки (разд. 4, до счёта; оценка): (нижняя, верхняя) М17 full; L1 при h = 1 — «= S1».
EXPECT = {"S1": [(0.41, 0.44), (0.76, 0.81), (0.90, 0.96)], "S2": [(0.41, 0.44), (0.75, 0.80), (0.89, 0.95)], "S3k": [(0.43, 0.50), (0.66, 0.74), (0.81, 0.90)],
          "S3u": [(0.45, 0.70), (0.68, 0.90), (0.85, 1.15)], "S3k1": [(0.42, 0.49), (0.66, 0.72), (0.80, 0.90)], "S3u1": [(0.44, 0.68), (0.68, 0.87), (0.85, 1.10)],
          "S4-2": [(0.45, 0.47), (0.85, 0.90), (1.03, 1.10)], "S4-3": [(0.44, 0.45), (0.82, 0.85), (0.99, 1.03)], "S4-4": [(0.43, 0.44), (0.79, 0.82), (0.95, 0.98)],
          "S5": [(0.42, 0.44), (0.77, 0.80), (0.92, 0.95)], "L1": [None, (0.66, 0.76), (0.75, 0.88)], "L2": [(0.43, 0.45), (0.79, 0.82), (0.95, 0.99)], "L3": [(0.42, 0.44), (0.76, 0.81), (0.91, 0.96)]}
REFS = "T1-FULL-FINAL сырой (пул с `fe`, пять скачков, без КЛ): full 0,4204 / 0,7621 / 0,9137; точные версии (`T1c10.E1` + КЛ1): 0,3737 / 0,6334 / —; N1 h22: —/—/0,8953 (все — карточка круга 3, разд. 4, из `FIX_h*.json`, не пересчитаны)"
DEVIATIONS = [
    "Тесты и мутанты написал автор кода (отдельного исполнителя нет: агентов запускать запрещено); мутанты — подмена функций в памяти, без правки файлов; роли не разделены.",
    "Таблица dev записана (DEV.csv + DEV.sha256) до первого full, но не закоммичена: коммиты в копии запрещены заданием; порядок защищён sha256 и проверкой `--full`.",
    "Реестр хранит только результат dev (`qlike_dev`); время и значение М17 full каждой пары — в FULL.csv.",
    "До регистрации отлажен контроль воспроизведения (режим «пул» на готовых рядах круга 2, не ступень и не пара); чисел круга 3 до регистрации не считалось.",
    "Цель L1 (средняя RV [t+1, t+h]) обучается на yc{h}; оценка — по RV дня t + h (как задано карточкой).",
]


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def time_of(text: str) -> str:
    return re.search(r"Время записи: (\S+)", text).group(1)


def vybor(sel: dict, t: dict, time: str) -> str:
    head = f"# Выбор ступени круга 3\n\nВремя записи: {time} (по `date` Мака).\n\n"
    rule = ("Правило карточки 4.1 (слова владельца ZHURNAL.md:120): ступень, попавшая в коридор ±5 % цели по М17 full на всех трёх горизонтах в одной спецификации; несколько — лучшая по dev, "
            "ключ R(s) = Σ_h М17 dev / T_h; нет такой — лучшая по dev для каждого горизонта отдельно (картина 1) и ступень с наибольшим числом горизонтов в коридоре (картина 2). "
            "Коридоры: " + "; ".join(f"h{h} {lo}–{hi}" for h, (lo, hi) in S.CORRIDOR.items()) + ".\n\n")
    rows = ["| ступень | допущена | " + " | ".join(f"h{h} full (в коридоре)" for h in S.HORIZONS) + " | R(dev) |", "|---|---|" + "---|" * 4]
    for sid, v in t.items():
        cell = [f"{v['full'][h]:.4f} ({'да' if V.in_corridor(h, v['full'][h]) else 'нет'})" if h in v["full"] else "—" for h in S.HORIZONS]
        rows.append(f"| {sid} | {'да' if v['adm'] else 'нет'} | " + " | ".join(cell) + f" | {V.r_key(v['dev']):.4f} |" if len(v["dev"]) == 3 else f"| {sid} | {'да' if v['adm'] else 'нет'} | " + " | ".join(cell) + " | — |")
    out = head + rule + "\n".join(rows) + "\n\n"
    if sel["single"]:
        return out + f"**Выбрана единая ступень {sel['single']}** (в коридоре на всех трёх: {', '.join(sel['A'])}; выбор — лучшая R по dev).\n"
    out += "**Ступени, попавшей в коридор на всех трёх горизонтах, нет.**\n\n### Картина 1 (лучшая для каждого горизонта)\n\n"
    for h, v in sel["pic1"].items():
        if v["chosen"]:
            out += f"- h{h}: {v['chosen']} (попали: {', '.join(v['A_h'])}; выбор — лучшая по dev среди попавших)\n"
        else:
            out += f"- h{h}: ни одна не попала; ближайшая сверху: {v['above'] or 'нет'}; ближайшая снизу: {v['below'] or 'нет'}\n"
    p2 = sel["pic2"]
    return out + f"\n### Картина 2 (одна спецификация)\n\nНаибольшее число горизонтов в коридоре: {p2['m']}; кандидаты: {', '.join(p2['B'])}; выбрана {p2['chosen']} (лучшая R по dev); промахивается на горизонтах: {', '.join(f'h{h}' for h in p2['misses']) or '—'}.\n\nКакая картина идёт в диссертацию — решает владелец (класс A).\n"


def expect_hit(sid: str, h: int, q: float, s1_h1: float | None) -> str:
    e = EXPECT[sid][S.HORIZONS.index(h)]
    if e is None:
        return "да" if s1_h1 is not None and abs(q - s1_h1) < 1e-12 else "нет"
    return "да" if e[0] <= q <= e[1] else "нет"


def _md(df: pd.DataFrame) -> str:
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)])


def steps_md(dev: pd.DataFrame, full: pd.DataFrame, sel: dict) -> str:
    rows = []
    for s in S.STEPS:
        d = dev[dev["id"] == s.id].set_index("h")
        f = full[full["id"] == s.id].set_index("h") if s.cand else None
        r = {"ступень": s.n}
        for h in S.HORIZONS:
            qd = f"{d.loc[h, 'm17_dev']:.4f}" if h in d.index and d.loc[h, "adm"] else "—"
            ok = f is not None and h in f.index and f.loc[h, "adm"]
            qf = f"{f.loc[h, 'm17_full']:.4f} ({100 * (f.loc[h, 'm17_full'] - S.TARGET[h]) / S.TARGET[h]:+.1f} %; {'да' if V.in_corridor(h, f.loc[h, 'm17_full']) else 'нет'})" if ok else "—"
            r[f"h{h} dev"], r[f"h{h} full (откл.; коридор)"] = qd, qf
        r["на всех трёх"] = ("да" if s.id in sel["A"] else "нет") if s.cand else "—"
        rows.append(r)
    return _md(pd.DataFrame(rows))


def expect_md(full: pd.DataFrame) -> str:
    s1 = full[(full["id"] == "K3.S1") & (full["h"] == 1)]
    s1h1 = float(s1["m17_full"].iloc[0]) if len(s1) and s1["adm"].iloc[0] else None
    rows, hit, tot = [], 0, 0
    for sid in EXPECT:
        r = {"ступень": sid}
        for h in S.HORIZONS:
            f = full[(full["id"] == f"K3.{sid}") & (full["h"] == h)]
            if len(f) and f["adm"].iloc[0]:
                v = expect_hit(sid, h, float(f["m17_full"].iloc[0]), s1h1)
                hit, tot, r[f"h{h}"] = hit + (v == "да"), tot + 1, v
            else:
                r[f"h{h}"] = "—"
        rows.append(r)
    return _md(pd.DataFrame(rows)) + f"\n\nПопали в ожидание карточки: {hit} из {tot} посчитанных пар."


def refs_md() -> str:
    out = []
    for h in (1, 5):
        out.append(f"- пул круга 2, h{h} (1а / 1б / 1в, ряды `LS2.*`): " + " / ".join(f"{metr.m17_of(pd.read_parquet(S2.series_path(h, n, 'full')).assign(date=lambda d: pd.to_datetime(d['date'])), 'full'):.4f}" for n in ("1a", "1b", "1v")))
    return "\n".join(out) + "\n- " + REFS


def counters(full: pd.DataFrame, dev: pd.DataFrame) -> str:
    views = int(full["m17_full"].notna().sum())
    prior = sum(S.PRIOR_VIEWS.values())
    before = json.loads((S.DOCS / "REG_BEFORE.json").read_text(encoding="utf-8"))
    after = json.loads((S.DOCS / "REG_AFTER.json").read_text(encoding="utf-8"))
    return (f"- Номер попытки: {S.ATTEMPT} (карточка круга 3). Просмотров full в этом круге: {views} (пар с посчитанным М17 full); накопленно по кругам: {prior} (круг 1 — 8 + 8, круг 2 — 14) + {views} = {prior + views}.\n"
            f"- Замен фильтром S3*: dev {int(dev['repl'].sum())}, full {int(full['repl'].sum())}.\n"
            f"- Реестр: записей до регистрации {before['all']}, после регистрации и результатов dev {after['all']}; наших reg/res {after['reg']}/{after['res']}; N программы {before['n_program']} → {after['n_program']}.")


def rezultat(dev: pd.DataFrame, full: pd.DataFrame, sel: dict, chosen: dict, ser: dict, stupeni_csv: str) -> str:
    from . import k3_vyhody as O  # noqa: PLC0415

    first = (f"**В коридоре на всех трёх горизонтах — {', '.join(sel['A'])}; выбрана единая ступень {sel['single']}.**" if sel["single"]
             else "**Единой ступени, попавшей в коридор на всех трёх горизонтах, нет.** Выбор по горизонтам: " + "; ".join(f"h{h} — {v['chosen'] or 'нет'}" for h, v in sel["pic1"].items())
             + f". Картина 2 (одна спецификация): {sel['pic2']['chosen']}, в коридоре на {sel['pic2']['m']} из 3.")
    scan = (S.DOCS / "SKAN.csv").read_text(encoding="utf-8").splitlines()
    days = "; ".join(" ".join(l.split(",")[1:3]) for l in scan if l.startswith("день"))
    tk = O.tikery(chosen, ser)
    tk_md = ""
    for key, g in tk.groupby("выбор"):
        piv = g.pivot_table(index="бумага", columns=["ступень", "h"], values="QLIKE_full")
        tk_md += f"\n**{key}**\n\n" + _md(piv.reset_index().set_axis(["бумага"] + [f"{a} h{b}" for a, b in piv.columns], axis=1)) + "\n"
    gd = O.goda(chosen, ser)
    g19 = gd[gd["год"] == 2019][["выбор", "ступень", "h", "М17_года_по_бумагам", "пул_года_таблица_3_2", "цель_2019"]]
    gtot = gd[gd["год"] == "итог"][["выбор", "ступень", "h", "М17_года_по_бумагам", "пул_года_таблица_3_2", "цель_2019"]].rename(columns={"М17_года_по_бумагам": "М17 full", "пул_года_таблица_3_2": "D1 full", "цель_2019": "среднее девяти годовых"})
    return "\n".join([
        first, "", "# HAR-J по каждому тикеру, круг 3 — результат", "",
        f"Статус: {O.STATUS}.", "", f"Скан дефектов (первая строка отчёта): дней с дефектом {len(days.split(';')) if days else 0}: {days}; у пятискачковых ступеней исключается 24 пары на горизонт, у односкачковых и K0 — 23, у L1 — h + 23 (SKAN.csv).", "",
        "## Ступени (М17: dev / full; отклонение full от цели; в коридоре)", "", steps_md(dev, full, sel), "", "## Тикеры выбранной (QLIKE full)", tk_md,
        "## 2019 год и целевые 0,297 / 0,413 / 0,456", "", _md(g19), "", "Итоги по годам (два усреднения) — GODA.csv.", "", _md(gtot), "",
        "## Справочные строки (не пересчитаны)", "", refs_md(), "", "## Ожидания карточки (разд. 4; попал ли М17 full в названный интервал)", "", expect_md(full), "",
        "## Счётчики", "", counters(full, dev), "", "## Отступления", "", "\n".join(f"- {d}" for d in DEVIATIONS), ""])
