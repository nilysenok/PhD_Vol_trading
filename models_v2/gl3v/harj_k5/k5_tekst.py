"""HARJ-K5: тексты выходов — VYBOR.md (ход правила; время записи — по `date` Мака) и REZULTAT.md (первой строкой — есть ли клетка в коридоре на всех трёх горизонтах и какая выбрана). Ожидания читаются из
таблицы раздела 3 карточки `LESTNICA_KRUG5.md` (а не из констант кода)."""
from __future__ import annotations

import io
import json
import re
from datetime import datetime

import pandas as pd

from models_v2.gl3v.harj_k4 import k4_tekst as T4

from . import k5_spec as S, k5_vybor as V

EXP_ROW = re.compile(r"^\| (k[15]-W[567]) \| (\d,\d+) \| (\d,\d+) \| (\d,\d+) \|$")
TOL_EXPECT, TOL_N = 0.05, 0.01
DEVIATIONS = [
    "Тесты и мутанты написал автор кода (отдельного исполнителя нет: агентов запускать запрещено); мутанты — подмена функций в памяти, без правки файлов; роли не разделены.",
    "Таблица dev записана (DEV.csv + DEV.sha256) до первого full, но не закоммичена: коммиты в копии запрещены заданием; порядок защищён sha256 и проверкой `--full`.",
    "Реестр хранит только результат dev (`qlike_dev`); время и значение М17 full каждой пары — в FULL.csv. Прежние 16 клеток в реестр круга 5 не вносились (их пары уже в реестре).",
    "Правило сверки ожиданий — «в пределах ±5 % от оценки» (непересекающиеся клетки — ±0,01 по карточке) — введено при записи кода, до счёта; в карточке его для пересекающихся клеток нет. Как и в круге 4.",
    "Числа 16 прежних клеток взяты из `K4/DEV.csv` и `K4/FULL.csv` (полная точность), а не из `K4/STUPENI.csv` (те же числа, шесть знаков); остальные ступени круга 3 — из `K4/STUPENI.csv`.",
    "Равенство R определяется по 12 знакам (`R_DIGITS`): у окон 6 и 7 лет dev тождествен расширяющемуся, и шум округления не должен решать порядок предпочтений.",
    "Движок круга 3 импортирован без обёртки и без правок: сочетание «корень × окно × непересекающиеся» задаётся полями `St`.",
]


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def time_of(text: str) -> str:
    return re.search(r"Время записи: (\S+)", text).group(1)


def _md(df: pd.DataFrame) -> str:
    return T4._md(df)  # noqa: SLF001


def _cells(t: dict, ids: list) -> list:
    return [f"{i} (R={V.r_key(t[i]['dev']):.4f})" if len(t[i]["dev"]) == 3 else f"{i} (R=—)" for i in ids]


def expectations() -> dict:
    """{id: (оценки h1, h5, h22, допуск, вид)} из таблицы раздела 3 карточки; непересекающиеся клетки — оценки пересекающихся ± 0,01."""
    est = {}
    for line in S.CARD.read_text(encoding="utf-8").splitlines():
        m = EXP_ROW.match(line)
        if m:
            est[f"K5.{m.group(1)}"] = tuple(float(m.group(i).replace(",", ".")) for i in (2, 3, 4))
    out = {k: (v, TOL_EXPECT, "±5 %") for k, v in est.items()}
    for k, v in est.items():
        out[k.replace("-W", "-N-W")] = (v, TOL_N, "±0,01")
    return out


def vybor(sel: dict, t28: dict, t_all: dict, time: str) -> str:
    head = f"# Выбор клетки круга 5\n\nВремя записи: {time} (по `date` Мака).\n\n"
    rule = ("Правило карточки круга 5, разд. 4 (круга 3, 4.1; слова владельца ZHURNAL.md:120): множество — 28 клеток корневой решётки кругов 3–5; A — допущена и в коридоре ±5 % цели по М17 full на всех трёх "
            "горизонтах; A не пусто — наименьший R = Σ_h М17 dev / T_h; равенство R — меньше параметров на тикер, затем более длинное окно, затем пересекающиеся окна компонент; среди попавших по full никто не "
            "ранжируется; A пусто — две картины по всем ступеням кругов 3–5. Коридоры: " + "; ".join(f"h{h} {lo}–{hi}" for h, (lo, hi) in S.CORRIDOR.items()) + ".\n\n")
    rows = ["| клетка | допущена | " + " | ".join(f"h{h} full (в коридоре)" for h in S.HORIZONS) + " | R(dev) |", "|---|---|" + "---|" * 4]
    for sid, v in t28.items():
        cell = [f"{v['full'][h]:.4f} ({'да' if V.in_corridor(h, v['full'][h]) else 'нет'})" if h in v["full"] else "—" for h in S.HORIZONS]
        r = f"{V.r_key(v['dev']):.4f}" if len(v["dev"]) == 3 else "—"
        rows.append(f"| {sid} | {'да' if v['adm'] else 'нет'} | " + " | ".join(cell) + f" | {r} |")
    out = head + rule + "\n".join(rows) + "\n\n"
    if sel["single"]:
        return out + f"**A не пусто: {len(sel['A'])} клеток ({'; '.join(_cells(t28, sel['A']))}). Выбрана {sel['single']}** — наименьший R по dev (при равенстве — порядок предпочтений карточки).\n"
    out += "**A пусто: клетки, попавшей в коридор на всех трёх горизонтах, нет.**\n\n### Картина 1 (лучшая для каждого горизонта; все ступени кругов 3–5)\n\n"
    for h, v in sel["pic1"].items():
        out += (f"- h{h}: {v['chosen']} (попали: {', '.join(v['A_h'])}; выбор — лучшая по dev среди попавших)\n" if v["chosen"]
                else f"- h{h}: ни одна не попала; ближайшая сверху: {v['above'] or 'нет'}; ближайшая снизу: {v['below'] or 'нет'}\n")
    p2 = sel["pic2"]
    return out + (f"\n### Картина 2 (одна спецификация)\n\nНаибольшее число горизонтов в коридоре: {p2['m']}; кандидаты: {', '.join(p2['B'])}; выбрана {p2['chosen']} (лучшая R по dev); "
                  f"промахивается на горизонтах: {', '.join(f'h{h}' for h in p2['misses']) or '—'}.\n\nКакая картина идёт в диссертацию — решает владелец (класс A).\n")


def grid_md(t28: dict, sel: dict, ids: list) -> str:
    rows = []
    for sid in ids:
        v, r = t28[sid], {"клетка": sid}
        for h in S.HORIZONS:
            d, f = v["dev"].get(h), v["full"].get(h)
            r[f"h{h} dev"] = f"{d:.4f}" if d is not None else "—"
            r[f"h{h} full (откл.; коридор)"] = f"{f:.4f} ({100 * (f - S.TARGET[h]) / S.TARGET[h]:+.1f} %; {'да' if V.in_corridor(h, f) else 'нет'})" if f is not None else "—"
        r["R(dev)"] = f"{V.r_key(v['dev']):.4f}" if len(v["dev"]) == 3 else "—"
        r["на всех трёх"] = "да" if sid in sel["A"] else "нет"
        rows.append(r)
    return _md(pd.DataFrame(rows))


def expect_md(t28: dict, sel: dict) -> str:
    rows, hit, tot = [], 0, 0
    for sid, (est, tol, kind) in expectations().items():
        v, r = t28[sid], {"клетка": sid}
        for h, e in zip(S.HORIZONS, est):
            if h in v["full"]:
                ok = abs(v["full"][h] - e) <= (tol if kind == "±0,01" else tol * e)
                hit, tot, r[f"h{h}"] = hit + ok, tot + 1, f"{v['full'][h]:.4f} vs {e:g} ({kind}): {'да' if ok else 'нет'}"
            else:
                r[f"h{h}"] = "—"
        rows.append(r)
    short = [i for i in sel["A"] if S.BY_ID[i].window in (5, 6)]
    seven = [i for i in sel["A"] if S.BY_ID[i].window == 7]
    verdict = (f"Ожидание карточки «в коридор на всех трёх попадут клетки с окном 5 или 6 лет»: в A клеток с окном 5–6 лет — {len(short)} ({', '.join(short) or '—'}); с окном 7 лет — {len(seven)} "
               f"({', '.join(seven) or '—'}).")
    return _md(pd.DataFrame(rows)) + f"\n\nЧисловые оценки карточки попали: {hit} из {tot} посчитанных.\n\n{verdict}"


def control_md() -> str:
    out = []
    for name in ("KONTROL.json", "KONTROL_FULL.json"):
        p = S.DOCS / name
        if p.exists():
            c = json.loads(p.read_text(encoding="utf-8"))
            vals = [v for x in c.values() for v in x.values()]
            out.append(f"- {name}: сравнений {len(vals)}, все ok: {all(v['ok'] for v in vals)}, наибольшее относительное расхождение f: {max(v['max_rel_f'] for v in vals):.3g}")
    return "\n".join(out)


def counters(dev: pd.DataFrame, full: pd.DataFrame) -> str:
    views = int(full[full["источник"] == "круг 5"]["m17_full"].notna().sum())
    before = json.loads((S.DOCS / "REG_BEFORE.json").read_text(encoding="utf-8"))
    after = json.loads((S.DOCS / "REG_AFTER.json").read_text(encoding="utf-8"))
    return (f"- Номер попытки: {S.ATTEMPT} (карточка круга 5). Просмотров full в этом круге: {views} (пар с посчитанным М17 full); накопленно по кругам 1–5: {S.PRIOR_VIEWS} + {views} = {S.PRIOR_VIEWS + views}.\n"
            f"- Замен фильтром корневой формы у 12 новых клеток: dev {int(dev['repl'].sum())}, full {int(full['repl'].sum())}.\n"
            f"- Реестр: записей до регистрации {before['all']}, после регистрации и результатов dev {after['all']}; наших reg/res {after['reg']}/{after['res']}; N программы {before['n_program']} → {after['n_program']}.")


def filter_md(filtr_csv: str) -> str:
    f = pd.read_csv(io.StringIO(filtr_csv), comment="#")
    f = f[f["год"] == "итог"].drop(columns=["год"])
    for c in ("М17_full_с_фильтром", "М17_full_без_замен_ŷ>0", "разность"):
        f[c] = f[c].round(4)
    return _md(f)


def rezultat(dev: pd.DataFrame, full: pd.DataFrame, sel: dict, chosen: dict, ser: dict, t28: dict, filtr_csv: str) -> str:
    from . import k5_vyhody as O  # noqa: PLC0415

    if sel["single"]:
        first = f"**В коридоре на всех трёх горизонтах — {len(sel['A'])} из 28 клеток; выбрана единая клетка {sel['single']}.**"
    else:
        first = ("**Клетки, попавшей в коридор на всех трёх горизонтах, нет (A пусто).** Выбор по горизонтам: " + "; ".join(f"h{h} — {v['chosen'] or 'нет'}" for h, v in sel["pic1"].items())
                 + f". Картина 2 (одна спецификация): {sel['pic2']['chosen']}, в коридоре на {sel['pic2']['m']} из 3.")
    scan = (S.DOCS / "SKAN.csv").read_text(encoding="utf-8").splitlines()
    days = "; ".join(" ".join(l.split(",")[1:3]) for l in scan if l.startswith("день"))
    tk, tk_md = O.tikery(chosen, ser), ""
    for key, g in tk.groupby("выбор"):
        piv = g.pivot_table(index="бумага", columns=["id", "h"], values=["QLIKE_full", "QLIKE_dev"])
        piv = piv["QLIKE_full"]
        tk_md += f"\n**{key}** (QLIKE full; dev — TIKERY.csv)\n\n" + _md(piv.reset_index().set_axis(["бумага"] + [f"{a} h{b}" for a, b in piv.columns], axis=1)) + "\n"
    gd, cols = O.goda(chosen, ser), ["выбор", "id", "h", "М17_года_по_бумагам", "пул_года_таблица_3_2", "цель_2019"]
    gtot = gd[gd["год"] == "итог"][cols].rename(columns={"М17_года_по_бумагам": "М17 full", "пул_года_таблица_3_2": "D1 full", "цель_2019": "среднее девяти годовых"})
    inA = "; ".join(_cells(t28, sel["A"])) or "нет"
    new_ids = [s.id for s in S.NEW]
    return "\n".join([
        first, "", "# HAR-J по каждому тикеру, круг 5 (корневая форма, окно оценки 5, 6, 7 лет) — результат", "", f"Статус: {O.STATUS}.", "",
        f"Скан дефектов (первая строка отчёта): дней с дефектом {len(days.split(';')) if days else 0}: {days}; пятискачковые клетки исключают 24 пары на горизонт, односкачковые — 23 (SKAN.csv).", "",
        f"Клеток в A (допущена и в коридоре на всех трёх; из 28): {len(sel['A'])}: {inA}.", "",
        "## 12 новых клеток (М17: dev / full; отклонение full от цели; в коридоре)", "", grid_md(t28, sel, new_ids), "", "Все 28 клеток и остальные ступени круга 3 — STUPENI.csv.", "",
        "## Тикеры выбранной (QLIKE full)", tk_md, "## Годы выбранной: 2019 против целей 0,297 / 0,413 / 0,456 и итоги", "",
        _md(gd[gd["год"] == 2019][cols]), "", "Итоги по годам (два усреднения: по бумагам и пул года) — GODA.csv.", "", _md(gtot), "",
        "## Замены фильтром и М17 full без замен там, где ŷ > 0 (выбранная и клетки из A; FILTR.csv)", "", filter_md(filtr_csv), "",
        "## Ожидания карточки (разд. 3)", "", expect_md(t28, sel), "",
        "## Контроль воспроизведения рядов окна 4 года круга 4 (до 1e-9)", "", control_md(), "", "## Счётчики", "", counters(dev, full), "", "## Отступления", "", "\n".join(f"- {d}" for d in DEVIATIONS), ""])
