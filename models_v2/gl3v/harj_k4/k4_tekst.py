"""HARJ-K4: тексты выходов — VYBOR.md (ход правила; время записи — по `date` Мака) и REZULTAT.md (первой строкой — есть ли клетка в коридоре на всех трёх горизонтах и какая выбрана)."""
from __future__ import annotations

import json
import re
from datetime import datetime

import pandas as pd

from models_v2.gl3v.harj_h1 import metr

from . import k4_spec as S, k4_vybor as V

# Ожидания карточки круга 4 (разд. 3, до счёта; точечные оценки или интервал «a–b»): id → ((h1), (h5), (h22)), вердикт-ожидание. Верно, если факт в пределах ±5 % от оценки (для интервала — от a −5 % до b +5 %);
# правило сверки введено при записи кода, до счёта (отступление 4 в REZULTAT.md).
_N5, _N1 = ((0.49, 0.49), (0.76, 0.76), (0.95, 0.98)), ((0.46, 0.46), (0.74, 0.74), (0.94, 0.97))
EXPECT = {"K4.k5-W2": (((0.485,) * 2, (0.760,) * 2, (0.966,) * 2), "нет: h22 выше"), "K4.k5-W3": (((0.482,) * 2, (0.760,) * 2, (0.951,) * 2), "на границе h22"),
          "K4.k5-W4": (((0.477,) * 2, (0.753,) * 2, (0.944,) * 2), "на границе h22"), "K4.k5-N": (((0.470,) * 2, (0.707,) * 2, (0.842,) * 2), "нет: h22 ниже"),
          **{f"K4.k5-N-W{w}": (_N5, "на границе h22") for w in (2, 3, 4)},
          "K4.k1-W2": (((0.456,) * 2, (0.745,) * 2, (0.957,) * 2), "нет"), "K4.k1-W3": (((0.453,) * 2, (0.745,) * 2, (0.942,) * 2), "на границе h1"),
          "K4.k1-W4": (((0.448,) * 2, (0.738,) * 2, (0.935,) * 2), "нет: h1 ниже"), "K4.k1-N": (((0.442,) * 2, (0.694,) * 2, (0.834,) * 2), "нет"),
          **{f"K4.k1-N-W{w}": (_N1, "на границе") for w in (2, 3, 4)}}
TOL_EXPECT = 0.05
DEVIATIONS = [
    "Тесты и мутанты написал автор кода (отдельного исполнителя нет: агентов запускать запрещено); мутанты — подмена функций в памяти, без правки файлов; роли не разделены.",
    "Таблица dev записана (DEV.csv + DEV.sha256) до первого full, но не закоммичена: коммиты в копии запрещены заданием; порядок защищён sha256 и проверкой `--full`.",
    "Реестр хранит только результат dev (`qlike_dev`); время и значение М17 full каждой пары — в FULL.csv. Две готовые клетки круга 3 в реестр круга 4 не вносились (их пары уже в реестре).",
    "Правило сверки ожиданий карточки (разд. 3: точечные оценки) — «в пределах ±5 % от оценки» — введено при записи кода, до счёта; в карточке его нет. Ожидания «на границе …» не проверяемы по существу и приведены с фактом.",
    "Строки остальных ступеней круга 3 в STUPENI.csv и в картинах (при пустом A) взяты из `K3/STUPENI.csv` с шестью знаками; клетки решётки — в полной точности из рядов.",
    "Движок круга 3 импортирован без обёртки и без правок: сочетание «корень × окно × непересекающиеся» задаётся полями `St` (`nov`, `window`, `form`).",
]


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def time_of(text: str) -> str:
    return re.search(r"Время записи: (\S+)", text).group(1)


def _md(df: pd.DataFrame) -> str:
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)])


def _cells(t: dict, ids: list) -> list:
    return [f"{i} (R={V.r_key(t[i]['dev']):.4f})" if len(t[i]["dev"]) == 3 else f"{i} (R=—)" for i in ids]


def vybor(sel: dict, t16: dict, t_all: dict, time: str) -> str:
    head = f"# Выбор клетки круга 4\n\nВремя записи: {time} (по `date` Мака).\n\n"
    rule = ("Правило карточки круга 4, разд. 4 (и круга 3, 4.1; слова владельца ZHURNAL.md:120): множество — 16 клеток решётки; A — допущена и в коридоре ±5 % цели по М17 full на всех трёх горизонтах; "
            "A не пусто — наименьший R = Σ_h М17 dev / T_h, среди попавших по full никто не ранжируется; A пусто — две картины по всем ступеням кругов 3 и 4. Коридоры: "
            + "; ".join(f"h{h} {lo}–{hi}" for h, (lo, hi) in S.CORRIDOR.items()) + ".\n\n")
    rows = ["| клетка | допущена | " + " | ".join(f"h{h} full (в коридоре)" for h in S.HORIZONS) + " | R(dev) |", "|---|---|" + "---|" * 4]
    for sid, v in t16.items():
        cell = [f"{v['full'][h]:.4f} ({'да' if V.in_corridor(h, v['full'][h]) else 'нет'})" if h in v["full"] else "—" for h in S.HORIZONS]
        rows.append(f"| {sid} | {'да' if v['adm'] else 'нет'} | " + " | ".join(cell) + f" | {V.r_key(v['dev']):.4f} |" if len(v["dev"]) == 3 else f"| {sid} | {'да' if v['adm'] else 'нет'} | " + " | ".join(cell) + " | — |")
    out = head + rule + "\n".join(rows) + "\n\n"
    if sel["single"]:
        return out + f"**A не пусто: {len(sel['A'])} клеток ({'; '.join(_cells(t16, sel['A']))}). Выбрана {sel['single']}** — наименьший R по dev.\n"
    out += "**A пусто: клетки, попавшей в коридор на всех трёх горизонтах, нет.**\n\n### Картина 1 (лучшая для каждого горизонта; все ступени кругов 3 и 4)\n\n"
    for h, v in sel["pic1"].items():
        out += (f"- h{h}: {v['chosen']} (попали: {', '.join(v['A_h'])}; выбор — лучшая по dev среди попавших)\n" if v["chosen"]
                else f"- h{h}: ни одна не попала; ближайшая сверху: {v['above'] or 'нет'}; ближайшая снизу: {v['below'] or 'нет'}\n")
    p2 = sel["pic2"]
    return out + (f"\n### Картина 2 (одна спецификация)\n\nНаибольшее число горизонтов в коридоре: {p2['m']}; кандидаты: {', '.join(p2['B'])}; выбрана {p2['chosen']} (лучшая R по dev); "
                  f"промахивается на горизонтах: {', '.join(f'h{h}' for h in p2['misses']) or '—'}.\n\nКакая картина идёт в диссертацию — решает владелец (класс A).\n")


def grid_md(t16: dict, sel: dict) -> str:
    rows = []
    for sid, v in t16.items():
        r = {"клетка": sid, "источник": "круг 4" if S.is_k4(S.BY_ID[sid]) else "круг 3"}
        for h in S.HORIZONS:
            d, f = v["dev"].get(h), v["full"].get(h)
            r[f"h{h} dev"] = f"{d:.4f}" if d is not None else "—"
            r[f"h{h} full (откл.; коридор)"] = f"{f:.4f} ({100 * (f - S.TARGET[h]) / S.TARGET[h]:+.1f} %; {'да' if V.in_corridor(h, f) else 'нет'})" if f is not None else "—"
        r["R(dev)"] = f"{V.r_key(v['dev']):.4f}" if len(v["dev"]) == 3 else "—"
        r["на всех трёх"] = "да" if sid in sel["A"] else "нет"
        rows.append(r)
    return _md(pd.DataFrame(rows))


def expect_md(t16: dict) -> str:
    rows, hit, tot = [], 0, 0
    for sid, (rng, verdict) in EXPECT.items():
        v, r = t16[sid], {"клетка": sid}
        for h, (lo, hi) in zip(S.HORIZONS, rng):
            if h in v["full"]:
                ok = lo * (1 - TOL_EXPECT) <= v["full"][h] <= hi * (1 + TOL_EXPECT)
                hit, tot, r[f"h{h}"] = hit + ok, tot + 1, f"{v['full'][h]:.4f} vs {lo if lo == hi else f'{lo}–{hi}'}: {'да' if ok else 'нет'}"
            else:
                r[f"h{h}"] = "—"
        allin = v["adm"] and len(v["full"]) == 3 and all(V.in_corridor(h, v["full"][h]) for h in S.HORIZONS)
        r["ожидание вердикта"] = verdict
        r["факт: в коридоре на всех трёх"] = "да" if allin else "нет"
        r["вердикт"] = ("совпал" if not allin else "не совпал") if verdict.startswith("нет") else "не проверяется (нет определённого исхода)"
        rows.append(r)
    return _md(pd.DataFrame(rows)) + f"\n\nЧисловые ожидания карточки попали: {hit} из {tot} посчитанных (±{int(TOL_EXPECT * 100)} % от оценки)."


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
    views = int(full[full["источник"] == "круг 4"]["m17_full"].notna().sum())
    before = json.loads((S.DOCS / "REG_BEFORE.json").read_text(encoding="utf-8"))
    after = json.loads((S.DOCS / "REG_AFTER.json").read_text(encoding="utf-8"))
    d4, f4 = dev[dev["источник"] == "круг 4"], full[full["источник"] == "круг 4"]
    return (f"- Номер попытки: {S.ATTEMPT} (карточка круга 4). Просмотров full в этом круге: {views} (пар с посчитанным М17 full); накопленно по кругам 1–4: {S.PRIOR_VIEWS} + {views} = {S.PRIOR_VIEWS + views}.\n"
            f"- Замен фильтром корневой формы у 14 новых клеток: dev {int(d4['repl'].sum())}, full {int(f4['repl'].sum())}.\n"
            f"- Реестр: записей до регистрации {before['all']}, после регистрации и результатов dev {after['all']}; наших reg/res {after['reg']}/{after['res']}; N программы {before['n_program']} → {after['n_program']}.")


def filter_md(chosen: dict, ser: dict) -> str:
    out = []
    for sid, tags in chosen.items():
        rows = []
        for h in S.HORIZONS:
            fr = ser[(sid, h, "full")]
            by = fr.groupby(fr["date"].dt.year)["repl"].sum()
            rows.append({"h": h, **{y: int(by.get(y, 0)) for y in S.FULL_YEARS}, "всего": int(by.sum())})
        out.append(f"**{sid} ({'; '.join(tags)})**\n\n" + _md(pd.DataFrame(rows)))
    return "\n\n".join(out)


def rezultat(dev: pd.DataFrame, full: pd.DataFrame, sel: dict, chosen: dict, ser: dict, t16: dict) -> str:
    from . import k4_vyhody as O  # noqa: PLC0415

    if sel["single"]:
        first = f"**В коридоре на всех трёх горизонтах — {len(sel['A'])} из 16 клеток; выбрана единая клетка {sel['single']}.**"
    else:
        first = ("**Клетки, попавшей в коридор на всех трёх горизонтах, нет (A пусто).** Выбор по горизонтам: " + "; ".join(f"h{h} — {v['chosen'] or 'нет'}" for h, v in sel["pic1"].items())
                 + f". Картина 2 (одна спецификация): {sel['pic2']['chosen']}, в коридоре на {sel['pic2']['m']} из 3.")
    scan = (S.DOCS / "SKAN.csv").read_text(encoding="utf-8").splitlines()
    days = "; ".join(" ".join(l.split(",")[1:3]) for l in scan if l.startswith("день"))
    tk, tk_md = O.tikery(chosen, ser), ""
    for key, g in tk.groupby("выбор"):
        piv = g.pivot_table(index="бумага", columns=["id", "h"], values="QLIKE_full")
        tk_md += f"\n**{key}**\n\n" + _md(piv.reset_index().set_axis(["бумага"] + [f"{a} h{b}" for a, b in piv.columns], axis=1)) + "\n"
    gd, cols = O.goda(chosen, ser), ["выбор", "id", "h", "М17_года_по_бумагам", "пул_года_таблица_3_2", "цель_2019"]
    gtot = gd[gd["год"] == "итог"][cols].rename(columns={"М17_года_по_бумагам": "М17 full", "пул_года_таблица_3_2": "D1 full", "цель_2019": "среднее девяти годовых"})
    inA = "; ".join(_cells(t16, sel["A"])) or "нет"
    return "\n".join([
        first, "", "# HAR-J по каждому тикеру, круг 4 (корневая форма × окно × компоненты × скачки) — результат", "", f"Статус: {O.STATUS}.", "",
        f"Скан дефектов (первая строка отчёта): дней с дефектом {len(days.split(';')) if days else 0}: {days}; пятискачковые клетки исключают 24 пары на горизонт, односкачковые — 23 (SKAN.csv; список — DEFEKT/PARY_5SKACHKOV.csv).", "",
        f"Клеток в A (допущена и в коридоре на всех трёх): {len(sel['A'])} из 16: {inA}.", "",
        "## 16 клеток решётки (М17: dev / full; отклонение full от цели; в коридоре)", "", grid_md(t16, sel), "", "Остальные ступени круга 3 — строками «круг 3» в STUPENI.csv.", "",
        "## Тикеры выбранной (QLIKE full)", tk_md, "## Годы выбранной: 2019 против целей 0,297 / 0,413 / 0,456 и итоги", "",
        _md(gd[gd["год"] == 2019][cols]), "", "Итоги по годам (два усреднения: по бумагам и пул года) — GODA.csv.", "", _md(gtot), "",
        "## Замены фильтром у выбранной по годам (full)", "", filter_md(chosen, ser), "", "## Ожидания карточки (разд. 3)", "", expect_md(t16), "",
        "## Контроль воспроизведения K3.S3k и K3.S3k1 (до 1e-9)", "", control_md(), "", "## Счётчики", "", counters(dev, full), "", "## Отступления", "", "\n".join(f"- {d}" for d in DEVIATIONS), ""])
