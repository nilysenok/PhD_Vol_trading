"""T1: отчёт C1_DEV.md строится из таблиц и рядов (числа не вписываются руками). python3 -m models_v2.gl3v.t1.report"""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t1 import cycle, engine, spec

DOCS = cycle.DOCS
H3 = (1, 5, 22)
YEARS = list(range(2017, 2022))
FULL_CLOSED = {"T1-C1-K0F", "T1-FULL-K0", "T1-FULL-FINAL", "T1-FULL-K3c"}  # full цикла 1, закрытые 26.11 (3 горизонта × 4 id = 12 пар)


def frame(id: str, h: int) -> pd.DataFrame:
    return engine.for_eval(pd.read_parquet(engine.OUT / f"T1-C1-{id}_h{h}.parquet"))


def md(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.get(c, lambda x: x if isinstance(x, str) else f"{x:.4g}")(r[c]) if pd.notna(r[c]) else "—" for c in cols) + " |")
    return "\n".join(out)


def stage_summary() -> pd.DataFrame:
    t = pd.read_csv(DOCS / "phaseA_stages.csv")
    t["D1_A"] = t["Qa"]
    return t[["h", "stage", "variant", "base", "Qb", "Qa", "delta", "better_years", "worst_pct", "ticker_better", "p1", "p_holm",
              "accepted"]]


def years_table() -> pd.DataFrame:
    rows = []
    for h in H3:
        ids = {"K0": "K0", "K1": "K1", "FINAL": None}
        on = json.loads(pd.read_csv(DOCS / "phaseB_chain.csv").query("h==@h and stage=='FINAL'")["variant"].iloc[0])
        ids["FINAL"] = "SH-" + "+".join(on.values())
        fr = {k: frame(v, h) for k, v in ids.items()}
        L = evalq.align(fr)
        by = evalq.by_year(L, list(ids))
        for k in ids:
            rows.append({"h": h, "series": k, **{str(y): by.loc[y, k] for y in YEARS}, "D1": evalq.d1(L, [k]).iloc[0],
                         "D2": evalq.d2(L, [k]).iloc[0]})
    return pd.DataFrame(rows)


def build() -> str:
    t = pd.read_csv(DOCS / "phaseA_stages.csv")
    chain = pd.read_csv(DOCS / "phaseB_chain.csv")
    sh = pd.read_csv(DOCS / "phaseC_shapley.csv")
    perm = pd.read_csv(DOCS / "controls_perm.csv")
    sft = pd.read_csv(DOCS / "controls_shift_d1.csv")
    k6c = pd.read_csv(DOCS / "K6c_gate.csv")
    yt = years_table()
    chosen = json.loads((DOCS / "phaseA_chosen.json").read_text())
    # закрытый цикл 1: строки цикла 2 и будущие full-пересчёты в отчёт не входят (№ 178 / 215): dev цикла 1 + 12 пар full на момент закрытия
    n_t1 = len({(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "reg" and r["team"] == "T1" and str(r["cycle"]) == "1"
                and (r["scope"] == "dev" or r["id"] in FULL_CLOSED)})
    f4 = lambda x: f"{x:.4f}"
    f2 = lambda x: f"{x:+.2f}"
    s = ["# C1_DEV — T1-D, HAR-J, цикл 1, scope dev (2017–2021), шкала О", "",
         "Статус: **разработка, до теста и независимой проверки; scope dev; период 2022+ не читался** (кроме ворот К0F, режим diss, "
         "опубликованные числа). Карточка `C1_CARD.md` sha256 68471010…c281 (проверено до начала). Таблица ниже сгенерирована "
         "`python3 -m models_v2.gl3v.t1.report` из `phaseA_stages.csv`, `phaseB_chain.csv`, `phaseC_*.csv`, `controls_*.csv`.", "",
         "## 1. Числа по ступеням (D1 dev, Δ = (1 − Q_A/Q_B)·100 %, положительное — лучше)", ""]
    for h in H3:
        s += [f"### h = {h}", "", md(stage_summary().query("h==@h").drop(columns="h"),
                                    {"Qb": f4, "Qa": f4, "delta": f2, "worst_pct": f2, "p1": f4, "p_holm": f4}), ""]
    s += ["Примечание: K1 принята безусловно [В]; К2 — по правилу «исключается, если хуже на ≥0,5 % и обратный DM p ≤ 0,10». "
          "Базис К4-Q/M — К2 (↺ карточки). p — односторонний DM (NW, дневной ряд, лаг max(h−1,1)); p_holm — по числу вариантов ступени.", "",
          "## 2. Выбор по правилу разд. 4 (K_i*)", "", md(pd.DataFrame(chosen).T.reset_index().rename(columns={"index": "h"})), "",
          "**К3 не принята ни на одном h** — не из-за размера эффекта (Δ положительна у всех вариантов), а по условию 6: контроль C-К3a "
          "(константа F = 1,25) воспроизводит ≥ 50 % эффекта (столбец «ctrl_delta» в `phaseA_stages.csv`); при h = 22 дополнительно "
          "не проходят условие 2 (худший год хуже порога 5 %; p Холма > 0,05) и условие 4 (p Холма > 0,10). Это буквальное применение карточки; решение о включении "
          "поправки вопреки правилу — за дирижёром (ниже, «Решения»).", "",
          "## 3. Цепочка (фаза Б) и по годам", "", md(chain.drop(columns=["chain"], errors="ignore"),
                                                        {"delta_vs_prev": f2, "worst_pct": f2, "p1": f4}), "",
          md(yt, {**{str(y): f4 for y in YEARS}, "D1": f4, "D2": f4}), "",
          "## 4. Разложение вклада (изм D1 против К0, %; отрицательное — лучше)", "",
          md(sh, {"single_vs_K0": f2, "shapley": f2, "leave_one_out": f2, "final_vs_K0": f2}), "",
          "Σ вкладов Шепли = изм FINAL (проверка `check --shapley`, G7). Порядок ступеней объявлен; вклады Шепли — диагностика.", "",
          "## 5. Контроли", "", "Перестановки меток бумаг (1000, seed 20261126), D1:", "", md(perm, {"d1_obs": f4, "d1_perm_mean": f4,
                                                                                               "p_perm": f4, "delta_perm_vs_k0": f2}), "",
          "Проверка сдвига Д1 (корреляция ln входа с ln RV_{t+h} при сдвигах −2…+1; блок, если вход в t свежее RV_t больше чем на 0,01):",
          "", md(sft), "",
          "## 6. К6c — ABANDON", "", "Условие запуска (воспроизведение дневного RV панели из M10 с отн. ошибкой ≤ 1e-9 на всех днях) "
          "не выполнено ни по одной бумаге:", "", md(k6c), "",
          f"## 7. Реестр и N\n\nПар (id, h) команды T1, цикл 1, в `REESTR.csv`: {n_t1} (карточка: верхняя оценка ≤ 360). "
          "N всей программы здесь не приводится: он растёт от записей других команд (`mutations.md` № 178, 212 б); "
         "его даёт `reestr.n_program()` на момент чтения.", ""]
    return "\n".join(s) + "\n" + TAIL


TAIL = """## 8. Решения, отступления, предложения (текст без чисел; числа — в таблицах выше)

**Отступления (до выводов):**
- ↺ К0 dev: режим `diss` (год даты < Y−1) на матрице с заполнением медианой (`fill='median'`, L0 §7) — иначе не воспроизводятся
  ворота; карточка говорит «nan_to_num». Для К1 и далее признаки К1 пересчитаны из RV без заполнения; строки с неполными окнами
  (первые 4/21 строк бумаги, 2014) исключены из обучения К1+, в тесте их нет (assert).
- ↺ К3: пул остатков — реализованные прогнозы прошлых шагов, warm-up 2016 (карточка 3.2); результаты не равны A2.
- ↺ К4-EW: возраст в годах = дни/365,25 от T_end; вес 2^(−возраст/hl).
- ↺ Плато (условие 5): «соседний вариант» — любой из двух соседей по оси; достаточно одного.
- ↺ Контроль К5 (условие 6): эффект контроля = Δ среднего D1 по перестановкам меток бумаг против К0; К3 — C-К3a; К6 — C-К6b;
  К4-R — «устаревшее окно» на общих датах (шаги, где окно ещё не покрыто данными с 06.2014, пропущены).
- ↺ Проверка Д1: решение по h = 1 (у h = 5, 22 утечка на сутки менее заметна); порог 0,01.
- К6c — ABANDON по условию карточки (K6c_gate.csv). К4-RQ/RM не считались (окно не принято). Фаза Г (full) не запускалась — дирижёр.
- Реестр: `code_sha` в строке — на момент регистрации; код добавлялся по ходу (проверки, отчёт, перестановки), ряды пересчитаны.

**Что требует решения дирижёра/владельца:**
1. К3 буквально не принята (условие 6, константный F). Если считать «поправку уровня» самостоятельным улучшением — нужна строка ↺
   и пересчёт цепочки с К3c; вне перечня не считалось.
2. К5c (сжатие по коэффициентам) резко хуже пула: сжатие каждого коэффициента отдельно при нецентрированных регрессорах и
   почти коллинеарных `jump`/`jump_annualized` разрушает связь «наклоны ↔ свободный член бумаги». Вариант цикла 2: сжатие
   в центрированной параметризации или по блокам.
3. К2 вредит на dev на каждом h (независимая мини-реализация в scratchpad совпала): год Y−1 в обучении ухудшает прогноз, главным
   образом в 2018 и 2020 (структурные изменения режима) — «исправление дефекта А1 №4» не улучшает QLIKE на dev.

**Предложения на цикл 2 (не считались):** К7 — оценка по QLIKE; WLS 1/RQ; центрированное сжатие К5; К3 с F, привязанным к шагу.

## 9. v1.1 (правки T1-F, 26.11)

Правки кода после независимой проверки: реестр пишется под одной блокировкой (дубль пары и шапка при гонке, `mutations.md` № 212 а);
`report --check` не зависит от строк других команд в реестре (№ 212 б; число N программы в отчёт не входит); CLI отчёта отказывает
на неизвестном флаге без записи (№ 212 в); в пакет добавлен `full.py` (отчётный прогон full). **Что изменилось в числах: ничего**
— таблицы разд. 1–5 побайтно прежние; изменился только ключ кэша рядов (`code_sha` хэширует все модули пакета), поэтому
повторный расчёт dev даёт тот же ряд под новым ключом.
"""


def check() -> bool:
    ok = (DOCS / "C1_DEV.md").read_text() == build()
    print("report:", "ok (файл = генератор)" if ok else "FAIL (файл расходится с таблицами)")
    return ok


if __name__ == "__main__":
    import argparse
    import sys
    # add_help=False: `--help` — тоже неизвестный флаг (отказ, код 2), иначе справка с кодом 0 скрыла бы отсутствие записи
    ap = argparse.ArgumentParser(add_help=False, description="отчёт C1_DEV.md: без флагов — запись, --check — сверка")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()  # неизвестный флаг: код 2 до любой записи
    if args.check:
        sys.exit(0 if check() else 1)
    text = build()
    (DOCS / "C1_DEV.md").write_text(text)
    print("записано", len(text.splitlines()), "строк")
