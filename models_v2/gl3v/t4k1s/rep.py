"""Р8d-K1S: отчёты K1s. `python3 -W ignore -m models_v2.gl3v.t4k1s.rep --write` пишет K1S_DEV.md, K1S_R1.csv, K1S_YEARS.csv, K1_ZAMENA.md (и K1S_FULL.md, K1S_FULL.csv, если full посчитан);
`--check` пересобирает всё из рядов и записей реестра и сверяет с файлами, ничего не пишет (код возврата 1 при расхождении). Файл с иным содержимым не перезаписывается. Неизвестный флаг — отказ без записи.
Прежние `K1_DEV.md`, `K1_FULL.md`, `K1_R1.csv`, `K1_FULL.csv` не правятся: `K1_ZAMENA.md` только читает числа из них."""
from __future__ import annotations

import sys

import pandas as pd

from models_v2.gl3v.t4k1s import ladder as LD, repdev, repfull, reg as RG
from models_v2.gl3v.t4k1s.repdev import f

FLAGS = {"--write", "--check"}


def zamena(us: list, full: pd.DataFrame | None) -> str:
    """K1_ZAMENA.md: что и почему заменено; числа прежнего K1 — из его закрытых CSV, K1s — из рядов."""
    old = pd.read_csv(RG.DOC / "K1_R1.csv").set_index("h")
    R = repdev.r1_table(us).set_index("h")
    md = ["# K1_ZAMENA — K1 (по дате рекомендации) заменён строгой версией K1s", "",
          "**K1 (по дате рекомендации) — дефект PIT, заменён K1s.**", "",
          "**Что заменено.** Ступень S-K1 (`K1_CARD.md`) строила слой по `announce_pit` свода Д8. Это дата рекомендации совета директоров, а не утверждения собранием; свод хранит утверждённые собранием сумму и дату реестра. "
          "К дню d слой использовал выплаты, которые собрание ещё не утвердило: дефект PIT (Д3; слова владельца Ж-324 п. 1 «при строгом соблюдении исторической доступности информации»). Найдено `VERIFY_K1.md`, толкование (133).",
          "**Чем заменено.** K1s (`K1S_CARD.md`): событие входит в слой дня d, только если утверждено собранием к d. Даты собрания в репозитории нет; берётся верхняя граница по закону — реестр − 10 дней (ст. 42 п. 3 закона об АО), "
          "то есть `d ≥ record_date − 10 дней` и `announce_pit ≤ d`. Событий без даты реестра 0. Остальное (слой, базы, контроли, R1, строгий набор Д8, порог 100 строк) не менялось.",
          f"**Раскрытие (114).** {LD.DISCLOSE}.",
          "**Статус прежних файлов.** Ряды `T4K1H*`, `K1_DEV.md`, `K1_FULL.md`, `K1_R1.csv`, `K1_FULL.csv`, `K1_*.csv` записаны и не перезаписываются; они остаются как «до исправления», в диссертацию и сравнения не входят. "
          "Режим, воспроизводящий прежний K1, в код не сохраняется (`pravki.md` п. 11); код закрытого K1 правился только префиксом реестра (`T4K1` → `T4K1H`), чтобы строки K1s не попадали в его N.", "",
          "## Что изменилось в числах (dev, шкала О)", "",
          "| h | строк t⁺ = гэп: K1 → K1s | Δ М17 K1, % | Δ М17 K1s, % | K1 принят | K1s исполняется | K1s принят |", "|---|---|---|---|---|---|---|"]
    yn = lambda b: "да" if b else "нет"  # noqa: E731
    for h in LD.HS:
        o, r = old.loc[h], R.loc[h]
        md.append(f"| {h} | {int(o['n_rows_gap'])} → {int(r['n_rows_gap'])} | {f(o['adv_pct'])} | {f(r['adv_pct'])} | {yn(o['pass_card'])} | {yn(r['executed'])} | {yn(r['pass_card'])} |")
    md += ["", "h1 — без изменений (реестр − d ≤ 6 дней: утверждение к d всегда состоялось), ряд K1s = ряд K1 побитно. h5 — 19 строк из 118 опираются на рекомендацию СД (реестр − d > 10 дней) и выпадают; 99 < 100, ступень по объявленному порогу не исполняется. "
           "h22 — слой нигде не включается (реестр − d медианно 33 дня > 10): весь прежний эффект h22 держался на допущении «рекомендация = утверждённое»."]
    if full is not None:
        oldf = pd.read_csv(RG.DOC / "K1_FULL.csv")
        md += ["", "## Full h1 (просмотр): прежний K1 и K1s, семейство A (против базы гибрида)", "", "| окно | Δ K1, % | Δ K1s, % |", "|---|---|---|"]
        for w in ("full", "2022-2025"):
            a = oldf[(oldf["family"] == "A") & (oldf["h"] == 1) & (oldf["window"] == w)]
            b = full[(full["family"] == "A") & (full["h"] == 1) & (full["window"] == w)]
            if len(a) and len(b):
                md.append(f"| {w} | {f(float(a['delta_pct'].iloc[0]))} | {f(float(b['delta_pct'].iloc[0]))} |")
        md += ["", "Для h5 и h22 full не считался (K1s на dev не исполняется). Строки full h22 прежнего K1 (TATN 2024-07-09 не PIT; PHOR 2025 — рекомендованная и утверждённая суммы различались) в K1s не входят."]
    md += ["", "## Что цитировать", "",
           "- Эффект дивидендной отсечки при строгом PIT — только h1; h5 — ниже порога исполнения, h22 — отсутствует.",
           "- Превосходство гибрида при K1s — семейство B `K1S_FULL.md` («гибрид + K1s против модели + K1s»); без K1 — семейство C. Семейство M (K1s-гибрид против модели без K1) смешивает эффект K1 и гибрида и не цитируется.",
           "- Оговорка подачи (класс A, `VERIFY_K1.md` разд. 1): эффект K1 — известная заранее механическая составляющая цели (дивидендный гэп в RV по нескорректированным ценам), а не улучшение прогноза волатильности."]
    return "\n".join(md) + "\n"


def targets() -> dict:
    us = [repdev.unit(h) for h in LD.HS]
    out = repdev.build(us=us)
    full = None
    if repfull.available():
        out |= repfull.build()
        full = repfull.table()
    out["K1_ZAMENA.md"] = zamena(us, full)
    return out


def check() -> list:
    bad = []
    for name, text in targets().items():
        p = RG.DOC / name
        if not p.exists():
            bad.append(f"{name}: файла нет")
        elif p.read_text(encoding="utf-8") != text:
            bad.append(f"{name}: не совпал с пересборкой из рядов")
    return bad


def write() -> list:
    t = targets()
    for name, text in t.items():
        p = RG.DOC / name
        if p.exists() and p.read_text(encoding="utf-8") != text:
            raise SystemExit(f"{name}: уже есть с иным содержимым, перезапись отказана")
    for name, text in t.items():
        p = RG.DOC / name
        if not p.exists():
            p.write_text(text, encoding="utf-8")
    return list(t)


def main(a: list) -> int:
    if len(a) != 1 or a[0] not in FLAGS:
        raise SystemExit(f"нужен ровно один из {sorted(FLAGS)}: отказ без записи")
    if a[0] == "--check":
        bad = check()
        print("\n".join(bad) if bad else "K1s: отчёты совпадают с пересборкой")
        return 1 if bad else 0
    print("записано:", write())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
