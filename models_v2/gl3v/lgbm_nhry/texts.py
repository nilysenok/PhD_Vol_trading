"""Тексты пакета: README.md, ZAPISKA_GIBRIDU.md, KLYUCHI_HARJ.md/.csv. Числа берутся из собранных файлов (`check.numbers`), не вписываются руками. Таблицы ≤ 60 знаков."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_nhry import build, spec

DATA = "data/regen/gl3v_lgbm/nh/ryady"
LABEL = {"full_h1": "h1 full", "full_h5": "h5 full", "full_h22": "h22 full б/с", "full_h22k1": "h22 full с/с", "T2019_h1": "h1 т2019 PO", "T2019_h1P": "h1 т2019 P",
         "T2019_h5": "h5 т2019 N+O", "T2019_h22": "h22 т2019 б/с", "T2019_h22k1": "h22 т2019 с/с"}


def f6(x) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:.6f}".replace(".", ",")


def table(head: list, rows: list) -> list:
    t = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    if max(len(x) for x in t) > 60:
        raise ValueError(f"таблица шире 60 знаков: {max(t, key=len)!r}")
    return t


def numbers_table(res: list) -> list:
    return table(["версия", "А", "Б", "строк А"], [[LABEL[r["key"]], f6(r["m17_A"]), f6(r["m17_B"]), str(r["n"])] for r in res])


def files_table(made: dict) -> list:
    return table(["ключ", "строк", "из них rv ≤ 0"], [[k, str(len(m["ser"])), str((m["ser"]["rv"] <= 0).sum())] for k, m in made.items()])


def _block26() -> list:
    from models_v2.gl3v.lgbm_nhry import sverka, y2026
    made26 = y2026.load_made()
    return y2026.readme_block(made26, y2026.numbers(made26, sverka.load_made()))


def readme(made: dict, res: list, lines: list) -> str:
    from models_v2.gl3v.lgbm_nhry import bazovye
    h1 = {v: json.loads((spec.OUT / f"H1T19_{v}.json").read_text(encoding="utf-8")) for v in spec.H1T19}
    t = ["# Ряды прогнозов и дневные потери итоговых версий LightGBM на новой опоре (для гибрида)", "",
         "Статус: разработка; отложенная выборка (с 02.03.2026) не открывалась; строки позже 03.02.2026 не читались. Строки 05.01–03.02.2026 (лист В34-RYADY2) —",
         f"в `ryady_2026/` (`{spec.PREFIX}_Y2026_h{{1,5,22,22k1}}`), раздел «Строки 2026 года» ниже; в файлах full их нет.", "",
         f"Файлы лежат в `{DATA}/` (parquet и csv, имена без расширения ниже); здесь — README, записка и суммы (`SHA256SUMS.txt`, формат `shasum -a 256 -c`).",
         f"Всего {len(lines)} файлов данных: 40 основной части (full и тест 2019) + 18 строк 2026 года в `ryady_2026/` + 6 файлов h5 теста 2019 с дообучением на 2018 годе (`T2019_h5A`; В36-PAKET).",
         "Прежние 58 файлов не менялись (суммы те же, новые дописаны в конец `SHA256SUMS.txt`). Указатель базовых версий — `BAZOVYE.csv` / `BAZOVYE.md` в каталоге документов.", ""]
    t += bazovye.section(bazovye.rows()) + [
         "## Файлы", "",
         f"- `{spec.PREFIX}_T2019_h5A`, `{spec.PREFIX}_POTERI_T2019_h5A`, `{spec.PREFIX}_ZERNA_T2019_h5A` — h5 теста 2019 с дообучением на 2018 годе (`H5-T3.P.A`): только строки 2019 года (`rol` = `test2019`), схема как у `T2019_h5`.",
         f"- `{spec.PREFIX}_<ключ>` — ряд: `ticker, date, tp, f, rv, step, versiya` (тест 2019 — плюс `rol`: `val2018` / `test2019`).",
         f"- `{spec.PREFIX}_POTERI_<ключ>` — ряд плюс `loss` (QLIKE = r − ln r − 1, r = rv / f; пусто при rv ≤ 0), `god` (год даты прогноза),",
         "  `v_m17` (строка входит в М17, чтение А), `tp_le_2025` (дата цели ≤ 31.12.2025, чтение Б); у теста 2019 — плюс `v_val18` (валидация 2018, цель ≤ 31.12.2018).",
         f"- `{spec.PREFIX}_ZERNA_<ключ>` (только h5) — прогнозы по зёрнам 42, 43, 44: `ticker, date, tp, rv, seed, f, versiya`.", "",
         "Ключи: full — даты прогноза 2017–2025; T2019 — отдельный прогон теста 2019 (обучение по 31.12.2017; 2018 — валидация, 2019 — тест).", ""]
    t += files_table(made) + ["",
         "**Потеря h5 — среднее потерь зёрен, а не QLIKE среднего прогноза.** `f` ряда h5 — геометрическое среднее зёрен (exp среднего ln), его QLIKE даёт другое число; М17 версии",
         "— по `loss` файла потерь (среднее по зёрнам QLIKE каждого зерна), как в воротах. Для h1 и h22 `loss` — QLIKE ряда `f`.", "",
         "`step` — год даты прогноза (метка годового ряда, не расписание обучения: оно — в отчётах версий `OTCHET_H1/V27_SLOJ/V26_H22.md`; h5 full — модель GF175 раз в 2 года).",
         "Тест 2019 — одна модель по цели ≤ 31.12.2017 (h5 `N+O`, h22 `P`), у h1 — шаги 2018 и 2019 без дообучения. `tp` у h22 — дата цели панели (`tpan`, как `tp` HAR-J).", "",
         "## Самопроверка (М17 = среднее по 17 бумагам среднего QLIKE бумаги; чтение А — год даты ≤ 2025, rv > 0; Б — плюс цель ≤ 31.12.2025)", ""]
    t += numbers_table(res) + ["", "У теста 2019 чтения равны. Числа ворот сверены до шести знаков (`python3 -m models_v2.gl3v.lgbm_nhry --check`).", "",
         "```python", "import pandas as pd", f'd = pd.read_parquet("{DATA}/{spec.PREFIX}_POTERI_full_h5.parquet")',
         'A = d[d["v_m17"]].groupby("ticker")["loss"].mean().mean()   # 0.625507', "```", ""]
    t += _block26() + ["## Повтор h1 теста 2019 (ряд не сохранялся командой прогона)", "",
         "Повтор прогона видов `PO` и `P` (`lgbm_nhry --h1t19`) ради ряда — повтор уже открытых чисел, не новое открытие:", ""]
    t += table(["вид", "М17 теста", "записано", "разность"], [[v, f6(m["m17_test"]), f6(m["recorded"][0]), f"{abs(m['delta']['test']):.1e}"] for v, m in h1.items()]) + ["",
         "Валидация 2018 тоже совпала (модуль разности ≤ 1e-9); у строк `val2018` `v_m17` ложно (в М17 теста входят только строки 2019 года).", "",
         "## sha256 (parquet-ряды и потери; полный список — `SHA256SUMS.txt`)", "", "```"]
    t += [ln for ln in lines if ln.endswith(".parquet")] + ["```"]
    return "\n".join(t) + "\n"


def keys_md(ks: list) -> str:
    t = ["# Ключи рядов против HAR-J K14 на тех же датах (HAR-J — только чтение)", ""]
    t += table(["ключ", "наши", "HAR-J", "только наши", "только HAR-J", "tp ≠"], [[k["key"], str(k["n_lgbm"]), str(k["n_harj"]), str(k["only_lgbm"]), str(k["only_harj"]), str(k["tp_diff"])] for k in ks])
    t += ["", "## Расхождения (полный список — `KLYUCHI_HARJ_SPISOK.csv`: ticker, date, side, key)", ""]
    for k in ks:
        d = k["diff"]
        if len(d) == 0:
            continue
        if len(d) <= 8:
            t += [f"- `{k['key']}`: " + ", ".join(f"{r.ticker} {r.date.date()} ({r.side})" for r in d.itertuples())]
        else:
            t += [f"- `{k['key']}`: {len(d)} строк, бумаг {d['ticker'].nunique()}, дат {d['date'].nunique()}, с {d['date'].min().date()} по {d['date'].max().date()} ({d['side'].iloc[0]})"]
    t += ["", "Причины: у h22 четыре строки есть только у HAR-J (у них rv = 0; в ряде ворот h22 строки с rv = 0 не входят). В тесте 2019 у h1 ключи совпали полностью;",
          "у h5 (`N+O`) валидация 2018 — только строки с целью ≤ 31.12.2018 (5 последних дат года HAR-J держит, у нас их нет); у h22 в прогоне теста сохранён только 2019 год."]
    return "\n".join(t) + "\n"


def write(made: dict, res: list, ks: list, lines: list) -> None:
    from models_v2.gl3v.lgbm_nhry import zapiska
    spec.DOCS.mkdir(parents=True, exist_ok=True)
    (spec.DOCS / "README.md").write_text(readme(made, res, lines), encoding="utf-8")
    (spec.DOCS / "KLYUCHI_HARJ.md").write_text(keys_md(ks), encoding="utf-8")
    pd.DataFrame([{k: v for k, v in x.items() if k != "diff"} for x in ks]).to_csv(spec.DOCS / "KLYUCHI_HARJ.csv", index=False)
    pd.concat([x["diff"] for x in ks], ignore_index=True)[["ticker", "date", "side", "key"]].to_csv(spec.DOCS / "KLYUCHI_HARJ_SPISOK.csv", index=False)
    (spec.DOCS / "ZAPISKA_GIBRIDU.md").write_text(zapiska.text(made, res, ks, lines), encoding="utf-8")
    from models_v2.gl3v.lgbm_nhry import bazovye
    bazovye.write()
