"""Проект таблицы 2.8: `--write` пишет TABL_2_8_PROEKT.csv и .md (md — из прочитанного csv), `--check` пересобирает и сверяет, ничего не пишет (№ 123).
Отказ без записи, если у ячейки нет существующего пути источника (G5) или флаг неизвестен.

Запуск: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.tabl28_run --write|--check
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

from . import tabl28_build as B

OUT = Path(__file__).resolve().parents[3] / "docs/plany/xgb/tabl28"
CSV, MD, SVERKA, BEST = "TABL_2_8_PROEKT.csv", "TABL_2_8_PROEKT.md", "TABL_2_8_SVERKA.csv", "TABL_2_8_BEST.csv"
HEAD = ["параметр", "диапазон docx 2.6", "исходная (печатный ряд)", "в диапазоне", "источник значения исходной (скрипт:строка)", "итоговая версия", "итоговая", "в диапазоне"]


def short_src(v: str) -> str:
    """Графа «источник значения исходной спецификации» в md: «скрипт:строка → файл значений»; «—» — значение не из params json."""
    m = re.fullmatch(r"(.+?)#строка (\d+) \(открывает .+?: (.+?)\)", v)
    return "—" if v == "—" or not m else f"{Path(m.group(1)).name}:{m.group(2)} → {Path(m.group(3)).name}"


def best_lines(S: pd.DataFrame, Bt: pd.DataFrame) -> list:
    """Пометка о втором файле значений `best_params.json`: числа — из `TABL_2_8_BEST.csv` и `TABL_2_8_SVERKA.csv`."""
    wr, rd = Bt[Bt["режим"].str.startswith("запись")], Bt[Bt["режим"] == "чтение"]
    same = int((S["совпадает с best_params.json"] == "да").sum())
    use = "ни одним скриптом не используется (чтений нет)" if not len(rd) else f"читается {len(rd)} раз(а): {'; '.join(rd['упоминание best_params.json'])}"
    return ["## Источник значения исходной спецификации", "",
            f"Исходные значения читает прогон печатного ряда: `{B.WF}`, строка {B.reader_line()} — цикл по h = 1, 5, 22 открывает `moex_volatility/models/xgboost/params_h{{h}}.json` (графа «источник значения исходной (скрипт:строка)»). "
            f"Второй файл `moex_volatility/models/xgboost/h{{h}}/best_params.json` {use}: упоминаний {len(Bt)} (записей {len(wr)}: {'; '.join(wr['упоминание best_params.json'])}; чтений {len(rd)}; поиск — `{TABL_BEST_SRC}`). "
            f"Его значения не те, что в `params_h*.json`: совпадает {same} из {len(S)} числовых ячеек (графы «значение best_params.json» и «совпадает с best_params.json» — `{SVERKA}`); в таблицу 2.8 они не входят.", ""]


TABL_BEST_SRC = "models_v2/gl3v/xgbfix/spec_orig.py (best_params_refs), roots: moex_volatility, models_v2 без xgbfix, scripts"


def read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, encoding="utf-8", dtype=str, keep_default_na=False)


def note_lines(S: pd.DataFrame) -> list:
    """Сноска о сверке листа С: числа и перечень — только из `TABL_2_8_SVERKA.csv` (строки csv листа С)."""
    out_of = S[S["в диапазоне docx"] == "нет"]
    cells = "; ".join(f"h{r['h']} {r['параметр']} = {float(r['значение params_h*.json']):.6g} ∉ {r['диапазон docx 2.6']}" for _, r in out_of.iterrows())
    in_code = int((S["в пространстве поиска кода"] == "да").sum())
    return ["## Сноска: исходные значения и диапазоны таблицы 2.6", "",
            f"По сверке листа С (`{B.SPEC1}`, выписка — `{SVERKA}`) {len(out_of)} из {len(S)} числовых значений `moex_volatility/models/xgboost/params_h*.json` лежат вне диапазонов docx-таблицы 2.6: {cells}. "
            f"В пространстве поиска кода (`train_xgboost.py`) лежат {in_code} из {len(S)}. Таблица 2.6 и `params_h*.json` по этим ячейкам не согласуются; в проекте таблицы 2.8 исходные значения взяты из `params_h*.json`, диапазоны — из docx 2.6 (графа «в диапазоне» у исходных значений показывает то же по ячейкам).", ""]


def build_md(T: pd.DataFrame, S: pd.DataFrame, Bt: pd.DataFrame) -> str:
    out = ["# Проект таблицы 2.8: гиперпараметры XGBoost, исходная спецификация и итоговые версии", "",
           "Собрано из `TABL_2_8_PROEKT.csv` скриптом `models_v2/gl3v/xgbfix/tabl28_run.py`; значения — только из csv, у каждой ячейки в csv есть путь источника (столбцы «…: источник»). "
           "Проект: `docs/otchety/gl3v/TAB/**` и текст диссертации не правились. «Исходная» — `moex_volatility/models/xgboost/params_h*.json` (печатный ряд); «итоговая» — служебные json рядов выпуска. "
           "Диапазон — сетка поиска из таблицы docx 2.6 (`ISHODNYE.csv`); «в диапазоне: нет» — значение вне сетки диссертации.", ""]
    nf = int(T.apply(lambda r: "не найдено" in r["исходная: значение"] or "не найдено" in r["итоговая: значение"], axis=1).sum())
    out += [f"Строк: {len(T)}; значений «не найдено»: {nf}.", ""]
    for h in sorted(T["h"].unique(), key=int):
        s = T[T["h"] == h]
        out += [f"## h = {h}: итоговая версия {s['итоговая версия'].iloc[0]}", "", "| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
        for _, r in s.iterrows():
            out.append("| " + " | ".join([r["параметр"], r["диапазон поиска в диссертации (docx 2.6)"], r["исходная: значение"], r["исходная в диапазоне docx"], short_src(r[B.SRC_ORIG]), r["итоговая версия"], r["итоговая: значение"],
                                           r["итоговая в диапазоне docx"]]) + " |")
        out.append("")
    return "\n".join(out + best_lines(S, Bt) + note_lines(S))


def write(out: Path = OUT) -> pd.DataFrame:
    T, S, Bt = B.build(), B.sverka(), B.best_params_table()
    bad = B.missing_sources(T) + B.sverka_missing(S)
    if bad:
        raise SystemExit("ОТКАЗ без записи: ячейки без источника:\n" + "\n".join(bad))
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / CSV, index=False, encoding="utf-8")
    S.to_csv(out / SVERKA, index=False, encoding="utf-8")
    Bt.to_csv(out / BEST, index=False, encoding="utf-8")
    (out / MD).write_text(build_md(read_csv(out / CSV), read_csv(out / SVERKA), read_csv(out / BEST)) + "\n", encoding="utf-8")
    return T


def check(out: Path = OUT) -> list:
    T, S, Bt, bad = B.build(), B.sverka(), B.best_params_table(), []
    bad += B.missing_sources(T) + B.sverka_missing(S)
    if not all((out / f).exists() for f in (CSV, MD, SVERKA, BEST)):
        return bad + ["нет файлов проекта таблицы"]
    oldb, newb = read_csv(out / BEST), pd.read_csv(pd.io.common.StringIO(Bt.to_csv(index=False)), dtype=str, keep_default_na=False)
    if not oldb.equals(newb):
        bad.append(f"{BEST}: расходится с пересборкой (поиск упоминаний best_params.json)")
    old, new = read_csv(out / CSV), pd.read_csv(pd.io.common.StringIO(T.to_csv(index=False)), dtype=str, keep_default_na=False)
    if not old.equals(new):
        bad.append(f"{CSV}: расходится с пересборкой")
    olds, news = read_csv(out / SVERKA), pd.read_csv(pd.io.common.StringIO(S.to_csv(index=False)), dtype=str, keep_default_na=False)
    if not olds.equals(news):
        bad.append(f"{SVERKA}: расходится с пересборкой из csv листа С")
    if (out / MD).read_text(encoding="utf-8") != build_md(old, olds, oldb) + "\n":
        bad.append(f"{MD}: не равен сборке из csv")
    return bad


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("использование: tabl28_run --write | --check")
        return 2
    if argv[0] == "--check":
        bad = check()
        print("ТАБЛИЦА 2.8: файлы совпадают с пересборкой, у каждой ячейки есть источник" if not bad else "ТАБЛИЦА 2.8: РАСХОЖДЕНИЯ\n" + "\n".join(bad))
        return 1 if bad else 0
    T = write()
    print(f"записано: {CSV}, {MD}; строк {len(T)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
