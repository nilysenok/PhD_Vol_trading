"""Проект таблицы 2.8: `--write` пишет csv и .md (md — из прочитанных csv), `--check` пересобирает и сверяет (вход, изменивший sha256, называется по имени), ничего не пишет (№ 123).
Отказ без записи, если у ячейки нет существующего пути источника (G5) или флаг неизвестен.

Дополнение 04.12 (круг 2): md читается без кода — таблица по параметрам с тремя горизонтами в ширину, пути — в графе csv и в сносках; графа «как получено»; ES-потолок; состав модели; точные версии.
Запуск: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.tabl28_run --write|--check
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

from . import razl_sha as SHA, tabl28_build as B, tabl28_how as HW

OUT = Path(__file__).resolve().parents[3] / "docs/plany/xgb/tabl28"
CSV, MD, SVERKA, BEST, POT, EXACT, VHODY = "TABL_2_8_PROEKT.csv", "TABL_2_8_PROEKT.md", "TABL_2_8_SVERKA.csv", "TABL_2_8_BEST.csv", "TABL_2_8_POTOLOK.csv", "TABL_2_8_TOCHNYE.csv", "VHODY_SHA.csv"
SHORT = {HW.INH: "унаследовано", HW.CARD: "карточка", HW.DEV: "выбрано на dev", HW.RES: "результат обучения", HW.NOSET: "не задан"}
HS = (1, 5, 22)
TABL_BEST_SRC = "models_v2/gl3v/xgbfix/spec_orig.py (best_params_refs), roots: moex_volatility, models_v2 без xgbfix, scripts"


def read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, encoding="utf-8", dtype=str, keep_default_na=False)


def best_lines(S: pd.DataFrame, Bt: pd.DataFrame) -> list:
    """Пометка о втором файле значений `best_params.json`: числа — из `TABL_2_8_BEST.csv` и `TABL_2_8_SVERKA.csv`."""
    wr, rd = Bt[Bt["режим"].str.startswith("запись")], Bt[Bt["режим"] == "чтение"]
    same = int((S["совпадает с best_params.json"] == "да").sum())
    use = "ни одним скриптом не используется (чтений нет)" if not len(rd) else f"читается {len(rd)} раз(а): {'; '.join(rd['упоминание best_params.json'])}"
    return [f"Исходные значения читает прогон печатного ряда: `{B.WF}`, строка {B.reader_line()} — цикл по h = 1, 5, 22 открывает `moex_volatility/models/xgboost/params_h{{h}}.json`. "
            f"Второй файл `moex_volatility/models/xgboost/h{{h}}/best_params.json` {use}: упоминаний {len(Bt)} (записей {len(wr)}: {'; '.join(wr['упоминание best_params.json'])}; чтений {len(rd)}; поиск — `{TABL_BEST_SRC}`). "
            f"Его значения не те, что в `params_h*.json`: совпадает {same} из {len(S)} числовых ячеек (`{SVERKA}`); в таблицу 2.8 они не входят.", ""]


def note_lines(S: pd.DataFrame) -> list:
    """Сноска о сверке листа С: числа и перечень — только из `TABL_2_8_SVERKA.csv` (строки csv листа С)."""
    out_of = S[S["в диапазоне docx"] == "нет"]
    cells = "; ".join(f"h{r['h']} {r['параметр']} = {float(r['значение params_h*.json']):.6g} ∉ {r['диапазон docx 2.6']}" for _, r in out_of.iterrows())
    in_code = int((S["в пространстве поиска кода"] == "да").sum())
    return [f"По сверке листа С (`{B.SPEC1}`, выписка — `{SVERKA}`) {len(out_of)} из {len(S)} числовых значений `moex_volatility/models/xgboost/params_h*.json` лежат вне диапазонов docx-таблицы 2.6: {cells}. "
            f"В пространстве поиска кода (`train_xgboost.py`) лежат {in_code} из {len(S)}. Таблица 2.6 и `params_h*.json` по этим ячейкам не согласуются; в проекте таблицы 2.8 исходные значения взяты из `params_h*.json`, диапазоны — из docx 2.6.", ""]


def cell(r: pd.Series, side: str) -> str:
    v, flag = r[f"{side}: значение"], r["исходная в диапазоне docx" if side == "исходная" else "итоговая в диапазоне docx"]
    return v + (" (вне диапазона)" if flag == "нет" else "")


def md_table(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def main_table(T: pd.DataFrame) -> list:
    head = ["параметр", "диапазон диссертации (docx 2.6)"] + [f"исходная h{h}" for h in HS] + [f"итоговая h{h}" for h in HS] + ["как получено итоговое (h1 / h5 / h22)"]
    rows = []
    for p in dict.fromkeys(T["параметр"]):
        s = {h: T[(T["h"] == str(h)) & (T["параметр"] == p)].iloc[0] for h in HS}
        rows.append([p, s[1]["диапазон поиска в диссертации (docx 2.6)"]] + [cell(s[h], "исходная") for h in HS] + [cell(s[h], "итоговая") for h in HS] + [" / ".join(SHORT[s[h][B.COLS[12]]] for h in HS)])
    return md_table(head, rows)


def pot_lines(P: pd.DataFrame) -> list:
    rows = [[f"h{r['h']}", r["итоговая версия"], r["режим числа деревьев"], r["потолок / фиксированное число"], f"{r['моделей с числом деревьев = потолку']} из {r['моделей (якорь × зерно)']}", r["пометка"]] for _, r in P.iterrows()]
    return ["## Число деревьев и потолок ранней остановки", ""] + md_table(["горизонт", "версия", "режим", "потолок / число", "моделей с числом деревьев = потолку", "пометка"], rows) + [""]


def composition_lines(T: pd.DataFrame) -> list:
    """Состав модели, не входящий в гиперпараметры: входы, зёрна, переоценка, калибровка; числа — из csv. Итоговый прогноз для пользователя в источниках не определён."""
    names = ("число входов", "перечень / правило отбора входов", "частота переоценки", "калибровка (КЛ)", "зёрна")
    rows = [[p] + [T[(T["h"] == str(h)) & (T["параметр"] == p)].iloc[0]["итоговая: значение"] for h in HS] for p in names]
    rows += [["усреднение зёрен", "усредняются потери зёрен (QLIKE каждого зерна считается отдельно, затем среднее); прогнозов-ансамбля нет (№ 221 а)"] + ["то же"] * 2,
             ["итоговый прогноз для пользователя", "не определено"] + ["не определено"] * 2]
    return ["## Состав модели, не входящий в гиперпараметры", ""] + md_table(["элемент", "h1", "h5", "h22"], rows) + [""]


def exact_lines(E: pd.DataFrame) -> list:
    rows = [[f"h{r['h']}", r["точная версия"], r["КЛ"], r["число входов"], f"{float(r['М17 dev']):.4f}".replace(".", ","), f"{float(r['М17 full (с КЛ)']):.4f}".replace(".", ",")] for _, r in E.iterrows()]
    return ["## Точные версии (по манифестам выпуска)", "", "Справка: версии, которые манифест помечает как точные (`role = exact`); таблица 2.8 выше построена для итоговых версий, не для точных.", ""] + \
        md_table(["горизонт", "версия", "КЛ", "входов", "М17 dev", "М17 full (с КЛ)"], rows) + ["", "LightGBM в этот проект не входит: его ведёт другая сессия.", ""]


def sources_lines(T: pd.DataFrame, S: pd.DataFrame, Bt: pd.DataFrame) -> list:
    leg = ["**Как получено итоговое значение.** " + "; ".join(f"«{SHORT[k]}» — {k}" for k in (HW.INH, HW.CARD, HW.DEV)) + f"; «{SHORT[HW.RES]}» — {HW.RES}; «{SHORT[HW.NOSET]}» — параметр не передан в обучение. "
           "Путь карточки у каждой ячейки — в `TABL_2_8_PROEKT.csv`, столбец «как получено: карточка (путь)»; значения — только из csv, у каждой ячейки есть путь источника.", ""]
    cmd = ["Сборка и проверка: `python3 -W ignore -m models_v2.gl3v.xgbfix.tabl28_run --write | --check` (скрипт `models_v2/gl3v/xgbfix/tabl28_run.py`).", ""]
    return ["## Сноски: источники", ""] + cmd + leg + best_lines(S, Bt) + note_lines(S)


def build_md(T: pd.DataFrame, S: pd.DataFrame, Bt: pd.DataFrame, P: pd.DataFrame, E: pd.DataFrame, V: pd.DataFrame) -> str:
    vers = "; ".join(f"h{h}: {T[T['h'] == str(h)]['итоговая версия'].iloc[0]}" for h in HS)
    nf = int(T.apply(lambda r: "не найдено" in r["исходная: значение"] or "не найдено" in r["итоговая: значение"], axis=1).sum())
    sha = [[g, len(s), hashlib.sha256("".join(sorted(s["sha256"])).encode()).hexdigest()] for g, s in V.groupby("группа", sort=False)]
    out = ["# Проект таблицы 2.8: гиперпараметры XGBoost, исходная спецификация и итоговые версии", "",
           "Собрано из `TABL_2_8_PROEKT.csv` скриптом листа (команда — в сносках); значения — только из csv. Проект: таблицы и текст диссертации не правились. «Исходная» — файлы `params_h*.json` печатного ряда; "
           f"«итоговая» — служебные json рядов выпуска. Итоговые версии: {vers}. Диапазон — сетка поиска из таблицы 2.6 диссертации; «вне диапазона» — значение вне сетки. Строк: {len(T)}; значений «не найдено»: {nf}.", "",
           "**Входы (дополнение 04.12 (круг 2)).** sha256 входов по группам; по файлам — `VHODY_SHA.csv`; `tabl28_run --check` сверяет их и называет изменившийся вход.", ""] + md_table(["группа входов", "файлов", "sha256 группы"], sha) + ["",
           "## Таблица 2.8 по горизонтам", ""] + main_table(T) + [""] + pot_lines(P) + composition_lines(T) + exact_lines(E) + sources_lines(T, S, Bt)
    return "\n".join(out)


def build_all() -> dict:
    return {CSV: B.build(), SVERKA: B.sverka(), BEST: B.best_params_table(), POT: HW.potolok_table(), EXACT: HW.exact_table(), VHODY: SHA.table("tabl28")}


def md_from_files(out: Path) -> str:
    r = {f: read_csv(out / f) for f in (CSV, SVERKA, BEST, POT, EXACT, VHODY)}
    return build_md(r[CSV], r[SVERKA], r[BEST], r[POT], r[EXACT], r[VHODY])


def write(out: Path = OUT) -> pd.DataFrame:
    A = build_all()
    bad = B.missing_sources(A[CSV]) + B.sverka_missing(A[SVERKA])
    if bad:
        raise SystemExit("ОТКАЗ без записи: ячейки без источника:\n" + "\n".join(bad))
    out.mkdir(parents=True, exist_ok=True)
    for f, t in A.items():
        t.to_csv(out / f, index=False, encoding="utf-8")
    (out / MD).write_text(md_from_files(out) + "\n", encoding="utf-8")
    return A[CSV]


def same(old: pd.DataFrame, new: pd.DataFrame) -> bool:
    return old.equals(pd.read_csv(pd.io.common.StringIO(new.to_csv(index=False)), dtype=str, keep_default_na=False))


def check(out: Path = OUT) -> list:
    A = build_all()
    bad = B.missing_sources(A[CSV]) + B.sverka_missing(A[SVERKA])
    if not all((out / f).exists() for f in (*A, MD)):
        return bad + ["нет файлов проекта таблицы"]
    bad += SHA.changed(read_csv(out / VHODY), A[VHODY].astype(str))  # изменившийся вход называется по имени
    bad += [f"{f}: расходится с пересборкой" for f, t in A.items() if f != VHODY and not same(read_csv(out / f), t)]
    if not bad and (out / MD).read_text(encoding="utf-8") != md_from_files(out) + "\n":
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
    print(f"записано: {CSV}, {SVERKA}, {BEST}, {POT}, {EXACT}, {VHODY}, {MD}; строк {len(T)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
