"""Сборка таблиц главы 2: `--write` пишет CSV, CH2_TABLES.md и SNAPSHOT.json; `--check` пересобирает из снимка и сверяет, ничего не пишет."""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

from . import collect, describe, src, t_data, t_feat, t_hp, t_hyb, t_nn, t_own, t_sostav

SNAP = "SNAPSHOT.json"
HARD = ("DISS/ISHODNYE.csv", "DATA/SOSTAV_17.md", "DATA/SOSTAV_17.csv", "T4/C1/C1_DEV.md", "T4/C1/C1_CHANNELS.csv", "T1/S/S_CARD.md", "T1/C3B/SPEC_HARC.md",
        "T4/C4/C4_CARD.md", "T4/C4/C4_DEV.md", "T4/C4/C4_FULL.md", "T4/C2/C2_CARD.md")
HARD_ABS = ("moex_volatility/data/prepared/config.json", "moex_discovery/data/raw/tickers_list.csv", "moex_volatility/data/features/features_all.parquet",
            "models_v2/gl3v/common/data.py", "models_v2/gl3v/m7/nn.py", "models_v2/gl3v/m7/spec.py", "models_v2/gl3v/t2/spec.py", "models_v2/gl3v/t3/s4.py",
            "models_v2/gl3v/t2/steps.py", "models_v2/gl3v/t2/ctx.py", "models_v2/gl3v/t3/core.py", "models_v2/gl3v/t3/c2core.py", "moex_volatility/src/data/intraday_features.py",
            "docs/otchety/2026-10-25_vneshnie_dannye.md", "docs/otchety/m0/inventar.csv", "docs/otchety/m0/pit_changes.csv",
            "moex_volatility/results/final/tables/hybrid_strategies_v2.csv", "moex_volatility/results/final/tables/strategies_v3.csv")
CODE_PINS = ("models_v2/gl3v/t3/eng.py", "models_v2/gl3v/t3s2/spec.py", "models_v2/gl3v/t3s2/fit.py", "models_v2/gl3v/t3c3/fit.py",
             "models_v2/gl3v/t2s5/calc.py", "models_v2/gl3v/t2s2/calc.py", "models_v2/gl3v/t2s4/calc.py", "models_v2/gl3v/upr8/gbm.py", "models_v2/gl3v/upr10/gbm.py", "models_v2/gl3v/t3s4/fit.py",
             "models_v2/gl3v/t3c5/fit.py")  # код, названный в actual_source строк R2 (Л18-К) и F3 (Л18-К3); отдельно от pins_hard
TITLES = {"2_1_vyborka": "Таблица 2.1 — выборка (docx 2.1)", "2_1_sostav": "Таблица 2.1 (сверка составов) — архивный состав и списки docx, блока, слайда 24, презентаций",
          "2_2_indeksy": "Таблица 2.2 — индексы и инструменты MOEX (docx 2.2)",
          "2_3_global": "Таблица 2.3 — глобальные активы (docx 2.3)", "2_4_makro": "Таблица 2.4 — макро (docx 2.4)",
          "2_5_bloki": "Таблица 2.5 — структура признакового пространства, блоки (docx 2.5)",
          "2_5_modeli": "Таблица 2.5 — число признаков каждой итоговой модели и причина (docx — нет; блок п. 10.2)",
          "2_6_priznaki": "Таблица 2.6 — перечень признаков (в docx отдельной таблицы нет)",
          "2_7_rv_stat": "Таблица 2.7 — описательная статистика RV, 2017–2025 (в docx 2.1–2.10 нет)",
          "2_8_gbm": "Таблица 2.8 — гиперпараметры бустингов по горизонтам (docx 2.6)", "2_9_rnn": "Таблица 2.9 — LSTM и GRU (docx 2.7)",
          "2_10_gibrid": "Таблица 2.10 — ансамблевые стратегии V1–V7 и итоговый гибрид (docx 2.8)"}
STATUS = {"2_1": ("готова", "архивный состав 17 и сверка со списками docx, блока, слайда 24, презентаций (`2_1_sostav.csv`); названия эмитентов 7 бумаг и сектора — примечания SOSTAV_17 (помечены «подтвердить»); файла первоначальной диссертации и PPTX нет — сверка по записанным спискам"),
          "2_2": ("готова", "время известности и вердикт сдвига — из М0 (25.10.2026)"),
          "2_3": ("готова", "сдвиг Д1 заново не считался: вердикт, лаг в коде и эмпирика — из М0 (25.10.2026), PIT-правило — из pit_changes.csv"),
          "2_4": ("частично", "нет источника: точные даты публикации выпусков макро (М0: конец периода + 30 дней, дат нет); время значения и вердикт — из М0"),
          "2_5": ("готова", "состав HAR-J — S_CARD.md; состав HAR-C — вывод из n_inputs и SPEC_HARC.md"),
          "2_6": ("готова", "формулы всех 23 собственных — по коду; сверка с features_all — у 12 из 23 (rv_d…rv_q, jump, годовые, jump_lag), у rsv_pos / rsv_neg — тождество суммы; остальные 9 из 10-мин баров (бары не читались: «нет источника»)"),
          "2_7": ("готова", "RV в единицах столбца rv features_all; без бумаг вне 17"),
          "2_8": ("готова", "целевая функция и метрика отбора — из кода и метаданных; LightGBM F2f/F3 — по метаданным базовых рядов RG4f/NOES; прямого описания NOES нет"),
          "2_9": ("готова", ""),
          "2_10": ("частично", "нет источника: число коэффициентов D1 (в карточках — только сложность); итог — цикл 4 (при выходе C5 строки итога обновить)")}


DEFS = {"2_7_rv_stat": "Определения (`describe.py`): std — выборочное, ddof = 1; skew и kurt_excess — скорректированные на смещение выборки (оценки G1, G2 как `pandas.Series.skew/kurt`; kurt_excess — избыточный эксцесс); "
                       "ln_mean и ln_std (ddof = 1) — только по дням с rv > 0, дни с rv = 0 в ln-статистики не входят (n считает их); "
                       "остальные показатели (n, mean, min, квартили, max) — по всем дням.",
        "2_1_sostav": "Владелец (дословно): «Для воспроизведения сохранить архивный состав инструментов.» Архивный состав — 17 бумаг `common/data.py` TICKERS, он же во всех рядах FIX. "
                      "Расхождения по бумагам — в `2_1_vyborka.csv` (столбцы in_*), по спискам — ниже. Слайд 24 известен только по тексту блоков: файла презентации нет (SOSTAV_17.md, разд. 1).",
        "2_6_priznaki": "Собственные признаки (23): формулы по `intraday_features.py`; в `check_on_data` — сверка со столбцами features_all (≤ 2025-12-31). "
                        "После 22.06.2020 бары вечерней сессии входят в RV, BV и производные (М0, шапка отчёта), кроме rv_evening (бары begin ≤ 18:50). "
                        "Внешние (211): столбцы m0_* — что изменено при построении PIT-матрицы (m0/pit_changes.csv): «было» = значение дня t, «стало» = правило без утечки."}


def tables(snap: dict, features_path=src.FEATURES) -> dict:
    cols = src.config()["feature_cols"]
    t21, t22, t23, t24 = t_data.t22_t23_t24(cols)
    tk = src.literal(src.GL / "common/data.py", "TICKERS")
    rv = describe.table(describe.load_rv(features_path, tk), tk)
    fx, slo = snap["fix"], snap["slozhnost"]
    own = t_own.verify(t_own.load_own(features_path))
    return {"2_1_vyborka": t21, "2_1_sostav": t_sostav.sverka(t_sostav.load(), tk), "2_2_indeksy": t22, "2_3_global": t23, "2_4_makro": t24,
            "2_5_bloki": t_feat.t25_blocks(cols), "2_5_modeli": t_feat.t25_models(fx, slo, len(cols)), "2_6_priznaki": t_feat.t26(cols, own), "2_7_rv_stat": rv,
            "2_8_gbm": t_hp.t28(snap["hp"]), "2_9_rnn": t_nn.t29(slo), "2_10_gibrid": t_hyb.t210()}


def to_csv(rows: list) -> str:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO()
    w = csv.DictWriter(buf, keys, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def to_md(tabs: dict) -> str:
    out = ["# Таблицы главы 2 (Р4-T2TAB): первоначальное значение и фактическое рядом", "",
           "Генератор: `models_v2/gl3v/t2tab/` (`--write` / `--check`). Числа — из файлов; снимок манифестов — `SNAPSHOT.json`. Статус по таблицам:", "",
           "| Таблица | Статус | Чего нет |", "|---|---|---|"]
    out += [f"| {k.replace('_', '.')} | {v[0]} | {v[1]} |" for k, v in STATUS.items()] + [""]
    for name, rows in tabs.items():
        keys = list(dict.fromkeys(k for r in rows for k in r))
        out += [f"## {TITLES[name]}", f"CSV: `{name}.csv`, строк {len(rows)}", ""]
        if name in DEFS:
            out += [DEFS[name], ""]
        if len(rows) > 60:
            out += ["Строки — в CSV (больше 60).", ""]
            continue
        out += ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
        out += ["| " + " | ".join(str(r.get(k, "")).replace("|", "/").replace("\n", " ")[:260] for k in keys) + " |" for r in rows] + [""]
    return "\n".join(out)


def pins() -> tuple:
    hard = {p: src.sha(src.G / p) for p in HARD} | {p: src.sha(src.ROOT / p) for p in HARD_ABS}
    return hard


def hp_paths(snap: dict) -> list:
    return sorted({x for r in snap["hp"] for x in (r.get("meta"), r.get("hp_src"), r.get("loss_json"), *r.get("meta_more", [])) if x} - set(HARD_ABS))


def soft_paths(snap: dict) -> list:
    return sorted(set([src.rel(p) for p in src.FIX.values()] + [src.rel(src.SLOZHNOST)] + hp_paths(snap)) - set(HARD_ABS))


def hp_recount(snap: dict) -> list:
    """Строки HP пересобираются из метаданных рядов (`collect.hp_rows`) и сверяются со снимком — если сами файлы метаданных не переизданы."""
    if [p for p in hp_paths(snap) if src.sha(src.ROOT / p) != snap["pins_soft"].get(p)]:
        return []
    dump = lambda x: json.dumps(x, ensure_ascii=False, sort_keys=True)
    return [] if dump(collect.hp_rows(snap["fix"], snap["slozhnost"])) == dump(snap["hp"]) else ["строки гиперпараметров снимка не совпали с пересборкой из метаданных рядов (collect.py)"]


def write(out: Path = src.OUT) -> None:
    snap = collect.collect()
    snap["pins_hard"] = pins()
    snap["pins_code"] = {p: src.sha(src.ROOT / p) for p in CODE_PINS}
    snap["pins_soft"] = {p: src.sha(src.ROOT / p) for p in soft_paths(snap)}
    tabs = tables(snap)
    out.mkdir(parents=True, exist_ok=True)
    (out / SNAP).write_text(json.dumps(snap, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    for n, rows in tabs.items():
        (out / f"{n}.csv").write_text(to_csv(rows))
    (out / "CH2_TABLES.md").write_text(to_md(tabs) + "\n")
    print(f"записано таблиц: {len(tabs)} в {src.rel(out)}")


def check(out: Path = src.OUT, features_path=src.FEATURES) -> list:
    """Список замечаний; пусто — зелёный. Ничего не пишет, живой реестр не читает; манифесты FIX берёт из снимка."""
    snap = json.loads((out / SNAP).read_text())
    bad = []
    for p, s in snap["pins_hard"].items():
        base = src.G / p if p in HARD else src.ROOT / p
        if src.sha(base) != s:
            bad.append(f"источник изменён после записи: {p}")
    bad += [f"код, названный в actual_source, изменён после записи: {p}" for p, s in snap.get("pins_code", {}).items() if src.sha(src.ROOT / p) != s]
    if set(snap.get("pins_code", {})) != set(CODE_PINS):
        bad.append("pins_code снимка не совпал с CODE_PINS")
    bad += hp_recount(snap)
    tabs = tables(snap, features_path)
    for n, rows in tabs.items():
        f = out / f"{n}.csv"
        if not f.exists() or f.read_text() != to_csv(rows):
            bad.append(f"таблица {n} не совпала с пересборкой")
    md = out / "CH2_TABLES.md"
    if not md.exists() or md.read_text() != to_md(tabs) + "\n":
        bad.append("CH2_TABLES.md не совпал с пересборкой")
    drift = [p for p, s in snap["pins_soft"].items() if src.sha(src.ROOT / p) != s]
    if drift:
        print("инфо: переизданы после снимка (таблицы остаются по снимку): " + ", ".join(drift))
    return bad


def main(argv: list) -> int:
    if argv[:1] == ["--write"]:
        write()
        return 0
    if argv[:1] == ["--check"]:
        bad = check()
        print("\n".join(bad) if bad else "t2tab --check: OK")
        return 1 if bad else 0
    print("usage: --write | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
