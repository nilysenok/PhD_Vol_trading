"""Сборка таблиц главы 2: `--write` пишет CSV, CH2_TABLES.md и SNAPSHOT.json; `--check` пересобирает из снимка и сверяет, ничего не пишет."""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

from . import collect, describe, src, t_data, t_feat, t_hp, t_hyb, t_nn

SNAP = "SNAPSHOT.json"
HARD = ("DISS/ISHODNYE.csv", "DATA/SOSTAV_17.md", "T4/C1/C1_DEV.md", "T4/C1/C1_CHANNELS.csv")
HARD_ABS = ("moex_volatility/data/prepared/config.json", "moex_discovery/data/raw/tickers_list.csv", "moex_volatility/data/features/features_all.parquet",
            "models_v2/gl3v/common/data.py", "models_v2/gl3v/m7/nn.py", "models_v2/gl3v/m7/spec.py", "models_v2/gl3v/t2/spec.py", "models_v2/gl3v/t3/s4.py")
TITLES = {"2_1_vyborka": "Таблица 2.1 — выборка (docx 2.1)", "2_2_indeksy": "Таблица 2.2 — индексы и инструменты MOEX (docx 2.2)",
          "2_3_global": "Таблица 2.3 — глобальные активы (docx 2.3)", "2_4_makro": "Таблица 2.4 — макро (docx 2.4)",
          "2_5_bloki": "Таблица 2.5 — структура признакового пространства, блоки (docx 2.5)",
          "2_5_modeli": "Таблица 2.5 — число признаков каждой итоговой модели и причина (docx — нет; блок п. 10.2)",
          "2_6_priznaki": "Таблица 2.6 — перечень признаков (в docx отдельной таблицы нет)",
          "2_7_rv_stat": "Таблица 2.7 — описательная статистика RV, 2017–2025 (в docx 2.1–2.10 нет)",
          "2_8_gbm": "Таблица 2.8 — гиперпараметры бустингов по горизонтам (docx 2.6)", "2_9_rnn": "Таблица 2.9 — LSTM и GRU (docx 2.7)",
          "2_10_gibrid": "Таблица 2.10 — ансамблевые стратегии V1–V7 и итоговый гибрид (docx 2.8)"}
STATUS = {"2_1": ("готова", "названия 7 бумаг — tickers_list.csv, сектора — примечания SOSTAV_17 (помечены «подтвердить»)"),
          "2_2": ("готова", ""), "2_3": ("частично", "проверка доступности на момент прогноза (сдвиг Д1) не выполнялась"),
          "2_4": ("частично", "задержки публикации в источниках листа нет"), "2_5": ("готова", "состав HAR-J (25 и 20 коэффициентов) не разложен"),
          "2_6": ("частично", "формулы 23 собственных признаков воспроизведены только для 6; остальные отсылкой к исходнику"),
          "2_7": ("готова", "RV в единицах столбца rv features_all; без бумаг вне 17"),
          "2_8": ("частично", "метрика отбора и целевая функция XGBoost — из умолчаний; LightGBM F2f/F3 — по метаданным базовых рядов RG4f/NOES"),
          "2_9": ("готова", ""), "2_10": ("частично", "итоговый гибрид — цикл 1; формулы, число параметров и абляция — после цикла 4")}


DEFS = {"2_7_rv_stat": "Определения (`describe.py`): std — выборочное, ddof = 1; skew и kurt_excess — скорректированные на смещение выборки (оценки G1, G2 как `pandas.Series.skew/kurt`; kurt_excess — избыточный эксцесс); "
                       "ln_mean и ln_std (ddof = 1) — только по дням с rv > 0, дни с rv = 0 в ln-статистики не входят (n считает их); "
                       "остальные показатели (n, mean, min, квартили, max) — по всем дням."}


def tables(snap: dict, features_path=src.FEATURES) -> dict:
    cols = src.config()["feature_cols"]
    t21, t22, t23, t24 = t_data.t22_t23_t24(cols)
    tk = src.literal(src.GL / "common/data.py", "TICKERS")
    rv = describe.table(describe.load_rv(features_path, tk), tk)
    fx, slo = snap["fix"], snap["slozhnost"]
    return {"2_1_vyborka": t21, "2_2_indeksy": t22, "2_3_global": t23, "2_4_makro": t24, "2_5_bloki": t_feat.t25_blocks(cols),
            "2_5_modeli": t_feat.t25_models(fx, slo, len(cols)), "2_6_priznaki": t_feat.t26(cols), "2_7_rv_stat": rv,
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


def soft_paths(snap: dict) -> list:
    ps = [src.rel(p) for p in src.FIX.values()] + [src.rel(src.SLOZHNOST)]
    for r in snap["hp"]:
        ps += [x for x in (r.get("meta"), r.get("hp_src")) if x]
    return sorted(set(ps) - set(HARD_ABS))


def write(out: Path = src.OUT) -> None:
    snap = collect.collect()
    snap["pins_hard"] = pins()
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
