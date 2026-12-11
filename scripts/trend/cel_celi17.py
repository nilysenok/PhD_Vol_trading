"""Projection of existing opening metadata onto original mean17 goals."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/plany/trend"
CEL = DOC / "cel"
OUT = DOC / "CEL_CELI17.md"
TARGETS = {"S3": (0.62, 16.4, -34.9, 51.6),
           "S4": (0.92, 14.8, -28.0, 52.2)}
PERIODS = {"2022_2026", "2022_2025", "2026"}
NAME = re.compile(r"[A-Za-z0-9+._-]+\Z")


def number(row, field):
    value = row.get(field)
    if value is None or value.strip() == "":
        raise ValueError(f"missing numeric field {field}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"nonfinite field {field}: {value!r}")
    return result


def ident(row):
    value = row.get("num", "")
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise ValueError(f"invalid opening number {value!r}")
    return int(value)


def names(row):
    result = tuple(row.get(s.lower(), "") for s in TARGETS)
    for strategy, name in zip(TARGETS, result):
        if not re.match(rf"{strategy}(?:i)?-", name) or not NAME.fullmatch(name):
            raise ValueError(f"invalid {strategy} name {name!r}")
    return result


def csv_rows(path, required):
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"invalid CSV header: {path.name}")
        missing = set(required) - set(reader.fieldnames)
        if missing:
            raise ValueError(f"missing columns in {path.name}: {sorted(missing)}")
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"empty or malformed CSV: {path.name}")
    return rows


def measure(values, strategy):
    sh, ret, dd, wr = values
    goals = TARGETS[strategy]
    return (max(0.0, (goals[0] - sh) / goals[0]),
            max(0.0, (goals[1] - ret) / goals[1]),
            max(0.0, (abs(dd) - abs(goals[2])) / abs(goals[2])),
            max(0.0, (goals[3] - wr) / goals[3]))


def level(lag, sharpes):
    for bound, result in ((0, 5), (0.05, 4), (0.10, 3), (0.20, 2), (0.50, 1)):
        if lag <= bound:
            return result
    return 0 if all(value > 0 for value in sharpes) else -1


def load_pairs(cel=None):
    cel = CEL if cel is None else Path(cel)
    raw_required = ("num", "time", "s3", "s4", "S3_wr", "S4_wr")
    raw_rows = csv_rows(Path(cel) / "vorota.csv", raw_required)
    calendar = csv_rows(Path(cel) / "vorota_k.csv",
                        (*raw_required[:4], "period", "mera_pair_k", "planka_k"))
    raw = {}
    for row in raw_rows:
        num = ident(row)
        if num in raw:
            raise ValueError(f"duplicate raw opening {num}")
        names(row)
        if not row["time"].strip():
            raise ValueError(f"missing time for opening {num}")
        raw[num] = row
    keyed = {}
    for row in calendar:
        num, period = ident(row), row["period"]
        if num not in raw or period not in PERIODS:
            raise ValueError(f"unknown calendar opening/period: {num}/{period}")
        if names(row) != names(raw[num]) or row["time"] != raw[num]["time"]:
            raise ValueError(f"mismatched pair/time for opening {num}")
        key = num, period
        if key in keyed:
            raise ValueError(f"duplicate calendar opening/period: {key}")
        keyed[key] = row
    expected = {(num, period) for num in raw for period in PERIODS}
    if set(keyed) != expected:
        raise ValueError(f"missing calendar periods: {sorted(expected - set(keyed))}")
    output = []
    for num, old in sorted(raw.items()):
        row = keyed[num, "2022_2026"]
        metrics, lags, active = {}, {}, {}
        for strategy in TARGETS:
            fields = ("sharpe", "ret_k", "dd", "expo", "tpy_k")
            got = {field: number(row, f"{strategy}_{field}") for field in fields}
            if got["expo"] < 0 or got["tpy_k"] < 0:
                raise ValueError(f"negative exposure/trades for {num}/{strategy}")
            wr = number(old, f"{strategy}_wr")
            active[strategy] = number(row, f"{strategy}_wr_t")
            if not (0 <= wr <= 100 and 0 <= active[strategy] <= 100):
                raise ValueError(f"invalid win percentage for {num}/{strategy}")
            if got["dd"] > 0:
                raise ValueError(f"positive drawdown for {num}/{strategy}")
            metrics[strategy] = (*[got[x] for x in fields[:3]], wr,
                                 got["expo"], got["tpy_k"])
            lags[strategy] = measure(metrics[strategy][:4], strategy)
        all_lags = tuple(value for item in lags.values() for value in item)
        lag = max(all_lags)
        legacy = number(row, "mera_pair_k")
        legacy_level = number(row, "planka_k")
        if legacy < 0 or legacy_level not in range(-1, 6):
            raise ValueError(f"invalid legacy measure/level for {num}")
        output.append({"num": num, "names": names(old), "metrics": metrics,
                       "lags": lags, "lag": lag,
                       "sum_lags": sum(max(item) for item in lags.values()),
                       "level": level(lag, [metrics[s][0] for s in TARGETS]),
                       "active": active, "legacy": legacy,
                       "legacy_level": int(legacy_level),
                       "dv": all(name.endswith("+dv") for name in names(old))})
    if not any(item["dv"] for item in output):
        raise ValueError("no dividend-after-tax pairs")
    return output


def best_pair(pairs):
    return min((p for p in pairs if p["dv"]),
               key=lambda p: (p["lag"], p["sum_lags"], p["num"]))


def build_report(pairs):
    best = best_pair(pairs)
    lines = ["# CEL_CELI17 — цели по исходной доле mean17", "",
             "Генерируется `python3 scripts/trend/cel_celi17.py --write`.",
             "Проверка: `python3 scripts/trend/cel_celi17.py --check`.", "",
             "Источники: только метаданные уже состоявшихся открытий:",
             "`cel/vorota.csv` и `cel/vorota_k.csv`, период `2022_2026`.",
             "Бары, parquet и отложенная выборка не читаются.", "",
             "Исходная доля Т-004 — среднее по всем 17 бумагам; бумага",
             "без дней в позиции входит нулём. Исторический `wr_t` с круга 6",
             "исключает такие бумаги. Оба значения показаны с подписью.",
             "Новый отчёт не меняет исторические метрики, реестры или отчёты.",
             "Календарная доходность берётся из Т-006; цели напечатанные",
             "по Т-007. Шарп, просадка, экспозиция и сделки — из той же строки.",
             "Мера пересчитана только заменой доли на исходный mean17.", "",
             "Умолчание дирижёра по Т-009 п.3: пока нет явного согласования",
             "замены знаменателя, не объявлять победу только по `wr_t`.",
             "Это не новое разрешение менять цели. Выбор лучшего по этому",
             "же периоду — отбор по использованным данным, не подтверждение",
             "вне выборки и не инвестиционная рекомендация.", "",
             "## Лучшая основная пара с дивидендами после налога", "",
             f"Открытие {best['num']}. Выбор: максимум 8 отставаний; затем",
             "сумма мер двух стратегий (У8), затем меньший номер при равенстве.",
             f"S3: `{best['names'][0]}`", f"S4: `{best['names'][1]}`", "", "```",
             "Показатель           S3   цель S3       S4   цель S4"]
    labels = ("Шарп", "Дох. кал., %", "Просадка, %", "Дней+ mean17, %")
    for index, label in enumerate(labels):
        a, b = best["metrics"]["S3"][index], best["metrics"]["S4"][index]
        digits = 3 if index == 0 else 2
        lines.append(f"{label:<17} {a:8.{digits}f} {TARGETS['S3'][index]:9.2f}"
                     f" {b:8.{digits}f} {TARGETS['S4'][index]:9.2f}")
    for label, index in (("Экспозиция, %", 4), ("Сделок/кал.год", 5)):
        lines.append(f"{label:<17} {best['metrics']['S3'][index]:8.2f}"
                     f" {'справ.':>9} {best['metrics']['S4'][index]:8.2f} {'справ.':>9}")
    lines += ["", "Отставание, %             S3        S4"]
    for index, label in enumerate(labels):
        lines.append(f"{label:<23} {100*best['lags']['S3'][index]:8.4f}"
                     f" {100*best['lags']['S4'][index]:9.4f}")
    lines += [f"Мера пары mean17, %   {100*best['lag']:.6f}",
              f"Планка mean17        {best['level']}",
              f"Legacy мера wr_t, %  {100*best['legacy']:.6f}",
              f"Legacy планка        {best['legacy_level']}", "```", "",
              "## Все открытия: исходная и историческая меры", "",
              "`dv` — обе стратегии с зачислением дивиденда после налога.",
              "Другие варианты справочные, в выбор основной пары не входят.",
              "Доля и мера в процентах. Колонки legacy не пересчитываются.", "", "```",
              "   № тип    S3wr17  S4wr17  S4wr_t   мера17  legacy"]
    for p in pairs:
        lines.append(f"{p['num']:4} {'dv' if p['dv'] else 'спр':>3}"
                     f" {p['metrics']['S3'][3]:9.4f} {p['metrics']['S4'][3]:7.4f}"
                     f" {p['active']['S4']:7.4f} {100*p['lag']:8.4f} {100*p['legacy']:7.4f}")
    lines += ["```", "", "Сравнение знаменателей доступно для каждого открытия выше."]
    opened121 = next((p for p in pairs if p['num'] == 121), None)
    if opened121 is not None:
        lines += [f"№121 S4: mean17={opened121['metrics']['S4'][3]:8.5f}%;",
                  f"meanactive={opened121['active']['S4']:.5f}%.",
                  "Причина согласно отдельному аудиту: HYDR без дней в позиции."]
    lines += ["Источники пояснения: `PROVERKA121_METRICS.md` и",
              "`proverki/METRIC121_AUDIT.md`. Сам отчёт не выводит состав",
              "активных бумаг из CSV и не подменяет отдельный аудит рядов."]
    in_table = False
    for line in lines:
        if line == "```":
            in_table = not in_table
        elif in_table and len(line) > 60:
            raise ValueError(f"table line wider than 60: {line!r}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    result = build_report(load_pairs())
    if args.write:
        OUT.write_text(result, encoding="utf-8")
        print(f"written {OUT}")
    elif OUT.read_text(encoding="utf-8") == result:
        print("OK")
    else:
        raise SystemExit("CEL_CELI17.md differs from generated content")


if __name__ == "__main__":
    main()
