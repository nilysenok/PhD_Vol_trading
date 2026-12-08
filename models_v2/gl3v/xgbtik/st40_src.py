"""Лист ИТ-Л4: чтение источников описания итоговой модели — csv выбора и сравнений, мета ячеек (json). Никаких прогнозов, цен и данных после 27.02.2026 не читается.

Версия по горизонтам берётся ТОЛЬКО из `krug_11/VYBOR_K11.csv` (`version`); числа текста — из csv `krug_11/` и `itog_x026/` (их пишут построители `st37_run`, `st39_run`).
Пути собраны в `Src`: тесты подменяют каталог документов копией с изменёнными числами."""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from models_v2.gl3v.common import data

from .consts import ANCHORS, CELLS, DOC, GRID_PARAMS, HORIZONS, RANGES
from .st2_stages import SETKA_T5
from .st40_exact import fix

PARAMS = GRID_PARAMS + ("n_estimators",)
FILES = {"vybor": "krug_11/VYBOR_K11.csv", "celi": "krug_11/CELI_K11.csv", "popytki": "POPYTKI.csv", "sravn": "itog_x026/SRAVNENIE_K14.csv", "vklad": "itog_x026/VKLAD.csv",
         "godam": "itog_x026/PO_GODAM.csv", "tikery": "itog_x026/TIKERY.csv", "period": "itog_x026/PERIOD2.csv",
         "tri": "zakrytie/TRI_STROKI.csv", "stroki": "zakrytie/STROKI_SRAVNENIYA.csv", "vyhod": "zakrytie/VYHODNYE.csv"}


@dataclass(frozen=True)
class Src:
    doc: Path = DOC
    cells: Path = CELLS
    setka: Path = SETKA_T5

    def path(self, key: str) -> Path:
        return self.doc / FILES[key]


def num(s: str) -> float:
    return float(str(s).replace(",", "."))


def rows(path: Path, delim: str = ";") -> list:
    """Строки csv как словари; строки, начинающиеся с «#», пропускаются."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter=delim))


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def version(src: Src) -> dict:
    """{h: строка выбора}: ступень, форма и метрики версии из VYBOR_K11.csv; ровно одна допущенная строка на горизонт."""
    out = {}
    for r in rows(src.path("vybor")):
        h = int(r["h"])
        if h in out:
            raise ValueError(f"VYBOR_K11.csv: два выбора на h{h}")
        if r["status"] != "допущена":
            raise ValueError(f"VYBOR_K11.csv: h{h} не допущена")
        out[h] = {"stupen": r["stupen"], "forma": r["forma"], "dev": num(r["M17_dev"]), "dev_k14": num(r["dev_k_K14"]), "full_a": num(r["M17_full_A"]), "full_b": num(r["M17_full_B"]),
                  "t2019": num(r["M17_2019"])}
    if sorted(out) != list(HORIZONS):
        raise ValueError(f"VYBOR_K11.csv: горизонты {sorted(out)}")
    return out


def goals(src: Src) -> dict:
    """{(id, h): цель владельца} из CELI_K11.csv: full, test2019, full_plus."""
    return {(r["id"], int(r["h"])): num(r["value"]) for r in rows(src.path("celi"), ",") if r["id"] in ("full", "test2019", "full_plus")}


def targets(src: Src) -> list:
    """Восемь целей версии: (метка, h, цель, факт, запас в % от цели). Факт — чтение А (full) и тест 2019."""
    v, g, out = version(src), goals(src), []
    for h in HORIZONS:
        for gid, lab, key in (("full", "full", "full_a"), ("full_plus", "full+", "full_a"), ("test2019", "тест 2019", "t2019")):
            if (gid, h) in g:
                out.append((f"h{h} {lab}", h, g[(gid, h)], v[h][key], (g[(gid, h)] - v[h][key]) / g[(gid, h)] * 100))
    return out


def attempts(src: Src) -> int:
    """Число открытых пар (строк POPYTKI.csv); номера подряд с единицы."""
    ids = [int(r["popytka"]) for r in rows(src.path("popytki"))]
    if ids != list(range(1, len(ids) + 1)):
        raise ValueError("POPYTKI.csv: номера попыток не подряд")
    return len(ids)


def grid_rows(src: Src) -> list:
    return [{k: num(v) for k, v in r.items()} for r in rows(src.setka, ",")]


def grid_index(src: Src, params: dict) -> int | None:
    """Номер точки файла сетки, значения которой равны `params`; нет такой точки — None."""
    for r in grid_rows(src):
        if all(abs(r[k] - float(params[k])) < 1e-9 for k in GRID_PARAMS):
            return int(r["point"])
    return None


def read_cells(src: Src, stage: str, h: int) -> dict:
    """{год: {бумага: мета}} по ячейкам ступени (все бумаги и якоря; нет ячейки или чужая мета — ошибка)."""
    out = {}
    for y in ANCHORS:
        out[y] = {}
        for t in data.TICKERS:
            f = src.cells / stage / f"{t}_h{h}_{y}.json"
            if not f.exists():
                raise FileNotFoundError(f"нет ячейки {f}")
            m = json.loads(f.read_text(encoding="utf-8"))
            if (m["stage"], m["ticker"], m["h"], m["year"]) != (stage, t, h, y):
                raise ValueError(f"{f.name}: мета не той ячейки")
            out[y][t] = m
    return out


def value(m: dict, name: str):
    return m["n_estimators"] if name == "n_estimators" else m["params"][name]


def anchor_row(stage: str, h: int, y: int, row: dict) -> dict:
    """Строка якоря: значения восьми параметров (общие у всех бумаг, иначе ValueError), точка источника, счётчики."""
    first = next(iter(row.values()))
    vals = [value(first, n) for n in PARAMS]
    for t, m in row.items():
        if [value(m, n) for n in PARAMS] != vals:
            raise ValueError(f"{stage} h{h} {y}: гиперпараметры бумаги {t} отличаются от остальных")
    if len({m.get("w") for m in row.values()}) != 1 or len({tuple(m["cols"]) for m in row.values()}) != 1:
        raise ValueError(f"{stage} h{h} {y}: доля поправки или входы деревьев различаются у бумаг")
    return {"h": h, "year": y, "stage": stage, "source": first.get("source"), "opora": first.get("opora"), "w": first.get("w"), "cols": list(first["cols"]), "params": dict(zip(PARAMS, vals)), "n_tickers": len(row),
            "no_train": sum(bool(m.get("no_train")) for m in row.values()),
            "n_test": sum(m["n_test"] for m in row.values()), "n_test_weekend": sum(m.get("n_test_weekend", 0) for m in row.values()), "keys": sorted(m["key"] for m in row.values())}


def is_inside(params: dict) -> bool:
    """Все восемь значений внутри диапазонов таблицы 2.6 (границы включены)."""
    return all(RANGES[n][0] <= params[n] <= RANGES[n][1] for n in PARAMS)


def hyper(src: Src, ver: dict) -> list:
    """27 строк (h, якорь) по ячейкам ступеней версии; у каждой — проверка внутри диапазонов таблицы 2.6, число значений на границе, точка в файле сетки."""
    out = []
    for h in HORIZONS:
        for y, row in read_cells(src, ver[h]["stupen"], h).items():
            r = anchor_row(ver[h]["stupen"], h, y, row)
            p = r["params"]
            r["inside"] = is_inside(p)
            r["edge"] = sum(p[n] in RANGES[n] for n in PARAMS)
            r["setka_point"] = grid_index(src, p)
            out.append(r)
    return out


def csv_rows(src: Src, key: str, delim: str = ";") -> list:
    return fix(key, rows(src.path(key), delim), src.path(key))


def source_shas(src: Src) -> dict:
    return {k: sha(src.path(k)) for k in FILES}
