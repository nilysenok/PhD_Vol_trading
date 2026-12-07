"""Файлы круга для обёртки st30: кандидаты (`KANDIDATY.csv`) и цели (`CELI_K<N>.csv`); файл кандидатов круга 8 (по карточке п. 3 и 5).

KANDIDATY.csv (разделитель «;»): h; stupen; rol (`vybor` — в выбор, `ryadom` — строка «рядом», `spravka` — справка «опора без деревьев»); gruppa (опора x круга 8 — `k` / `kp`; у круга 9 — «опора·связь»);
konstr (`12` — деревья своей бумаги, `v100` — общие деревья, `u25` — доля 0,25, `0` — без деревьев). Формы ступени — все, определённые пакетом (`st30_reestr`); в файле их нет.
CELI_K<N>.csv (разделитель «,», точка в числах, как `itog/TSELI.csv`): id (`full`, `test2019`, `full_plus`, `harj_k14_full`, `harj_2019_otdelno`), h, value, source. Цели — только отсюда, не из кода.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from . import st30_pravilo as R
from .otchet_tablicy import to_csv

HEAD = ["h", "stupen", "rol", "gruppa", "konstr"]
ROLES = ("vybor", "ryadom", "spravka")
GOAL_IDS = ("full", "test2019", "full_plus", "harj_k14_full", "harj_2019_otdelno")
H_ALL = (1, 5, 22)


class Refusal(Exception):
    """Отказ до первой записи: файлы круга или готовность не годятся; попытки и просмотры не записаны."""


def read_candidates(path: Path) -> list:
    """Строки файла кандидатов: словари с h (int) и текстовыми полями; нет файла — Refusal."""
    if not path.exists():
        raise Refusal(f"нет файла кандидатов {path}")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    return [{**r, "h": int(r["h"])} for r in rows]


def validate(rows: list, krug: int, stages: dict) -> None:
    """Формат, роли, горизонты ступеней (`stages` {ступень: {"hs": …}}), правило круга; неготового не касается."""
    if krug not in R.RULES:
        raise Refusal(f"для круга {krug} нет правила выбора (st30_pravilo.RULES)")
    if not rows:
        raise Refusal("файл кандидатов пуст")
    seen, bad = set(), []
    for r in rows:
        k = (r["h"], r["stupen"])
        if r["rol"] not in ROLES or k in seen or r["stupen"] not in stages or r["h"] not in stages[r["stupen"]]["hs"]:
            bad.append(f"h{r['h']} {r['stupen']} ({r['rol']})")
        if r["rol"] == "vybor" and not (r["gruppa"] and r["konstr"]):
            bad.append(f"h{r['h']} {r['stupen']}: у строки выбора нет gruppa / konstr")
        seen.add(k)
    if bad:
        raise Refusal("в файле кандидатов: " + "; ".join(bad) + " — роль, повтор, неизвестная ступень или горизонт без ячеек")
    if not any(r["rol"] == "vybor" for r in rows) or {r["h"] for r in rows if r["rol"] == "vybor"} != set(H_ALL):
        raise Refusal("в выборе должны быть пары на всех трёх горизонтах")


def read_goals(path: Path) -> dict:
    """{(id, h): значение}; обязательны full и test2019 на h1, h5, h22 и дополнительные full_plus на h5, h22 (круг 8 и 9)."""
    if not path.exists():
        raise Refusal(f"нет файла целей {path}")
    with open(path, newline="", encoding="utf-8") as f:
        g = {(r["id"], int(r["h"])): float(r["value"]) for r in csv.DictReader(f)}
    need = [(i, h) for i in ("full", "test2019") for h in H_ALL] + [("full_plus", 5), ("full_plus", 22), *[(i, h) for i in GOAL_IDS[3:] for h in H_ALL]]
    miss = [k for k in need if k not in g]
    if miss:
        raise Refusal(f"в файле целей нет {miss}")
    return g


def check_goals(goals: dict, tseli: dict) -> None:
    """Шесть целей файла = `itog/TSELI.csv` ({(окно, h): значение}); расхождение — Refusal (до записи)."""
    bad = [k for k, v in tseli.items() if goals.get(k) != v]
    if bad:
        raise Refusal(f"цели файла круга расходятся с TSELI.csv: {bad}")


def candidates_k8() -> list:
    """Кандидаты круга 8: выбор — T12_25k12, T12_25kp12 (h1), T12_25kv100, T12_25kpv100 (h5, h22); рядом — T25ku25, T25kpu25 (h5; на h22 ячеек нет: IRAO, MTSS якоря 2017 не построены) и
    T12_25k12 / T12_25kp12 на h5 как основа; справка — T25k_0, T25kp_0."""
    out = []
    for h in H_ALL:
        for x in ("k", "kp"):
            out.append((h, f"T12_25{x}12" if h == 1 else f"T12_25{x}v100", "vybor", x, "12" if h == 1 else "v100"))
            if h == 5:
                out += [(h, f"T25{x}u25", "ryadom", x, "u25"), (h, f"T12_25{x}12", "ryadom", x, "12")]
            out.append((h, f"T25{x}_0", "spravka", x, "0"))
    return [dict(zip(HEAD, [str(v) for v in r])) for r in out]


def candidates_k9() -> list:
    """Кандидаты круга 9 (карточка п. 4–5): выбор — `T12_26szv100` (h1, h5, h22) и `T12_26sz12` (h1; на h5 и h22 — «рядом»: там одна конструкция v100) для s ∈ {k, g}, z ∈ {q, c}; группа — «s·z»;
    рядом — `T26szu25` (h5, h22); справка — `T26k_0`, `T26g_0`, `T26m_0` (группа — опора). Пара (ступень, форма) — попытка, роль на число попыток не влияет."""
    out = []
    for h in H_ALL:
        for s in ("k", "g"):
            for z in ("q", "c"):
                g = f"{s}·{z}"
                out.append((h, f"T12_26{s}{z}v100", "vybor", g, "v100"))
                out.append((h, f"T12_26{s}{z}12", "vybor" if h == 1 else "ryadom", g, "12"))
                if h != 1:
                    out.append((h, f"T26{s}{z}u25", "ryadom", g, "u25"))
        out += [(h, f"T26{s}_0", "spravka", s, "0") for s in ("k", "g", "m")]
    return [dict(zip(HEAD, [str(v) for v in r])) for r in out]


OPORY_K10 = tuple(f"l{a}{b}{c}" for a in "0sp" for b in ("62", "e") for c in "kg") + ("st",)  # 12 опор карточки круга 10 и справка `st`
OPORA_WITH_TREES = re.compile(r"l[0sp]62[kg]")  # в выбор входят шесть с окном 62
CHOICE = re.compile(r"для деревьев выбрана\s*[:;,]\s*\"?([^\s\",;]+)\"?")


def read_opora_choice(path: Path) -> str:
    """Опора o* из `krug_10/OPORY_K10_dev.csv` — строка «для деревьев выбрана: <имя>»; имя — одна из шести с окном 62 (`st` в выбор не входит); нет файла, строки или имя иное — Refusal."""
    if not path.exists():
        raise Refusal(f"нет файла {path}: опора для деревьев круга 10 не названа")
    m = CHOICE.search(path.read_text(encoding="utf-8"))
    if m is None or not OPORA_WITH_TREES.fullmatch(m.group(1)):
        raise Refusal(f"{path.name}: нет строки «для деревьев выбрана: <имя>» с одной из шести опор окна 62 (l[0sp]62[kg])")
    return m.group(1)


def opora_of_circle(krug_dir: Path, krug: int):
    """Опора o* круга с правилом `fixed_opora` (круг 10) из его `OPORY_K10_dev.csv`; у прочих кругов — None."""
    return read_opora_choice(krug_dir / "OPORY_K10_dev.csv") if R.RULES.get(krug, {}).get("fixed_opora") else None


def check_fixed_opora(rows: list, opora) -> None:
    """Круг с одной опорой: в роли `vybor` — только пары опоры o* (иначе Refusal до записи: `st` и другие опоры в выбор не входят)."""
    bad = [f"h{r['h']} {r['stupen']}" for r in rows if opora and r["rol"] == "vybor" and r["gruppa"] != opora]
    if bad:
        raise Refusal(f"в выборе пары не опоры {opora}: {', '.join(bad[:4])}")


def candidates_k10(opora: str, oporas: tuple = OPORY_K10) -> list:
    """Кандидаты круга 10 (карточка п. 3–4): на o* — `T12_27o*v100` (выбор, h1, h5, h22), `T12_27o*12` (выбор на h1; на h5, h22 — рядом), `T27o*u25` (рядом, h5, h22); на `st` — те же три ступени «рядом»
    (в выбор не входит); справка `T27o_0` — для каждой опоры. Группа — имя опоры. Имена ступеней — по карточке: `T27<опора>_0`, `T12_27<опора>12`, `T12_27<опора>v100`, `T27<опора>u25`."""
    if not OPORA_WITH_TREES.fullmatch(opora):
        raise Refusal(f"опора {opora} не из шести с окном 62")
    out = []
    for h in H_ALL:
        for o in (opora, "st"):
            star = o == opora
            out.append((h, f"T12_27{o}v100", "vybor" if star else "ryadom", o, "v100"))
            out.append((h, f"T12_27{o}12", "vybor" if star and h == 1 else "ryadom", o, "12"))
            if h != 1:
                out.append((h, f"T27{o}u25", "ryadom", o, "u25"))
        out += [(h, f"T27{o}_0", "spravka", o, "0") for o in oporas]
    return [dict(zip(HEAD, [str(v) for v in r])) for r in out]


def csv_text(rows: list) -> str:
    return to_csv(HEAD, [[r[k] for k in HEAD] for r in rows])
