"""HARJ-POD: «подводка» HAR-J к целям владельца (блок 4, `docs/plany/harj/ZHURNAL.md`): клетка круга, цели, планки, пути и sha. Карточка круга — `docs/plany/harj/POD/K<N>/KLETKI.csv` + `KARTOCHKA.md`,
пишет дирижёр ДО счёта. Определения модели — карточки кругов 3–5; чужие пакеты (`harj_k3`, `t1`) только импортируются. Допустимые имена скачков — в `README.md` пакета."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from models_v2.gl3v.harj_k3 import k3_spec as S3
from models_v2.gl3v.t1 import feat

ROOT = S3.ROOT
PKG = Path(__file__).parent
TEAM = "HARJ"
TICKERS, HORIZONS, LAST_DATE, N_MIN, EPS = S3.TICKERS, S3.HORIZONS, S3.LAST_DATE, S3.N_MIN, S3.EPS
DEV_YEARS, FULL_YEARS = S3.DEV_YEARS, S3.FULL_YEARS
FULL_GOAL, TEST_GOAL = S3.TARGET, S3.GOAL_2019  # full 0,480; 0,740; 0,900 · тест 2019 0,297; 0,413; 0,456
BANDS = (5.0, 3.0, 2.0)  # планки 1–3: D ≤ 5 / 3 / 2 %
EQ_PP, SECOND_PP = 0.1, 0.5  # равенство D — разница меньше 0,1 п.п. (тогда R); вторая картина — если ближе основной больше чем на 0,5 п.п.
TEST_YEAR, VAL_YEAR = 2019, 2018
TRAIN_START, TRAIN_END = "2014-01-01", "2017-12-31"  # отдельный прогон 2019: дата пары и дата цели
DOCS_BASE = ROOT / "docs/plany/harj/POD"
OUT_BASE = ROOT / "data/regen/gl3v/HARJ/POD"
REGISTRY = None  # None — боевой реестр; тесты подменяют путь
ALIAS = {"J": "jump", "ann": "jump_annualized", "lag1": "jump_lag1", "lag5": "jump_lag5", "lag22": "jump_lag22"}
FIELDS = ("id", "forma", "skachki", "okna", "okno_let", "pereocenka")  # + необязательное `istochnik` (K3 | K4 | K5: готовые ряды dev и full)
SOURCES = {"K3", "K4", "K5"}


def die(msg: str):
    raise SystemExit(msg)


@dataclass(frozen=True)
class Cell:
    id: str
    lam: float  # 0 — логарифмы, 0 < λ ≤ 1 — степень
    jcols: tuple  # столбцы скачков в порядке данных
    nov: bool  # непересекающиеся окна компонент
    okno_let: float | None  # None — расширяющееся
    pereocenka: int  # месяцев между переоценками: 12 | 6 | 3
    istochnik: str = ""

    @property
    def nj(self) -> int:
        return len(self.jcols)

    @property
    def param(self) -> int:
        return 4 + self.nj

    @property
    def win_rows(self) -> int:
        """Строки окна, которые задевает дефектный день: 23 при лаге 22 скачков, иначе 22 (правило движка)."""
        return 23 if "jump_lag22" in self.jcols else 22

    mean = False  # цель — RV дня t + h (для `harj_k3.defect_flags`)

    @property
    def t2019_id(self) -> str:
        return self.id + ".T2019"

    @property
    def fields(self) -> tuple:
        return (self.lam, self.jcols, self.nov, self.okno_let, self.pereocenka)

    @property
    def what(self) -> str:
        w = "расширяющееся" if self.okno_let is None else f"{self.okno_let:g} л."
        return f"λ={self.lam:g}, скачки {'+'.join(self.jcols) or 'нет'}, " + ("непересекающиеся" if self.nov else "пересекающиеся") + f" окна, окно {w}, переоценка {self.pereocenka} мес."


def parse_jumps(s: str) -> tuple:
    s = s.strip()
    names = list(feat.JB) if s == "5" else ["jump"] if s == "1" else [] if s == "0" else [ALIAS.get(x.strip(), x.strip()) for x in re.split(r"[,+;]", s) if x.strip()]
    bad = [x for x in names if x not in feat.JB]
    if bad or len(set(names)) != len(names) or (not names and s != "0"):
        die(f"skachki {s!r}: допустимы 5, 1, 0 или имена из {sorted(ALIAS)}")
    return tuple(c for c in feat.JB if c in names)


def parse_cell(r: dict) -> Cell:
    try:
        lam = float(r["forma"])
    except ValueError:
        die(f"{r['id']}: forma {r['forma']!r} не число")
    if not 0 <= lam <= 1:
        die(f"{r['id']}: forma {lam} вне [0, 1]")
    if r["okna"] not in ("per", "nep"):
        die(f"{r['id']}: okna {r['okna']!r}: per | nep")
    if r["okno_let"] == "ras":
        win = None
    else:
        win = float(r["okno_let"])
        if win <= 0 or abs(win * 2 - round(win * 2)) > 1e-9:
            die(f"{r['id']}: okno_let {win}: шаг 0,5 года или ras")
    if r["pereocenka"] not in ("12", "6", "3"):
        die(f"{r['id']}: pereocenka {r['pereocenka']!r}: 12 | 6 | 3")
    src = (r.get("istochnik") or "").strip()
    if src and src not in SOURCES:
        die(f"{r['id']}: istochnik {src!r}: {sorted(SOURCES)}")
    return Cell(r["id"].strip(), lam, parse_jumps(r["skachki"]), r["okna"] == "nep", win, int(r["pereocenka"]), src)


def docs(n: int) -> Path:
    return DOCS_BASE / f"K{n}"


def out(n: int) -> Path:
    return OUT_BASE / f"K{n}"


def read_cells(n: int) -> tuple:
    f = docs(n) / "KLETKI.csv"
    if not f.exists() or not (docs(n) / "KARTOCHKA.md").exists():
        die(f"карточка круга {n} не записана (KLETKI.csv и KARTOCHKA.md)")
    with open(f, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        if [c for c in FIELDS if c not in (rd.fieldnames or [])]:
            die(f"KLETKI.csv: нужны поля {FIELDS}")
        cells = tuple(parse_cell(r) for r in rd)
    ids = [c.id for c in cells]
    if not cells or len(set(ids)) != len(ids) or any(i.endswith(".T2019") for i in ids):
        die("KLETKI.csv: пусто, повтор id или id с суффиксом .T2019")
    return cells


def pairs(cells) -> list:
    """Все пары карточки: (id, h) клеток без готовых рядов и (id.T2019, h) всех клеток — отбор реестра идёт ТОЛЬКО по этому множеству."""
    return [(c.id, h) for c in cells if not c.istochnik for h in HORIZONS] + [(c.t2019_id, h) for c in cells for h in HORIZONS]


def card_sha(n: int) -> str:
    hh = hashlib.sha256()
    for name in ("KLETKI.csv", "KARTOCHKA.md"):
        hh.update(name.encode() + b":" + (docs(n) / name).read_bytes())
    return hh.hexdigest()


def code_files() -> list:
    return [PKG / "pd_spec.py", PKG / "pd_dvizhok.py", PKG / "pd_metr.py", PKG / "pd_vybor.py", S3.PKG / "k3_dvizhok.py"]


def code_sha() -> str:
    hh = hashlib.sha256()
    for p in code_files():
        hh.update(p.name.encode() + b":" + p.read_bytes())
    return hh.hexdigest()


def params_sha(c: Cell, h: int, test: bool = False) -> str:
    d = {"id": c.t2019_id if test else c.id, "h": h, "fields": list(c.fields), "per_ticker": True, "n_min": N_MIN, "test2019": [TRAIN_START, TRAIN_END, TEST_YEAR] if test else None}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def series_path(c: Cell, h: int, scope: str, n: int) -> Path:
    """Готовые ряды клетки (istochnik) — `data/regen/gl3v/HARJ/<K>/`, новые — каталог круга."""
    base = ROOT / "data/regen/gl3v/HARJ" / c.istochnik if c.istochnik else out(n)
    return base / f"{c.id}.h{h}.{scope}.parquet"


def test_path(c: Cell, h: int, n: int) -> Path:
    return out(n) / f"{c.t2019_id}_h{h}.parquet"


def inputs_sha() -> str:
    return S3.inputs_sha()
