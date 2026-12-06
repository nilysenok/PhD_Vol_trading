"""HARJ-CENTR: клетка центрирования вокруг K11.Jl15 (блок 8 владельца, `docs/plany/harj/ZHURNAL.md`; карточка круга — `docs/plany/harj/CENTR/K<N>/KARTOCHKA.md`, пишет дирижёр ДО счёта). Четыре оси владельца:
степень формы `forma` (0 < λ ≤ 1), лаги скачка `lagi` (любые целые 1…22; J_t есть всегда), окно оценки `okno_mes` (месяцы, целое), множитель `k_up` к верхней границе фильтра (в шкале формы; 1 — базовая).
Остальное — как у K11.Jl15: МНК по бумаге, пересекающиеся окна компонент, переоценка раз в год, порог 250 пар. Движок `harj_pod` и `harj_k3` только импортируются (не правятся): пять их файлов входят в `code_sha`."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from models_v2.gl3v.harj_gl3 import g3_konst as K
from models_v2.gl3v.harj_k3 import k3_spec as S3
from models_v2.gl3v.harj_pod import pd_spec as P

ROOT = P.ROOT
PKG = Path(__file__).parent
DOCS = ROOT / "docs/plany/harj/CENTR"
OUT = ROOT / "data/regen/gl3v/HARJ/CENTR"
POD_SCHET = ROOT / "docs/plany/harj/POD/SCHET.json"
POD_REF = P.OUT_BASE / "K11"  # готовые ряды K11.Jl15 (контроль воспроизведения)
POD_STUPENI = ROOT / "docs/plany/harj/POD/K11/STUPENI.csv"
TEAM = "HARJ-CENTR"
HORIZONS, TICKERS, N_MIN, EPS = P.HORIZONS, P.TICKERS, P.N_MIN, P.EPS
FULL_GOAL, TEST_GOAL = P.FULL_GOAL, P.TEST_GOAL
LIMIT = K.LIMIT  # 03.02.2026: позже — отложенная выборка
LAGS = tuple(range(1, 23))  # допустимые лаги скачка клетки: любые целые 1…22 (пул соседей — отдельная константа `ct_sosedi.LAGS_SOSEDI`)
KUP_ROW = (0.8, 0.9, 1.0, 1.05, 1.1, 1.25, 1.5)  # ряд соседних значений k_up
BASE_KEY = (0.625, (1, 5), 66, 1.0)  # K11.Jl15
BASE_ID = "K11.Jl15"
FIELDS = ("id", "forma", "lagi", "okno_mes", "k_up")
COUNT_MODULES = ("ct_spec", "ct_dvizhok", "ct_metr", "ct_ohrana", "ct_reestr", "ct_reg", "ct_shagi")  # счётные модули пакета (код `code_sha`); тексты выходов, развёртка сетки, соседи, сверка и команды — не счётные
ID_RE = re.compile(r"^K(\d+)\.L(\d+)\.J([0-9]+(?:-[0-9]+)*)\.W(\d+)\.U(\d+)$")


def die(msg: str):
    raise SystemExit(msg)


@dataclass(frozen=True)
class Kl:
    id: str
    forma: float
    lagi: tuple
    okno_mes: int
    k_up: float

    nov = False  # окна компонент пересекающиеся (как у K11.Jl15)
    pereocenka = 12
    istochnik = ""
    mean = False  # цель — RV дня t + h (для `harj_k3.defect_flags`)

    @property
    def lam(self) -> float:
        return self.forma

    @property
    def okno_let(self) -> float:
        return self.okno_mes / 12  # движок считает окно в месяцах `int(round(12 * okno_let))`

    @property
    def jcols(self) -> tuple:
        return ("jump",) + tuple(f"jump_lag{k}" for k in self.lagi)

    @property
    def param(self) -> int:
        return 4 + len(self.jcols)  # константа, три окна RV, J_t и лаги

    @property
    def win_rows(self) -> int:
        """Строки окна, которые задевает дефектный день: 22; лаг k шире окна — k + 1 (лаг 22 → 23, как `pd_spec.Cell.win_rows`)."""
        return max(22, max(self.lagi, default=0) + 1)

    @property
    def t2019_id(self) -> str:
        return self.id + ".T2019"

    @property
    def fields(self) -> tuple:
        return (self.forma, self.lagi, self.okno_mes, self.k_up)

    @property
    def key(self) -> tuple:
        return self.fields


def spec_str(forma: float, lagi: tuple, okno: int, k_up: float) -> str:
    return f"L{round(forma * 10000):04d}.J{'-'.join(map(str, lagi)) or '0'}.W{okno}.U{round(k_up * 100):03d}"


def make_id(n: int, forma: float, lagi: tuple, okno: int, k_up: float) -> str:
    if abs(forma * 10000 - round(forma * 10000)) > 1e-6 or abs(k_up * 100 - round(k_up * 100)) > 1e-6:
        die(f"forma {forma} или k_up {k_up} не представимы в id (4 знака и 2 знака)")
    return f"K{n}.{spec_str(forma, lagi, okno, k_up)}"


def check_cell(c: Kl) -> Kl:
    if not 0 < c.forma <= 1:
        die(f"{c.id}: forma {c.forma} вне (0, 1]")
    if list(c.lagi) != sorted(set(c.lagi)) or any(type(k) is not int or k not in LAGS for k in c.lagi):
        die(f"{c.id}: lagi {c.lagi}: допустимы неповторяющиеся целые лаги {LAGS[0]}…{LAGS[-1]} по возрастанию")
    if not isinstance(c.okno_mes, int) or c.okno_mes < 1:
        die(f"{c.id}: okno_mes {c.okno_mes!r}: целое число месяцев ≥ 1")
    if not c.k_up > 0 or c.k_up == float("inf"):
        die(f"{c.id}: k_up {c.k_up} не положительное конечное")
    return c


def parse_cell(r: dict, n: int) -> Kl:
    try:
        forma, okno, k_up = float(r["forma"]), int(r["okno_mes"]), float(r["k_up"])
        lagi = tuple(int(x) for x in r["lagi"].split("-")) if r["lagi"].strip() else ()
    except ValueError:
        die(f"{r.get('id')}: поля клетки не разобраны: {r}")
    c = check_cell(Kl(r["id"].strip(), forma, lagi, okno, k_up))
    if c.id != make_id(n, forma, lagi, okno, k_up):
        die(f"{c.id}: id не равен id из полей ({make_id(n, forma, lagi, okno, k_up)})")
    return c


def key_of_id(cid: str) -> tuple:
    """Ключ (forma, lagi, okno, k_up) из id клетки; K11.Jl15 — базовая."""
    if cid == BASE_ID:
        return BASE_KEY
    m = ID_RE.match(cid)
    if not m:
        die(f"id {cid!r}: ожидается K<N>.L<forma>.J<лаги>.W<окно>.U<k_up> или {BASE_ID}")
    lagi = () if m[3] == "0" else tuple(int(x) for x in m[3].split("-"))
    return (int(m[2]) / 10000, lagi, int(m[4]), int(m[5]) / 100)


def docs(n: int) -> Path:
    return DOCS / f"K{n}"


def out(n: int) -> Path:
    return OUT / f"K{n}"


def kletki_text(cells) -> str:
    """Детерминированный текст KLETKI.csv (поля `FIELDS`; числа — `repr`)."""
    lines = [",".join(FIELDS)] + [f"{c.id},{c.forma!r},{'-'.join(map(str, c.lagi))},{c.okno_mes},{c.k_up!r}" for c in cells]
    return "\n".join(lines) + "\n"


def read_cells(n: int) -> tuple:
    f = docs(n) / "KLETKI.csv"
    if not f.exists() or not (docs(n) / "KARTOCHKA.md").exists() or not (docs(n) / "SETKA.json").exists():
        die(f"карточка круга {n} не записана (KARTOCHKA.md, SETKA.json, KLETKI.csv)")
    with open(f, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        if list(rd.fieldnames or []) != list(FIELDS):
            die(f"KLETKI.csv: нужны поля {FIELDS}")
        cells = tuple(parse_cell(r, n) for r in rd)
    ids = [c.id for c in cells]
    if not cells or len(set(ids)) != len(ids) or len({c.key for c in cells}) != len(cells):
        die("KLETKI.csv: пусто или повтор id / клетки")
    return cells


def pairs(cells) -> list:
    """Все пары карточки: (id, h) и (id.T2019, h) — отбор реестра идёт только по этому множеству."""
    return [(c.id, h) for c in cells for h in HORIZONS] + [(c.t2019_id, h) for c in cells for h in HORIZONS]


def card_sha(n: int) -> str:
    hh = hashlib.sha256()
    for name in ("KLETKI.csv", "KARTOCHKA.md", "SETKA.json"):
        hh.update(name.encode() + b":" + (docs(n) / name).read_bytes())
    return hh.hexdigest()


def code_files() -> list:
    """Счётные модули пакета и пять файлов движка (`harj_pod`: spec, dvizhok, metr, vybor; `harj_k3`: dvizhok)."""
    return [PKG / f"{m}.py" for m in COUNT_MODULES] + [P.PKG / f"pd_{x}.py" for x in ("spec", "dvizhok", "metr", "vybor")] + [S3.PKG / "k3_dvizhok.py"]


def code_sha() -> str:
    hh = hashlib.sha256()
    for p in code_files():
        hh.update(p.name.encode() + b":" + p.read_bytes())
    return hh.hexdigest()


def params_sha(c: Kl, h: int, test: bool = False) -> str:
    d = {"id": c.t2019_id if test else c.id, "h": h, "fields": [c.forma, list(c.lagi), c.okno_mes, c.k_up], "per_ticker": True, "n_min": N_MIN,
         "test2019": [P.TRAIN_START, P.TRAIN_END, P.TEST_YEAR] if test else None}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def series_path(c: Kl, h: int, scope: str, n: int) -> Path:
    return out(n) / f"{c.id}.h{h}.{scope}.parquet"


def test_path(c: Kl, h: int, n: int) -> Path:
    return out(n) / f"{c.t2019_id}_h{h}.parquet"


def inputs_sha() -> str:
    return S3.inputs_sha()


def default_cell(n: int = 0) -> Kl:
    """Клетка по умолчанию (0,625; 1-5; 66; 1,0) = K11.Jl15; id — `K11.Jl15` при n = 0, иначе id круга."""
    f, lagi, w, k = BASE_KEY
    return Kl(BASE_ID if n == 0 else make_id(n, f, lagi, w, k), f, lagi, w, k)


def pod_start() -> dict:
    """Начало счётчиков — `POD/SCHET.json` (full 330, тест 2019 207 актов, 204 уникальные пары); сам файл не меняется."""
    s = json.loads(POD_SCHET.read_text(encoding="utf-8"))
    return {"full": int(s["full"]), "t2019": int(s["t2019"]), "pary_t2019_unikalnyh": len(set(s["pary_t2019"])), "pod_schet_sha256": hashlib.sha256(POD_SCHET.read_bytes()).hexdigest()}
