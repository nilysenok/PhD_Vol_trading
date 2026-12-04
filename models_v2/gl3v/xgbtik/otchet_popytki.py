"""Попытки открытия full: POPYTKI.csv и PROSMOTRY.csv (только дополняются), готовность ячеек, sha входов и кода, контекст путей.

Разделитель файлов круга — «;» (числа с запятой). Попытка = пара (ступень, форма), впервые открытая на full (карточка п. 0.10);
повторный просмотр пары попыткой не считается и пишется в PROSMOTRY.csv. Готовность проверяется по файлам ячеек (parquet и json
с ключом), прогнозы не читаются.
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from models_v2.gl3v.common import data

from . import store
from .consts import ANCHORS, CELLS, DOC, HORIZONS, MATRIX, ROOT, SETKA, STAGES
from .otchet_metrika import FORMS

POPYTKI_HEAD = ["popytka", "krug", "stupen", "forma", "data_vremya", "okna_otkryty", "sha_vhodov", "sha_koda", "reshenie_vladeltsa"]
PROSMOTRY_HEAD = ["data_vremya", "krug", "stupen", "forma", "okna_otkryty", "reshenie_vladeltsa", "primechanie"]
OPENED = "full 2017-2025; 2019"
FMT = "%d.%m.%Y %H:%M:%S"


def _shas() -> tuple:
    inp = hashlib.sha256((store.sha_file(MATRIX) + store.sha_file(SETKA)).encode()).hexdigest()
    return inp, store.code_sha()


@dataclass
class Ctx:
    cells: Path = CELLS
    doc: Path = DOC
    tseli: Path = ROOT / "docs/plany/xgb/itog/TSELI.csv"
    s2itog: Path = ROOT / "docs/plany/xgb/spec/S2_ITOG.csv"
    now: callable = field(default=datetime.now)
    shas: callable = field(default=_shas)
    s2_2019: Path = ROOT / "docs/plany/xgb/spec/S2_2019.csv"
    s2_gody: Path = ROOT / "docs/plany/xgb/spec/S2_GODY.csv"
    s2_bumagi: Path = ROOT / "docs/plany/xgb/spec/S2_BUMAGI.csv"

    @property
    def popytki(self) -> Path:
        return self.doc / "POPYTKI.csv"

    @property
    def prosmotry(self) -> Path:
        return self.doc / "PROSMOTRY.csv"

    def krug_dir(self, n: int) -> Path:
        return self.doc / f"krug_{n}"


def read_table(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def append_rows(path: Path, head: list, rows: list) -> None:
    """Только дополнение: заголовок пишется при создании файла; старые строки не переписываются."""
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";", lineterminator="\n")
        if new:
            w.writerow(head)
        w.writerows([[r[k] for k in head] for r in rows])


def ready(stage: str, root: Path) -> tuple:
    """(готово ячеек, нужно ячеек): ячейка готова, если есть parquet и json с ключом; прогнозы не читаются."""
    names = ["ALL"] if STAGES[stage][1] else list(data.TICKERS)
    need = len(names) * len(HORIZONS) * len(ANCHORS)
    ok = 0
    for t in names:
        for h in HORIZONS:
            for y in ANCHORS:
                pq, js = store.paths(stage, t, h, y, root)
                ok += int(pq.exists() and js.exists() and '"key"' in js.read_text())
    return ok, need


def register(ctx: Ctx, stages: list, krug: int, da: str) -> tuple:
    """Дописывает попытки новым парам (ступень, форма) и повторные просмотры старым; возвращает (новые строки, повторы)."""
    old = read_table(ctx.popytki)
    seen = {(r["stupen"], r["forma"]) for r in old}
    stamp = f"{ctx.now():{FMT}}"
    sha_in, sha_code = ctx.shas()
    new, rep = [], []
    for st in stages:
        for f in FORMS:
            if (st, f) in seen:
                rep.append({"data_vremya": stamp, "krug": krug, "stupen": st, "forma": f, "okna_otkryty": OPENED,
                            "reshenie_vladeltsa": da, "primechanie": "повторный просмотр"})
            else:
                new.append({"popytka": len(old) + len(new) + 1, "krug": krug, "stupen": st, "forma": f, "data_vremya": stamp,
                            "okna_otkryty": OPENED, "sha_vhodov": sha_in, "sha_koda": sha_code, "reshenie_vladeltsa": da})
    if new:
        append_rows(ctx.popytki, POPYTKI_HEAD, new)
    if rep:
        append_rows(ctx.prosmotry, PROSMOTRY_HEAD, rep)
    return new, rep


def counts(ctx: Ctx, krug: int) -> dict:
    """Попытки (строки POPYTKI), повторные просмотры и запуски открытия (разные метки времени) до круга `krug` включительно."""
    pop = [r for r in read_table(ctx.popytki) if int(r["krug"]) <= krug]
    rep = [r for r in read_table(ctx.prosmotry) if int(r["krug"]) <= krug]
    launches = {r["data_vremya"] for r in pop} | {r["data_vremya"] for r in rep}
    return {"popytki": len(pop), "povtory": len(rep), "zapuski": len(launches), "pop": pop,
            "stupeni": list(dict.fromkeys(r["stupen"] for r in pop))}
