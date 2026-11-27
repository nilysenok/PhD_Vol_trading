"""Манифесты заморозки FIX_h<h>.json и новые независимые проверки (Р3-K-SV; толкования (28), (37)).

Статус «зафиксирован (FIX_h<h>, коммит …)» и ячейка «Простая версия» читаются из манифеста; «ждёт проверки» и «нет строки с этим рядом»
снимаются там, где строка проверки теперь есть (VERIFY_KAL3.md, VERIFY_T3H.md, VERIFY_R3_H1.md).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import NamedTuple

from .ext import DASH, f3, kl

FIX_DIR = "docs/otchety/gl3v/FIX"
MODELS_FIX = ("HAR-J", "XGBoost", "LightGBM")
HS = (1, 5, 22)
TOL = 6e-5  # манифест печатает 4 знака
CURRENT_FIX = {("LightGBM", 1)}  # текущий результат — рекомендованная версия манифеста: ряда нет в M17_ALL.csv (T3c5.F2f)
REQ = ("model", "role", "series_id", "kl", "n_inputs", "m17_full_cal", "m17_full_raw", "recommended", "numbers", "problems")


class V(NamedTuple):
    role: str
    sid: str
    kl: str
    inputs: str
    raw: float  # М17 full без поправки (полная точность)
    cal: float  # М17 full с поправкой
    d1: float  # D1 full без поправки
    rec: bool


class Man(NamedTuple):
    h: int
    commit: str
    vs: tuple

    @property
    def rec(self) -> V:
        return next(v for v in self.vs if v.rec)


class Ov(NamedTuple):
    """Подмена ячеек строки: ряд и текущий результат, «С калибровкой», «Простая версия», статус завершения, дописка к проверке."""
    key: str | None = None
    cur: object = None
    cal: str | None = None
    simple: str | None = None
    sid: str | None = None
    shown: str = ""
    note: str = ""


def f4(x) -> str:
    return f"{x:.4f}".replace(".", ",")


def _label(role: str) -> str:
    return {"exact": "точная", "simple": "простая"}.get(role, role.removeprefix("extra:"))


def parse_manifest(d: dict, h: int, name: str) -> tuple[dict, list]:
    probs, by = [], {}
    if d.get("h") != h:
        probs.append(f"{name}: h {d.get('h')} вместо {h}")
    commit = str(d.get("commit", ""))
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        probs.append(f"{name}: нет коммита (40 hex)")
    for v in d.get("versions", []):
        miss = [k for k in REQ if k not in v]
        if miss:
            probs.append(f"{name}: в версии {v.get('series_id')} нет полей {miss}")
            continue
        nm = v["numbers"]
        extra = v["role"].startswith("extra:")  # справочные строки (например «КЛ перенесена») замечаний и D1 могут не иметь
        if v["problems"] and not extra:
            probs.append(f"{name}: {v['series_id']}: замечания манифеста {v['problems']}")
        for a, b in (("m17_full_raw", "m17_full_raw"), ("m17_full", "m17_full_cal")):
            if not isinstance(nm.get(a), (int, float)) or abs(nm[a] - v[b]) > TOL:
                probs.append(f"{name}: {v['series_id']}: numbers.{a} {nm.get(a)} ≠ {b} {v[b]}")
        d1 = nm.get("d1_full_raw")
        if not isinstance(d1, (int, float)):
            d1 = float("nan")
            if not extra:
                probs.append(f"{name}: {v['series_id']}: нет numbers.d1_full_raw")
        by.setdefault(v["model"], []).append(V(v["role"], v["series_id"], v["kl"], str(int(v["n_inputs"])), nm["m17_full_raw"], nm["m17_full"],
                                               d1, bool(v["recommended"])))
    for m in MODELS_FIX:
        n = sum(x.rec for x in by.get(m, []))
        if n != 1:
            probs.append(f"{name}: {m}: рекомендованных версий {n}, нужна одна")
    return {m: Man(h, commit, tuple(by[m])) for m in MODELS_FIX if by.get(m)}, probs


def read_manifests(root: Path) -> tuple[dict, list, list]:
    """(модель, h) -> Man по `FIX/FIX_h<h>.json` (нет файла — нет ключа); отказы; файлы."""
    out, probs, files = {}, [], []
    for h in HS:
        p = root / FIX_DIR / f"FIX_h{h}.json"
        if not p.is_file():
            continue
        files.append(p)
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except ValueError as e:
            probs.append(f"FIX_h{h}.json: не разобран ({e})")
            continue
        mans, pr = parse_manifest(d, h, f"FIX_h{h}.json")
        out.update({(m, h): x for m, x in mans.items()})
        probs += pr
    return out, probs, files


def status(man: Man, target) -> str:
    ok = target is not None and man.rec.cal <= target
    return f"зафиксирован{', таргет достигнут' if ok else ''} (FIX_h{man.h}, коммит {man.commit[:8]})"


def _cell(man: Man) -> str:
    groups: dict = {}
    for v in man.vs:
        groups.setdefault((v.sid, v.kl, v.raw), []).append(v)
    out = []
    for g in sorted(groups.values(), key=lambda g: not any(v.rec for v in g)):
        v, labels = g[0], [_label(x.role) for x in g] + (["рекомендованная"] if any(x.rec for x in g) else [])
        cal = "поправка не принята (КЛ0)" if v.kl == "KL0" else f"с {kl(v.kl)}: {f3(v.cal)}"
        out.append(f"{', '.join(labels)}: {f3(v.raw)} ({v.sid}, входов {v.inputs}); {cal}")
    return " | ".join(out) + f" (FIX_h{man.h}.json)"


def overrides(m: str, h: int, target, src: dict, probs: list) -> Ov | None:
    if m == "Гибрид":
        from . import hyb
        return hyb.overrides(h, target, src, probs)
    man = src.get("frz", {}).get((m, h))
    if man is None:
        return None
    where, rec = f"{m} h={h}", man.rec
    for v in man.vs:
        cm = src["m17"].get((v.sid, h, "full"))
        if cm is not None and abs(cm.m17 - v.raw) > TOL:
            probs.append(f"{where}: манифест {v.sid}: М17 {v.raw:.6f} ≠ {cm.m17:.6f} в M17_ALL.csv")
    sid = rec.sid if rec.role == "simple" else None
    key = cur = cal = None
    if (m, h) in CURRENT_FIX:
        from .data import M
        key, cur = rec.sid, M(rec.raw, rec.d1, -1, float("nan"), "")
        how = "поправка не принята, КЛ0" if rec.kl == "KL0" else kl(rec.kl)
        cal = f"{f3(rec.cal)} ({how})" + ("" if target is None else " ≤ цели" if rec.cal <= target else " > цели")
    return Ov(key, cur, cal, _cell(man), sid, status(man, target))
