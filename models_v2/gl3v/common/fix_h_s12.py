"""Р9-R12: упрощения UPR8 как роль «простая / рекомендованная» самостоятельных моделей (толкование (134)); надстройка над `fix_h_r4`.

Пять версий: HAR-J h22 `UPR8.HJ22.N1`, XGBoost h1 `UPR8.XG1.I120`, XGBoost h5 `UPR8.XG5.I5`, XGBoost h22 `UPR8.XG22.L6`, LightGBM h5 `UPR8.LG5.GF175`. Ряды — `data/regen/gl3v/UPR8/`
(`UPR8.<клетка>.<шаг>_dev_s<зерно>.parquet` — dev 2017–2021, `…_add_s<зерно>.parquet` — добавка 2022–2025; КЛ — `kal.calc` по закрытым парам, как у версий R9), решения — `UPR8/decisions_<клетка>.json`,
вердикты — реестр `VERIFY_STATUS_ITOG.csv` (строка = id версии). Роли — `FIX/FIX_R12_SPEC.csv` (наложение на `FIX_R4_SPEC.csv`, `overlay`): «точная» по (126) не меняется, прежняя простая — отдельная строка.
Нет ряда на диске (HAR-J h22 N1: `VERIFY_UPR8` — «ряда на диске нет») — числа из решений, версия получает препятствие «нет файла ряда»: заморозка отказывает, ряд строит другой лист.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from ..m7z import frz
from . import fix_h_s2 as S2
from . import fix_h_src as S
from . import fix_h_ver as V

U8 = S.DATA / "UPR8"
SPEC12 = "FIX/FIX_R12_SPEC.csv"
PENDING = "ждёт проверки (R12)"
# id версии -> (клетка, шаг, КЛ, входов/параметров); входы — по `cx` решения: HAR-J — параметры (как у J1b), модели — входы
CELLS = {"UPR8.HJ22.N1": ("HJ22", "N1", "KL0", 20), "UPR8.XG1.I120": ("XG1", "I120", "KL1", 120), "UPR8.XG5.I5": ("XG5", "I5", "KL1", 5),
         "UPR8.XG22.L6": ("XG22", "L6", "KL0", 1), "UPR8.LG5.GF175": ("LG5", "GF175", "KL1", 15)}
IDS = tuple(CELLS)
HJ22_FILES = (U8 / "UPR8.HJ22.N1_dev.parquet", U8 / "UPR8.HJ22.N1_full.parquet")  # ожидаемые имена ряда N1 (его нет: `VERIFY_UPR8`); строит другой лист


def decisions(cell: str, docs: Path | None = None) -> dict:
    return json.loads(((Path(docs) if docs else S.DOCS) / f"UPR8/decisions_{cell}.json").read_text(encoding="utf-8"))


def step(sid: str, docs: Path | None = None) -> dict:
    cell, nm = CELLS[sid][:2]
    return next(s for s in decisions(cell, docs)["steps"] if s["id"] == sid and s["id"].endswith("." + nm))


def verify(sid: str, rows: list | None = None) -> dict:
    """Статус независимой проверки: реестр (строка = id версии, последняя главнее) → «ждёт проверки (R12)»."""
    st = V.registry_status(V.read_registry() if rows is None else rows, (sid,))
    st = st or {"status": PENDING, "refs": [f"нет строки {sid} в {V.REGISTRY.name}; числа — пересчёт из рядов"]}
    return {"raw": st, "kl": st, "required": st}


def accepted(docs: Path, h: int, sid: str) -> bool:
    """Решение (42) о принятии: `decisions_<клетка>.json` — победитель клетки и шаг с `verdict.accepted`."""
    cell = CELLS[sid][0]
    p = Path(docs) / f"UPR8/decisions_{cell}.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    return d.get("winner") == sid and any(s["id"] == sid and s["verdict"]["accepted"] is True for s in d["steps"])


def _stage(sid: str):
    """XGBoost / LightGBM: dev + добавка 2022–2025 по зёрнам из решения; КЛ версии — `kal.calc` по закрытым парам."""
    def run(h: int):
        import pandas as pd  # noqa: PLC0415

        from ..stat import series as sser  # noqa: PLC0415

        cell, nm, kl, n = CELLS[sid]
        seeds = step(sid)["cfg"]["seeds"]
        dev, add = [U8 / f"UPR8.{cell}.{nm}_dev_s{s}.parquet" for s in seeds], [U8 / f"UPR8.{cell}.{nm}_add_s{s}.parquet" for s in seeds]
        ok = all(p.exists() for p in dev + add)
        if not ok:
            return _from_decisions(sid), dev + add, n, f"числа из decisions_{cell}.json: файлов ряда нет", {}
        fr = {"dev": [sser.read_frame(p) for p in dev], "full": [pd.concat([sser.read_frame(a), sser.read_frame(b)], ignore_index=True) for a, b in zip(dev, add)]}
        res = {w: S2._checks(fr[w], h, kl, (w,))[w] for w in ("dev", "full")}
        fbw = {"dev": [[frz.rel(a)] for a in dev], "full": [[frz.rel(a), frz.rel(b)] for a, b in zip(dev, add)]}
        return res, dev + add, n, f"пересчёт из рядов {sid} (зёрна {', '.join(map(str, seeds))}, dev + добавка 2022–2025, {kl}{' — `kal.calc` по закрытым парам' if kl != 'KL0' else ''})", {"files_by_window": fbw}
    return run


def _from_decisions(sid: str) -> dict:
    """Числа версии без ряда на диске: М17 dev и full — из решения клетки, D1 нет (препятствие «нет файла ряда» остаётся)."""
    cell = CELLS[sid][0]
    m_dev, m_full = step(sid)["m17_dev"], decisions(cell)["full"]["m17_cand"]
    return {"dev": {"M17_KL0": m_dev, "D1_KL0": None, "M17": m_dev, "D1": None}, "full": {"M17_KL0": m_full, "D1_KL0": None, "M17": m_full, "D1": None}}


def _hj22(h: int):
    """HAR-J h22 N1 (КЛ0): оба окна — из ряда full, как `T1c10.J1b`; ряда нет — числа из решения."""
    n, src = CELLS["UPR8.HJ22.N1"][3], "пересчёт из ряда UPR8.HJ22.N1 (КЛ0: слоя калибровки нет; 3 наклона + 17 свободных членов)"
    if not all(p.exists() for p in HJ22_FILES):
        return _from_decisions("UPR8.HJ22.N1"), list(HJ22_FILES), n, "числа из decisions_HJ22.json: файлов ряда N1 нет (VERIFY_UPR8: «ряд N1 на диске нет»)", {}
    from ..stat import series as sser  # noqa: PLC0415

    fbw = {"dev": [[frz.rel(HJ22_FILES[0])]], "full": [[frz.rel(HJ22_FILES[1])]]}  # класс № 223 (а): окна читателя STAT — по файлам `_dev` / `_full`
    return S2._checks([sser.read_frame(HJ22_FILES[1])], h, "KL0"), list(HJ22_FILES), n, src, {"files_by_window": fbw}


NEW = {("UPR8.HJ22.N1", 22): _hj22, ("UPR8.XG1.I120", 1): _stage("UPR8.XG1.I120"), ("UPR8.XG5.I5", 5): _stage("UPR8.XG5.I5"),
       ("UPR8.XG22.L6", 22): _stage("UPR8.XG22.L6"), ("UPR8.LG5.GF175", 5): _stage("UPR8.LG5.GF175")}


def merge(docs: Path | None = None) -> int:
    """`--merge`: наложение `FIX_R12_SPEC.csv` записывается в `FIX_R4_SPEC.csv`, файл наложения удаляется (поведение плана не меняется: те же строки). Делает дирижёр после архива спецификации R11; наложения нет — отказ."""
    return merge_overlay(Path(docs) if docs else S.DOCS, SPEC12, overlay)


def merge_overlay(docs: Path, name: str, fn) -> int:
    """Общее слияние наложения `name` в `FIX_R4_SPEC.csv` функцией наложения `fn(rows, docs)` (R12, R13)."""
    p, o = docs / "FIX/FIX_R4_SPEC.csv", docs / name
    if not o.exists() or not p.exists():
        print(f"ОТКАЗ: нет {o.name if not o.exists() else p.name}, слияние не выполнено")
        return 2
    with open(p, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        head, rows = rd.fieldnames, list(rd)
    rows = fn(rows, docs)
    tmp = p.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, head, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)
    o.unlink()
    print(f"записано {p.name}: {len(rows)} строк; {o.name} удалён")
    return 0


def overlay(rows: list, docs: Path) -> list:
    """Наложение `FIX_R12_SPEC.csv` на строки спецификации: `patch` меняет роль и рекомендацию найденной строки (id, КЛ, h, команда) и дописывает решение, `new` добавляет версию; нет файла — без изменений."""
    return apply_overlay(rows, Path(docs) / SPEC12, "R12 (134)")


def apply_overlay(rows: list, p: Path, tag: str) -> list:
    """Общее наложение файла `p`: `patch` — роль, рекомендация и дописанное решение с пометкой `tag`; `new` — новая строка; нет файла — без изменений."""
    if not p.exists():
        return rows
    with open(p, encoding="utf-8", newline="") as f:
        add = list(csv.DictReader(f))
    out = [dict(r) for r in rows]
    for a in add:
        key = lambda r: (r["h"], r["team"], r["series_id"], r["kl"])  # noqa: E731
        hit = [r for r in out if key(r) == key(a)]
        if a["source"] == "patch":
            if not hit:
                raise ValueError(f"{p.name}: нет строки для patch {key(a)}")
            hit[0] |= {"role": a["role"], "rec": a["rec"], "decision": hit[0]["decision"] + f" · {tag}: " + a["decision"]}
        elif hit:
            raise ValueError(f"{p.name}: строка new уже есть в спецификации {key(a)}")
        else:
            out.append(dict(a))
    return out


if __name__ == "__main__":
    import sys

    sys.exit(merge() if sys.argv[1:] == ["--merge"] else (print(__doc__) or 2))
