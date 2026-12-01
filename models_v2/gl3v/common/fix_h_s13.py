"""Р12-R13: простая / рекомендованная LightGBM h22 `UPR10.LG22.T400` (толкование (136)); надстройка над `fix_h_r4`, образец — `fix_h_s12`.

Версия: 400 деревьев без ранней остановки вместо потолка ES (деревьев на модель 759 → 392; dev −0,03 %), КЛ0. Ряды — `data/regen/gl3v/UPR10/UPR10.LG22.T400.{dev,full}.s<зерно>.parquet`
(три зерна 42–44; `full` — полный ряд 2017–2025, отдельный файл на зерно, поэтому `files_by_window` — по файлу на окно, класс № 223 (а)). Решение (42) —
`UPR10/decisions_LG22.json` (победитель клетки и шаг с `verdict.accepted`), вердикт — реестр `VERIFY_STATUS_ITOG.csv` (строка = id версии, `VERIFY_UPR10.md`).
Роли — `FIX/FIX_R13_SPEC.csv` (наложение на `FIX_R4_SPEC.csv`): T400 — «простая», рекомендованная LightGBM h22; `T3c3.F3` остаётся «точной» (наименьшая М17 dev), рекомендованной быть перестаёт.
Нет ряда на диске — числа из решения клетки, версия получает препятствие «нет файла ряда».
"""
from __future__ import annotations

import json
from pathlib import Path

from ..m7z import frz
from . import fix_h_s12 as S12
from . import fix_h_src as S
from . import fix_h_ver as V

U10 = S.DATA / "UPR10"
SPEC13 = "FIX/FIX_R13_SPEC.csv"
PENDING = "ждёт проверки (R13)"
SID, CELL, STEP, KL, N_INPUTS = "UPR10.LG22.T400", "LG22", "T400", "KL0", 234
IDS = (SID,)


def decisions(docs: Path | None = None) -> dict:
    return json.loads(((Path(docs) if docs else S.DOCS) / f"UPR10/decisions_{CELL}.json").read_text(encoding="utf-8"))


def step(docs: Path | None = None) -> dict:
    return next(s for s in decisions(docs)["steps"] if s["id"] == SID)


def seeds(docs: Path | None = None) -> list:
    return step(docs)["cfg"]["seeds"]


def verify(sid: str, rows: list | None = None) -> dict:
    """Статус независимой проверки: реестр (строка = id версии, последняя главнее) → «ждёт проверки (R13)»."""
    st = V.registry_status(V.read_registry() if rows is None else rows, (sid,))
    st = st or {"status": PENDING, "refs": [f"нет строки {sid} в {V.REGISTRY.name}; числа — пересчёт из рядов"]}
    return {"raw": st, "kl": st, "required": st}


def accepted(docs: Path, h: int, sid: str) -> bool:
    """Решение (42): победитель клетки — эта версия и её шаг принят."""
    p = Path(docs) / f"UPR10/decisions_{CELL}.json"
    if sid != SID or h != 22 or not p.exists():
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    return d.get("winner") == sid and any(s["id"] == sid and s["verdict"]["accepted"] is True for s in d["steps"])


def files(docs: Path | None = None, root: Path | None = None) -> dict:
    """{"dev": [файлы по зёрнам], "full": [файлы по зёрнам]}."""
    r = Path(root) if root else U10
    return {w: [r / f"{SID}.{w}.s{s}.parquet" for s in seeds(docs)] for w in ("dev", "full")}


def _from_decisions() -> dict:
    """Числа без рядов на диске: М17 dev — из шага, full — из решения клетки; D1 нет (препятствие «нет файла ряда» остаётся)."""
    m_dev, m_full = step()["m17_dev"], decisions()["full"]["m17_cand"]
    return {"dev": {"M17_KL0": m_dev, "D1_KL0": None, "M17": m_dev, "D1": None}, "full": {"M17_KL0": m_full, "D1_KL0": None, "M17": m_full, "D1": None}}


def _t400(h: int):
    """LightGBM h22 T400 (КЛ0): окна dev и full — каждое из своего файла по зёрнам; нет файлов — числа из решения."""
    from ..stat import series as sser  # noqa: PLC0415
    from . import fix_h_s2 as S2  # noqa: PLC0415

    fl = files()
    allf = fl["dev"] + fl["full"]
    sd = ", ".join(map(str, seeds()))
    if not all(p.exists() for p in allf):
        return _from_decisions(), allf, N_INPUTS, f"числа из decisions_{CELL}.json: файлов ряда нет", {}
    res = {w: S2._checks([sser.read_frame(p) for p in fl[w]], h, KL, (w,))[w] for w in ("dev", "full")}
    fbw = {w: [[frz.rel(p)] for p in fl[w]] for w in ("dev", "full")}  # класс № 223 (а): окна читателя STAT — по файлам `.dev.` / `.full.`
    return res, allf, N_INPUTS, f"пересчёт из рядов {SID} (зёрна {sd}, 400 деревьев без ES, {KL})", {"files_by_window": fbw}


NEW = {(SID, 22): _t400}


def overlay(rows: list, docs: Path) -> list:
    """Наложение `FIX_R13_SPEC.csv`: `patch` меняет роль и рекомендацию найденной строки, `new` добавляет версию; нет файла — без изменений."""
    return S12.apply_overlay(rows, Path(docs) / SPEC13, "R13 (136)")


def merge(docs: Path | None = None) -> int:
    """`--merge`: наложение `FIX_R13_SPEC.csv` записывается в `FIX_R4_SPEC.csv`, файл наложения удаляется. Делает дирижёр после архива спецификации R12."""
    return S12.merge_overlay(Path(docs) if docs else S.DOCS, SPEC13, overlay)


if __name__ == "__main__":
    import sys

    sys.exit(merge() if sys.argv[1:] == ["--merge"] else (print(__doc__) or 2))
