"""Р12-K13: простая / рекомендованная HAR-J h1 `UPR11.HJ1.R9` и h5 `UPR11.HJ5.C1` (толкование (138), Ж-327); надстройка над `fix_h_r4`, образец — `fix_h_s13`.

Ряды — `data/regen/gl3v/UPR11/UPR11.<клетка>.<шаг>.{dev,full}.parquet` (один файл на окно, зёрен нет: HAR-J — линейная модель; `files_by_window` — по файлу на окно, класс № 223 (а)).
Решение (42) — `UPR11/decisions_<клетка>.json` (победитель клетки и шаг с `verdict.passed`); отчёт серии — `UPR11/UPR11.md`; вердикт проверки — реестр `VERIFY_STATUS_ITOG.csv`
(строка = id версии). Точные версии HAR-J и h22 не меняются (Ж-327). Роли — `FIX/FIX_R13_SPEC.csv` (наложение): прежняя простая и рекомендованная (`T1S5.h1.Z.K1E1`, `T1S7.h5.Z.E2P6`)
уходит в «extra», новая — «простая».
Мера сложности (Ж-324 п. 11, Ж-327) — блок `complexity` версии: параметры, оценки по бумагам (свободные члены бумаги / группы), оценки за dev, частота переоценки, окно признаков.
Числа читаются из `cx` шага решения, подпись частоты — из кода `upr11.report` (`freq_txt`), не литералами; такой же блок у базы клетки.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..m7z import frz
from . import fix_h_s2 as S2
from . import fix_h_src as S
from . import fix_h_ver as V

U11 = S.DATA / "UPR11"
PENDING = "ждёт проверки (R13)"
CELLS = {"UPR11.HJ1.R9": ("HJ1", "R9", 1), "UPR11.HJ5.C1": ("HJ5", "C1", 5), "UPR11.HJ5.S1": ("HJ5", "S1", 5)}  # id версии -> (клетка, шаг, h); S1 — R14 (141, Ж-329), решение клетки выбрало C1 до (141)
S1_FULL = "UPR11/S1_FULL.md"  # ворота full ступени S1 (лист П1, (141)): строка «М17 full … при цели … — ворота (2) пройдены»
IDS = tuple(CELLS)
KL = "KL0"  # обе принятые ступени без слоя КЛ (σ̂²/2 внутри модели у h1; у h5 КЛ0 выбрана на dev)


def decisions(sid: str, docs: Path | None = None) -> dict:
    return json.loads(((Path(docs) if docs else S.DOCS) / f"UPR11/decisions_{CELLS[sid][0]}.json").read_text(encoding="utf-8"))


def step(sid: str, docs: Path | None = None) -> dict:
    return next(s for s in decisions(sid, docs)["steps"] if s["id"] == sid)


def verify(sid: str, rows: list | None = None) -> dict:
    """Статус независимой проверки: реестр (строка = id версии, последняя главнее) → «ждёт проверки (R13)»."""
    st = V.registry_status(V.read_registry() if rows is None else rows, (sid,))
    st = st or {"status": PENDING, "refs": [f"нет строки {sid} в {V.REGISTRY.name}; числа — пересчёт из рядов"]}
    return {"raw": st, "kl": st, "required": st}


def s1_full_ok(docs: Path) -> bool:
    """Ворота (2) для S1 по `S1_FULL.md`: М17 full не выше цели, строка «ворота (2) пройдены»; нет файла или строки — нет."""
    p = Path(docs) / S1_FULL
    m = re.search(r"`UPR11\.HJ5\.S1`: М17 full ([0-9.]+) при цели ([0-9.]+) — ворота \(2\) пройдены", p.read_text(encoding="utf-8")) if p.exists() else None
    return bool(m) and float(m.group(1)) <= float(m.group(2))


def accepted(docs: Path, h: int, sid: str) -> bool:
    """Решение (42): победитель клетки — эта версия, шаг её принят (`verdict.passed`) и ворота full выполнены (`choice.tried[].ok`)."""
    if sid not in CELLS or CELLS[sid][2] != h:
        return False
    p = Path(docs) / f"UPR11/decisions_{CELLS[sid][0]}.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    if sid == "UPR11.HJ5.S1":  # R14: победитель в решении клетки — C1 (до (141)); принятие S1 — шаг прошёл dev и ворота full по S1_FULL.md
        return any(s["id"] == sid and s["verdict"]["passed"] is True for s in d["steps"]) and s1_full_ok(docs)
    return (d.get("winner") == sid or (d.get("choice") or {}).get("winner") == sid) \
        and any(s["id"] == sid and s["verdict"]["passed"] is True for s in d["steps"]) \
        and any(t["id"] == sid and t["ok"] is True for t in (d.get("choice") or {}).get("tried", []))


def files(sid: str, root: Path | None = None) -> dict:
    r = Path(root) if root else U11
    return {w: [r / f"{sid}.{w}.parquet"] for w in ("dev", "full")}


def complexity(sid: str, docs: Path | None = None) -> dict:
    """Мера сложности версии и её базы: числа — из `cx` решения клетки, подпись частоты — `upr11.report.freq_txt` (k шага)."""
    from ..upr11 import report as R  # noqa: PLC0415

    d, s = decisions(sid, docs), step(sid, docs)

    def one(cx: dict, k: int, wall: float) -> dict:
        return {"params": cx["params"], "per_ticker": cx["per_ticker"], "estimates": cx["estimates"], "reest": cx["reest"], "reest_full": cx["reest_full"],
                "reest_freq": R.freq_txt(k), "window": cx["window"], "kl": cx["kl"], "wall_sec": wall}
    return {"new": one(s["cx"], s["cfg"]["k"], s["wall_sec"]), "base": one(d["base"]["cx"], d["base"]["cfg"]["k"], d["base"]["wall_sec"]),
            "source": f"UPR11/decisions_{CELLS[sid][0]}.json (cx); UPR11/UPR11.md п. 2"}


def _from_decisions(sid: str) -> dict:
    """Числа без рядов на диске: М17 dev — из шага, full — из решения клетки; D1 нет (препятствие «нет файла ряда» остаётся)."""
    m_dev, m_full = step(sid)["m17_dev"], (decisions(sid)["full"].get(sid) or {}).get("m17_cand")  # у S1 в решении клетки full нет (числа — `S1_FULL.md`, ряды)
    return {"dev": {"M17_KL0": m_dev, "D1_KL0": None, "M17": m_dev, "D1": None}, "full": {"M17_KL0": m_full, "D1_KL0": None, "M17": m_full, "D1": None}}


def _stage(sid: str):
    """HAR-J h1 / h5 (КЛ0): окна dev и full — каждое из своего файла; нет файлов — числа из решения."""
    def run(h: int):
        from ..stat import series as sser  # noqa: PLC0415

        fl = files(sid)
        allf = fl["dev"] + fl["full"]
        n = step(sid)["cx"]["params"]
        cx = {"complexity": complexity(sid)}
        if not all(p.exists() for p in allf):
            return _from_decisions(sid), allf, n, f"числа из decisions_{CELLS[sid][0]}.json: файлов ряда нет", cx
        res = {w: S2._checks([sser.read_frame(p) for p in fl[w]], h, KL, (w,))[w] for w in ("dev", "full")}
        fbw = {w: [[frz.rel(p)] for p in fl[w]] for w in ("dev", "full")}  # класс № 223 (а): окна читателя STAT — по файлам `.dev.` / `.full.`
        return res, allf, n, f"пересчёт из рядов {sid} ({KL}: слоя калибровки нет)", {"files_by_window": fbw} | cx
    return run


NEW = {(sid, c[2]): _stage(sid) for sid, c in CELLS.items()}
