"""Входы матрицы готовности и главной таблицы (Р4-COV): чтение файлов с диска, sha закрытых входов.

Живые файлы (реестр, журнал запусков, M17_ALL.csv) не читаются и не печатаются; новые файлы параллельных листов — тоже (класс № 178/215).
"""

from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OT = "docs/otchety/gl3v"
HS = (1, 5, 22)
MODELS = ("HAR-J", "XGBoost", "LightGBM", "Гибрид")
FINISHED = ("горизонт завершён", "модель завершена")
HARC_ID = "T1-C3B-HARC-F"
CLOSED = (  # закрытые входы: их sha печатается и сверяется
    f"{OT}/FIX/FIX_h1.json", f"{OT}/FIX/FIX_h5.json", f"{OT}/FIX/FIX_h22.json",
    f"{OT}/STAT/NI_FIX.csv", f"{OT}/DISS/ISHODNYE.csv", f"{OT}/DATA/SOSTAV_17.md",
    f"{OT}/TAB/TAB_REGISTRY.csv", f"{OT}/TAB/TAB_CELLS.csv",
    f"{OT}/M7/ZAKRYTIE.md", f"{OT}/M7/NN_CLOSE.md", f"{OT}/M7/GJR_FREEZE_R3.json", f"{OT}/M7/NN_FREEZE_R3.json",  # (69): статус GJR, LSTM, GRU
)
FINAL = (  # итоговые материалы волн 4c–4f (Р4-COV2): группы файлов, снимок sha при --write
    "TAB/TAB_ITOG_*", "TAB/TAB3_SNAPSHOT.json", "TAB/CH2/2_*.csv", "TAB/CH2/CH2_TABLES.md", "FIG/FIG_ITOG_*", "FIG/FIG_UTVERZHDENIYA.md",
    "STAT/FINAL*", "STAT/R11_ZNACH.csv", "PROTOKOL_OTLOZH.md", "VERIFY_R4.md", "VERIFY_R4B.md", "VERIFY_R7.md",
    "PRES/SLAJD_*.md", "VERIFY_STATUS_ITOG.csv",
)
LIVE = (f"{OT}/SVOD/TSELI.csv", f"{OT}/SVOD/STATUSY.csv")  # правит дирижёр; значения берутся, sha не печатается


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def rows(root: Path, rel: str) -> list:
    p = root / rel
    if not p.is_file():
        raise SystemExit(f"ОТКАЗ: нет входа {rel}")
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def text(root: Path, rel: str) -> str:
    p = root / rel
    if not p.is_file():
        raise SystemExit(f"ОТКАЗ: нет входа {rel}")
    return p.read_text(encoding="utf-8")


def manifests(root: Path) -> dict:
    """h -> список версий манифеста FIX_h<h>.json."""
    out = {}
    for h in HS:
        d = json.loads(text(root, f"{OT}/FIX/FIX_h{h}.json"))
        out[h] = d["versions"]
    return out


def release(root: Path) -> int:
    """Номер выпуска FIX — поле `release` манифестов FIX_h<h>.json (Р7-SVOD10: номер выпуска из манифеста, не литерал); у трёх горизонтов разный или не число — отказ."""
    got = {h: json.loads(text(root, f"{OT}/FIX/FIX_h{h}.json")).get("release") for h in HS}
    if len(set(got.values())) != 1 or not isinstance(got[HS[0]], int):
        raise SystemExit(f"ОТКАЗ: выпуск FIX в манифестах не один или не число: {got}")
    return got[HS[0]]


def is_control(v: dict) -> bool:
    """Строка HAR-RV без компоненты скачков: в манифесте FIX метка роли «контроль HAR-RV, не замена (101)» (Р5-FIXR6)."""
    return "контроль HAR-RV" in v.get("role", "")


def controls_line(root: Path) -> str:
    """Строка таблицы 12 ячеек: контроль HAR-RV по манифестам (М17 full с КЛ), в строку HAR-J не входит; пусто, если контролей нет."""
    got = [f"h={h}: " + ", ".join(f"`{v['series_id']}` {f4(v['m17_full_cal'])}" for v in vs if is_control(v)) for h, vs in manifests(root).items() if any(is_control(v) for v in vs)]
    return ("Контроль HAR-RV, не замена HAR-J (101): " + "; ".join(got) + ". В строку HAR-J не входит; по ним S и «рекомендованная» не считаются.") if got else ""


def ni_fix(root: Path) -> dict:
    """(h, модель) -> строка NI_FIX.csv; модель — первое слово (HAR-J, HAR-C, XGBoost, LightGBM)."""
    out = {}
    for r in rows(root, f"{OT}/STAT/NI_FIX.csv"):
        out[(int(r["h"]), r["model"].split(" ")[0])] = r
    return out


def f4(x) -> str:
    return "—" if x is None else f"{x:.4f}".replace(".", ",")


def final_files(root: Path) -> list:
    """Итоговые файлы по группам FINAL (относительные пути от корня), отсортированы."""
    out = []
    for pat in FINAL:
        out += [str(p.relative_to(root)) for p in sorted((root / OT).glob(pat)) if p.is_file()]
    return sorted(set(out))


def snapshot(root: Path) -> dict:
    """Снимок sha256 (полный) закрытых и итоговых входов: пишется при --write, сверяется при --check (класс № 178)."""
    names = list(CLOSED) + final_files(root)
    for rel in names:
        if not (root / rel).is_file():
            raise SystemExit(f"ОТКАЗ: нет входа {rel}")
    return {"v": "cov-snap-1", "files": {rel: hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in sorted(names)}}


def snap_diff(root: Path, snap: dict) -> list:
    """Пути, чей sha на диске расходится со снимком (или нет файла / файл новый)."""
    now = snapshot(root)["files"]
    old = snap.get("files", {})
    return sorted(k for k in set(now) | set(old) if now.get(k) != old.get(k))


def inputs_table(root: Path) -> list:
    """Печатаемые входы: (метка, sha12); закрытые — по файлу, итоговые — по группе (число файлов и sha списка sha)."""
    snap = snapshot(root)["files"]
    out = [(rel, snap[rel][:12]) for rel in CLOSED]
    for pat in FINAL:
        names = [r for r in snap if r not in CLOSED and fnmatch.fnmatch(r, f"{OT}/{pat}")]
        out.append((f"{pat} ({len(names)})", hashlib.sha256("".join(snap[r] for r in sorted(names)).encode()).hexdigest()[:12]))
    return out
