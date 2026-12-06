"""HARJ-PRIL: пути и чтение источников приложения (только чтение). Пакеты `ITOG2/`, `OKNO2/`, `CENTR/`, `DEFEKT/`, `SRAVN_K11/` не правятся; отложенная выборка не открывается (пути проверяет охрана `harj_centr.ct_ohrana`)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

from models_v2.gl3v.harj_centr import ct_ohrana as OH, ct_spec as S

ROOT = S.ROOT
HARJ = ROOT / "docs/plany/harj"
PRIL = HARJ / "PRILOZHENIE"
OUT = ROOT / "data/regen/gl3v/HARJ/PRIL"
H = (1, 5, 22)
BASE = "K14.L6250.J5-6-8-10-12.W62.U125"
STATUS = (f"Статус: разработка; приложение к главе 3; базовая HAR-J — {BASE} (решение владельца 06.12.2026, блок 11); данные до 03.02.2026; "
          "отложенная выборка (с 02.03.2026) не открывалась.")
BUILD = "Собрано модулем `python3 -m models_v2.gl3v.harj_pril --build` (пересборка и сверка — `--check`); числа — из источников, не руками; текста для диссертации нет."


def csv(rel: str) -> pd.DataFrame:
    """CSV пакета под `docs/plany/harj/` (строки «# …» — шапка статуса)."""
    return pd.read_csv(OH.check_path(HARJ / rel), comment="#")


def jsn(rel: str) -> dict:
    return json.loads(text(rel))


def text(rel: str) -> str:
    return Path(OH.check_path(HARJ / rel)).read_text(encoding="utf-8")


def section(rel: str, heading: str) -> list:
    """Непустые строки раздела `heading` (строка заголовка начинается с «#», раздел — до следующего заголовка того же или старшего уровня)."""
    L, out, lvl = text(rel).splitlines(), [], None
    for ln in L:
        if lvl is None:
            if ln.startswith("#") and ln.lstrip("#").strip().startswith(heading):
                lvl = len(ln) - len(ln.lstrip("#"))
            continue
        if ln.startswith("#") and len(ln) - len(ln.lstrip("#")) <= lvl:
            break
        if ln.strip():
            out.append(ln.strip())
    if lvl is None:
        raise KeyError(f"{rel}: нет раздела «{heading}»")
    return out


def git_first_commit(rel: str) -> str:
    """Время первого коммита файла (ISO, часы Мака): `git log --diff-filter=A`; нет git или файла в истории — ошибка."""
    r = subprocess.run(["git", "log", "--diff-filter=A", "--format=%cI", "--", str(HARJ / rel)], capture_output=True, text=True, cwd=ROOT, check=True)
    lines = [x for x in r.stdout.split() if x]
    if not lines:
        raise RuntimeError(f"{rel}: в истории git нет коммита, добавившего файл")
    return lines[-1]
