"""Манифест FIX СВОЕГО выпуска для закрытых этапов (классы № 178/215/222 (б)/223 (в), Ж-347 п. 4, Ж-348): архив `FIX/arhiv/FIX_h<h>_<rev8>.json`, не живой `FIX/FIX_h<h>.json`.

Живой манифест переиздаётся при каждой заморозке (R15, …): закрытый этап, читающий его, краснеет или молча меняет числа. Образцы — `t4c2/fixarch.py` (по коммиту каналов), `t4c9/repfix9.py` (по sha шапки отчёта).
Здесь общий механизм для остальных: архив выпуска по суффиксу имени `rev8`, проверка тождества выпуска (номер выпуска `release` и/или префикс коммита `commit` в файле), снимок входов в формате
`stat.series.take_snapshot` для `series.use_snapshot`. Нет архива или выпуск в нём не тот — `NoRelease` (отказ с сообщением; «нет архива — живой» запрещено).
Суффикс `rev8` — как в имени файла архива (коммит заморозки следующего выпуска, при котором манифест убран в архив), НЕ коммит внутри файла: поэтому выпуск и коммит заявляются отдельно.
Живые потребители (отчёт текущего выпуска: `stat.final`, `svod`, `otd`, …) читают живой манифест законно и этот модуль не используют. Только чтение."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .data import ROOT

HS = (1, 5, 22)
ARH_REL = "docs/otchety/gl3v/FIX/arhiv"


class NoRelease(Exception):
    """Архива выпуска нет, или выпуск в файле не тот, что заявлен потребителем."""


def rel_path(h: int, rev8: str) -> str:
    """Путь архива от корня репозитория (для списков входов с sha)."""
    return f"{ARH_REL}/FIX_h{h}_{rev8}.json"


def path(h: int, rev8: str, root: Path = ROOT) -> Path:
    p = Path(root) / rel_path(h, rev8)
    if not p.exists():
        raise NoRelease(f"h{h}: нет архива FIX {p.name} в `{ARH_REL}`: закрытый этап не читает живой манифест")
    return p


def load(h: int, rev8: str, release: int | None = None, commit: str | None = None, root: Path = ROOT) -> dict:
    """Манифест архива; заявленный `release` (поле `release`) или `commit` (префикс поля `commit`) обязаны совпасть с содержимым файла."""
    p = path(h, rev8, root)
    d = json.loads(p.read_text(encoding="utf-8"))
    if release is not None and d.get("release") != release:
        raise NoRelease(f"{p.name}: выпуск {d.get('release')!r}, заявлен {release}")
    if commit is not None and not str(d.get("commit", "")).startswith(commit):
        raise NoRelease(f"{p.name}: коммит {str(d.get('commit'))[:8]!r}, заявлен {commit}")
    return d


def snapshot(rev8: str, release: int | None = None, commit: str | None = None, root: Path = ROOT) -> dict:
    """Снимок входов трёх горизонтов в формате `series.take_snapshot` (для `series.use_snapshot`), но из архива выпуска."""
    from ..stat import series as S  # noqa: PLC0415 — `stat.series` сам импортирует `common`
    out = {}
    for h in HS:
        d = load(h, rev8, release, commit, root)
        out[str(h)] = {"manifest_sha256": _sha(path(h, rev8, root)), "commit": d["commit"],
                       "versions": [{k: v[k] for k in S.SNAP_KEYS if k in v} | {"numbers": {"m17_dev": v["numbers"].get("m17_dev")}} for v in d["versions"]]}
        if d.get("hybrid", {}).get("frame"):
            out[str(h)]["hybrid"] = {k: d["hybrid"][k] for k in S.HYB_KEYS}
    return out


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()
