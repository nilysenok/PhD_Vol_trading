"""Закрытые циклы гибрида C4/C5 читают FIX своего выпуска, не живой `FIX_h<h>.json` (класс № 178/223 (в); решение как `t4c2/fixarch.py`).

Циклы C4 и C5 зарегистрированы при выпуске FIX `f9c22c68` (sha `params_sha` реестра воспроизводится только с его файлами). Побайтная копия этих файлов — в `fix_f9c22c68/`
(имя `FIX_h<h>.json` сохранено: `params_sha` хэширует `имя:sha`); тест сверяет копию с `FIX/arhiv/FIX_h<h>_f9c22c68.json`. Живой FIX здесь не читается.
`chan.py` (в `code_sha` реестра, правке не подлежит) остаётся как есть; этот модуль — вход для `reg`/`run` C4 и C5 вместо него (те же имена).
"""
from __future__ import annotations

import json
from pathlib import Path

from models_v2.gl3v.t4c4 import chan

FIX_COMMIT = "f9c22c68"
SNAP = Path(__file__).parent / f"fix_{FIX_COMMIT}"
channel_files = chan.channel_files
check_manifest_ids = chan.check_manifest_ids
VersionMismatch = chan.VersionMismatch


def fix_path(h: int) -> Path:
    return SNAP / f"FIX_h{h}.json"


def sort_key(p: Path) -> str:
    """Порядок файлов в `params_sha` — как при регистрации (когда FIX лежал в `docs/otchety/gl3v/FIX/`): копия сортируется по месту оригинала."""
    p = Path(p)
    return str(chan.fix_path(int(p.stem.removeprefix("FIX_h")))) if p.parent == SNAP else str(p)


def fix_of(h: int) -> dict:
    return json.loads(fix_path(h).read_text(encoding="utf-8"))


def check_versions(h: int, fix: dict | None = None, sha: bool = True) -> dict:
    """`chan.check_versions` на FIX выпуска регистрации (если `fix` не задан)."""
    return chan.check_versions(h, fix or fix_of(h), sha)
