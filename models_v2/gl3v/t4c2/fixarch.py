"""Закрытые циклы гибрида (t4c2, t4c3) читают FIX своего коммита, не живой `FIX/FIX_h<h>.json` (мутация № 222 (б), класс № 178).

Живой FIX переиздаётся (новые версии, роли, коммит); закрытый отчёт сверяется с манифестом каналов `T4/C2/CHANNELS_h<h>.json`
и с архивной копией FIX того коммита `FIX/arhiv/FIX_h<h>_<коммит[:8]>.json`. Живой каталог FIX здесь не читается вовсе.
"""
from __future__ import annotations

import json
from pathlib import Path

from models_v2.gl3v.t4c2 import chan

ARH = chan.ROOT / "docs/otchety/gl3v/FIX/arhiv"
LIVE = chan.ROOT / "docs/otchety/gl3v/FIX"  # только для первой заморозки (манифеста ещё нет)


def manifest_commit(h: int) -> str | None:
    p = chan.manifest_path(h)
    return json.loads(p.read_text(encoding="utf-8")).get("commit") if p.exists() else None


def archive_path(h: int) -> Path | None:
    """Архив FIX коммита заморозки каналов горизонта; нет манифеста или коммита — `None`."""
    c = manifest_commit(h)
    return ARH / f"FIX_h{h}_{c[:8]}.json" if c else None


def fix_file(h: int) -> Path:
    """FIX горизонта для закрытых циклов: архив коммита манифеста; живой — только пока манифеста нет (первая заморозка)."""
    return archive_path(h) or LIVE / f"FIX_h{h}.json"


def load(h: int) -> dict:
    """Архивный FIX коммита манифеста с проверкой: файл есть, коммит совпал, sha рядов рекомендованных версий совпали с манифестом."""
    p = archive_path(h)
    if p is None or not p.exists():
        raise chan.NotFrozen(f"h{h}: нет архива FIX коммита манифеста ({p.name if p else 'нет манифеста'})")
    fix = json.loads(p.read_text(encoding="utf-8"))
    man = json.loads(chan.manifest_path(h).read_text(encoding="utf-8"))
    if fix.get("commit") != man["commit"]:
        raise chan.NotFrozen(f"{p.name}: коммит архива не совпал с манифестом")
    for role, e in man["channels"].items():
        v = next((x for x in fix["versions"] if x["series_id"] == e["series_id"] and x["recommended"]), None)
        if v is None:
            raise chan.NotFrozen(f"{p.name}: нет рекомендованной версии {e['series_id']} (роль {role})")
        have = {rel: s for grp in e.get("files", {}).values() for rel, s in grp.items()}
        if "sha256" in e:  # манифест h5: sha ряда dev (`.dev.` в имени)
            have.update({rel: e["sha256"] for rel in v["series"] if ".dev." in rel})
        for rel, s in v["series"].items():
            if rel in have and have[rel] != s:
                raise chan.NotFrozen(f"{p.name}: sha ряда {rel} не совпал с манифестом")
    return fix


def m17_full(h: int, series_id: str) -> float:
    """Число М17 full рекомендованной версии из архива коммита заморозки (`m17_full_cal`, как в FIX h5)."""
    v = next(x for x in load(h)["versions"] if x["series_id"] == series_id and x["recommended"])
    return float(v["m17_full_cal"])
