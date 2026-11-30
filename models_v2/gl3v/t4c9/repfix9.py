"""Р7-CHK11: закрытые full-отчёты гибрида C9, C10, C11 сверяются с FIX СВОЕГО выпуска, не с живым (классы № 178/215/222, Ж-318 п. 1).

Живой `FIX/FIX_h<h>.json` переиздаётся (новый выпуск), поэтому отчёт, записанный при выпуске R8, не может пересобираться из живого R9.
В шапке отчёта записан sha трёх манифестов (`sha_of`); выпуск находится по нему: архив `FIX/arhiv/FIX_h<h>_<rev8>.json` с тем же sha, иначе живой каталог (если выпуск ещё текущий).
Нет такого выпуска — `FixNotFound` (красный). Статистика пересчитывается из рядов под снимком этого выпуска (`series.use_snapshot`), а не сверяется со своей же таблицей `C*_FULL_STATS.csv`;
номер выпуска печатается из найденных манифестов (`release_of`). Модуль только читает."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from models_v2.gl3v.stat import series as S
from models_v2.gl3v.t4c2 import chan as C2

HS = (1, 5, 22)
ARH = C2.ROOT / "docs/otchety/gl3v/FIX/arhiv"
REC = re.compile(r"FIX на момент записи: (?:выпуск [^,]+, )?sha ([0-9a-f]{16})")


class FixNotFound(Exception):
    """Выпуск FIX с записанным в отчёте sha не найден ни в архиве, ни среди живых манифестов."""


def live_paths() -> dict:
    return {h: S.FIX / f"FIX_h{h}.json" for h in HS}


def archive_paths(rev8: str) -> dict:
    return {h: ARH / f"FIX_h{h}_{rev8}.json" for h in HS}


def archive_revs() -> list:
    """Коммиты (rev8), для которых в архиве есть манифесты всех трёх горизонтов."""
    revs = {p.name[len("FIX_h1_"):-len(".json")] for p in ARH.glob("FIX_h1_*.json")}
    return sorted(r for r in revs if all(p.exists() for p in archive_paths(r).values()))


def sha_of(paths: dict) -> str:
    """sha трёх манифестов (формат шапки отчётов C9–C11, прежний `repf9.fix_sha`)."""
    return hashlib.sha256("".join(f"{h}:{C2.sha_file(paths[h])}" for h in HS).encode()).hexdigest()[:16]


def resolve(sha: str) -> dict:
    """Пути манифестов выпуска с этим sha: архив, затем живой каталог; нет — `FixNotFound`."""
    for rev in archive_revs():
        if sha_of(archive_paths(rev)) == sha:
            return archive_paths(rev)
    if sha_of(live_paths()) == sha:
        return live_paths()
    raise FixNotFound(f"FIX с sha {sha} нет ни в архиве `FIX/arhiv`, ни среди живых манифестов: отчёт нельзя сверить со своим выпуском")


def recorded_sha(text: str) -> str | None:
    """sha FIX из строки «FIX на момент записи» шапки отчёта; нет строки — None."""
    m = REC.search(text)
    return m.group(1) if m else None


def release_of(paths: dict, h: int) -> str:
    """«R<n>» из манифеста h этого выпуска (не из живого)."""
    return f"R{json.loads(Path(paths[h]).read_text(encoding='utf-8'))['release']}"


def of_report(md_path: Path, check: bool) -> tuple:
    """(пути манифестов, sha) для отчёта: `--check` — выпуск из записанной шапки файла; запись (или файла нет) — живой."""
    md_path = Path(md_path)
    if check and md_path.exists():
        rec = recorded_sha(md_path.read_text(encoding="utf-8"))
        if rec:
            return resolve(rec), rec
    live = live_paths()
    return live, sha_of(live)


def snapshot_of(paths: dict) -> dict:
    """Снимок входов в формате `series.take_snapshot`, но из заданных манифестов (архив выпуска), для `series.use_snapshot`."""
    out = {}
    for h in HS:
        p = Path(paths[h])
        d = json.loads(p.read_text(encoding="utf-8"))
        out[str(h)] = {"manifest_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "commit": d["commit"],
                       "versions": [{k: v[k] for k in S.SNAP_KEYS if k in v} | {"numbers": {"m17_dev": v["numbers"].get("m17_dev")}} for v in d["versions"]]}
        if d.get("hybrid", {}).get("frame"):
            out[str(h)]["hybrid"] = {k: d["hybrid"][k] for k in S.HYB_KEYS}
    return out
