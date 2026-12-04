"""Предусловия ворот кандидата: строка в `docs/plany/lgbm/VOROTA.csv` (формат — `lgbm_h22f.vorota`), отсутствие результата и замка, отметка dev-equal с тем же sha кода.

Проверки выполняются до чтения данных и до любой записи. Строку своего кандидата в VOROTA.csv вписывает дирижёр; здесь файл только читается.
"""
from __future__ import annotations

from models_v2.gl3v.lgbm_h22f import vorota as V
from models_v2.gl3v.lgbm_h22g import window as W

ALLOWED = V.ALLOWED


def preconditions(paths: W.Paths, sha: str) -> list:
    """Список причин отказа (пусто — ворота можно открывать). Ничего не читает из данных и не пишет."""
    name, bad, row = paths.cand.name, [], V.last_row(paths.vorota_csv, paths.cand.name)
    if row is None:
        bad.append(f"нет строки {name} в {paths.vorota_csv.name}")
    else:
        if (row.get("status") or "").strip() != ALLOWED:
            bad.append(f"статус строки {name} не «{ALLOWED}»")
        if (row.get("code_sha256") or "").strip().lower() != sha:
            bad.append("sha256 замыкания кода в строке ворот не совпадает с текущим")
    for p in (paths.result_md, paths.result_csv, paths.series):
        if p.exists():
            bad.append(f"ворота уже открывались: есть {p.name} (повтор — только --check)")
    if paths.lock.exists():
        bad.append(f"ворота уже начаты: есть замок {paths.lock.name}")
    if (why := V.marker_ok(paths, sha)) is not None:
        bad.append(why)
    return bad
