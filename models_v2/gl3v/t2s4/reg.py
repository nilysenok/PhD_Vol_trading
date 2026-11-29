"""T2S4/T2S3: регистрация до счёта, ключи (Д5), отказ расчёта без регистрации, порядок «регистрация раньше ряда», решения в файле «один раз».

Общий код листов `t2s4` (XGBoost h22) и `t2s3` (XGBoost h1): префикс (`T2S4`, `T2S3`), карточка, цикл и горизонт передаются явно.
Запись в реестр — через `common.reestr` (путь по умолчанию — боевой реестр); тесты подменяют `reestr.read/register` на временный файл.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

from models_v2.gl3v.common import reestr


def sha_files(files) -> str:
    return hashlib.sha256(b"".join(Path(f).name.encode() + Path(f).read_bytes() for f in sorted(files, key=lambda p: Path(p).name))).hexdigest()


def sha_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def have(h: int) -> set:
    return {r["id"] for r in reestr.read() if r["kind"] == "reg" and r["h"] == str(h)}


def register(prefix: str, cycle: str, card: Path, h: int, i: str, scope: str, code: str, params: str, cal_code: str, cal_params, variants, desc: str) -> int:
    """Пары: `<prefix>.CARD` (один раз), `<prefix>.<i>` и шесть `<prefix>.<i>.<КЛ>`. Повтор — не ошибка. Возвращает число новых строк."""
    cs = sha_files([card])
    n = 0
    todo = [(f"{prefix}.CARD", "dev", cs, cs, f"карточка `{card.name}`; не конфигурация")]
    todo += [(f"{prefix}.{i}", scope, code, params, desc)]
    todo += [(f"{prefix}.{i}.{v}", "dev", cal_code, cal_params(v), f"калибровка {v} на собственном ряде {prefix}.{i} (37)") for v in variants]
    for rid, sc, c, p, note in todo:
        if rid not in have(h):
            reestr.register(rid, "T2", cycle, sc, c, p, note, h=h)
            n += 1
    return n


def registered(prefix: str, i: str, h: int, params: str, code: str) -> None:
    """Расчёт ряда разрешён только по зарегистрированной паре с тем же ключом и кодом; иначе отказ до любой записи."""
    r = [x for x in reestr.read() if x["kind"] == "reg" and x["id"] == f"{prefix}.{i}" and x["h"] == str(h)]
    if not r or r[0]["params_sha"] != params or r[0]["code_sha"] != code:
        raise SystemExit(f"{prefix}.{i} h{h}: не зарегистрирован, ключ или код не совпал — расчёт не начат")


def order_violations(prefix: str, h: int, mtimes: dict, card_sha: str) -> list:
    """Нарушения порядка: ряд записан раньше своей регистрации (по mtime файла), строки раньше карточки, sha карточки не совпал. `mtimes`: id → время записи ряда (с)."""
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(prefix + ".") and r["h"] == str(h)]
    card = [r for r in rows if r["id"] == f"{prefix}.CARD"]
    bad = [] if not rows else ([f"{prefix}.CARD нет"] if not card else [])
    if card and card[0]["params_sha"] != card_sha:
        bad.append("sha карточки не совпал")
    for r in rows:
        if card and r["time"] < card[0]["time"]:
            bad.append(f"{r['id']}: раньше карточки")
        t = mtimes.get(r["id"])
        if t is not None and datetime.fromtimestamp(t).isoformat(timespec="seconds") < r["time"]:
            bad.append(f"{r['id']}: ряд записан раньше регистрации")
    return bad


def load_decisions(path: Path) -> list:
    return json.loads(Path(path).read_text())["decisions"] if Path(path).exists() else []


def save_decision(path: Path, d: dict) -> None:
    """Решение пишется один раз: повтор id — отказ (решение не пересматривается), запись атомарна."""
    cur = load_decisions(path)
    if any(x["id"] == d["id"] for x in cur):
        raise SystemExit(f"{d['id']}: решение уже записано — пересмотр запрещён")
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps({"decisions": cur + [{**d, "time": datetime.now().isoformat(timespec="seconds")}]}, indent=1, sort_keys=True, ensure_ascii=False, default=float))
    os.replace(tmp, path)
