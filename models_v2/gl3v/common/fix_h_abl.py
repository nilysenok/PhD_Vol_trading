"""Р9-R12: выбор простой версии гибрида из кандидатов абляции `T4/ABL` по правилу толкования (134). Только чтение.

Правило (134): для каждого h — один кандидат из `ABL_TABLE.csv` (решение «кандидат на исключение»: (42), устойчивость и кризис пройдены), у которого:
(1) ворота значимости (131) выполнены (`gate_ok`), ряд не деградирован, атомов строго меньше, чем у базы; (2) наибольшее сокращение сложности — `atoms_b − atoms`;
(3) при равенстве — наименьшая потеря М17 на dev (`loss_pct`); (4) далее — по имени (детерминированно). Совместное исключение (JOINT) не принято.
Список «A_L / HH_B / P_F0» в (134) — ожидание, а не правило: выбирает код, расхождение с ожиданием печатается (`EXPECTED`).
Вердикт независимой проверки выбранного кандидата — строка реестра `VERIFY_STATUS_ITOG.csv` вида `ABL h<h> <id>`; нет строки или не «воспроизведено» / «с замечаниями» — отказ.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from ..m7z import frz
from . import fix_h_src as S
from . import fix_h_ver as V

TABLE = S.DOCS / "T4/ABL/ABL_TABLE.csv"
CANDIDATE = "кандидат на исключение"
EXPECTED = {1: "A_L", 5: "HH_B", 22: "P_F0"}  # ожидание (134); правило главнее
RULE = ("кандидат (42)/устойчивость/кризис пройдены → ворота (131) да → атомов меньше, чем у базы → наибольшее сокращение атомов → "
        "при равенстве наименьшая потеря М17 dev → по имени (134)")


def read_table(path=TABLE) -> list:
    """Строки `ABL_TABLE.csv`; файла нет — пусто (блок откажет сообщением «правило (134) не нашло кандидата», а не трассировкой)."""
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def eligible(r: dict) -> bool:
    """Строка таблицы — кандидат правила (134): решение «кандидат», ворота да, нет деградации, атомов меньше, чем у базы."""
    return (r["final"] == CANDIDATE and r["gate_ok"] == "True" and not r["degraded"].strip() and r["role"] not in ("base", "joint")
            and int(r["atoms"]) < int(r["atoms_b"]))


def cut(r: dict) -> int:
    return int(r["atoms_b"]) - int(r["atoms"])


def rank(rows: list, h: int) -> list:
    """Кандидаты горизонта h по убыванию сокращения атомов, затем по потере dev, затем по имени."""
    return sorted((r for r in rows if int(r["h"]) == h and eligible(r)), key=lambda r: (-cut(r), float(r["loss_pct"]), r["id"]))


def select(h: int, rows: list | None = None) -> dict | None:
    """{'id', 'row', 'ranked'} выбранного кандидата горизонта h; None — кандидатов нет."""
    rk = rank(read_table() if rows is None else rows, h)
    return {"id": rk[0]["id"], "row": rk[0], "ranked": rk} if rk else None


def verify(h: int, vid: str, rows: list | None = None) -> dict:
    st = V.registry_status(V.read_registry() if rows is None else rows, (f"ABL h{h} {vid}",))
    return st or {"status": V.PENDING, "refs": [f"нет строки `ABL h{h} {vid}` в {V.REGISTRY.name}; числа — отчёты команды и пересчёт из рядов"]}


def provenance(h: int, sel: dict) -> dict:
    """Что записывается в манифест о выборе: правило, таблица и её sha, ранжирование кандидатов, ворота."""
    r = sel["row"]
    return {"rule": RULE, "table": frz.rel(TABLE), "table_sha": hashlib.sha256(TABLE.read_bytes()).hexdigest(), "chosen": sel["id"],
            "expected_134": EXPECTED[h], "matches_expected": sel["id"] == EXPECTED[h],
            "atoms": [int(r["atoms_b"]), int(r["atoms"])], "loss_dev_pct": float(r["loss_pct"]),
            "gate": {"ok": True, "status_base": r["status_b"], "status_variant": r["status"], "vacuous": r["status_b"] != "подтверждена по принятому критерию"},
            "ranked": [{"id": x["id"], "atoms_cut": cut(x), "loss_dev_pct": float(x["loss_pct"])} for x in sel["ranked"]]}


def describe(h: int, sel: dict) -> str:
    r = sel["row"]
    gate = "ворота (131): да" + ("" if r["status_b"] == "подтверждена по принятому критерию" else f" (формально: база «{r['status_b']}», статус сохранён)")
    other = "" if sel["id"] == EXPECTED[h] else f"; НЕ совпадает с ожиданием (134) {EXPECTED[h]}"
    return f"h{h}: правило (134) выбрало {sel['id']} — атомов {r['atoms_b']} → {r['atoms']}, потеря dev {float(r['loss_pct']):+.3f} %, {gate}{other}"
