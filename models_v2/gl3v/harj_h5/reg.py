"""HARJ H5: реестр. Регистрация пар (id, h = 5) ДО первого счёта: 7 ступеней «считать» (1а, 1б, 1в, 2, 3, 4, 5), sha карточки, кода и входов. Ступень 6 готова и не регистрируется.
Запись только через `common.reestr` (блокировка, только дополнение). `need_registered` — отказ до расчёта, если пары не внесены или код / карточка изменились после регистрации."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime

from models_v2.gl3v.common import reestr

from . import spec as S


def registry():
    return S.REGISTRY or reestr.REESTR


def pairs() -> int:
    return len({(r["id"], r.get("h")) for r in reestr.read(registry()) if r["kind"] == "reg"})


def params_sha(st: S.Step) -> str:
    return hashlib.sha256(json.dumps({"id": st.rid, "h": S.H, "fields": list(st.fields), "param": st.param}, sort_keys=True).encode()).hexdigest()


def reg_rows() -> list:
    ids = {s.rid for s in S.TO_COUNT}
    return [r for r in reestr.read(registry()) if r["kind"] == "reg" and r["id"] in ids and r.get("h") == str(S.H)]


def register() -> list:
    if not S.CARD.exists():
        raise SystemExit("нет карточки LESTNICA_SNIZU.md — регистрация до карточки запрещена")
    if S.OUT.exists() and any(S.OUT.glob("*.parquet")):
        raise SystemExit("ряды уже есть: регистрация только до рядов")
    sha, n0, p0 = S.sha_all(), reestr.n_program(registry()), pairs()
    for st in S.TO_COUNT:
        reestr.register(st.rid, S.TEAM, S.CYCLE, "dev", sha["code"], params_sha(st), f"HARJ H5 {st.n}: {st.name}; карточка {sha['card'][:16]}; входы {sha['inputs'][:16]}", path=registry(), h=S.H)
    S.OUT.mkdir(parents=True, exist_ok=True)
    info = {"time": datetime.now().isoformat(timespec="seconds"), "sha": sha, "pairs_before": p0, "pairs_after": pairs(), "n_before": n0, "n_after": reestr.n_program(registry()),
            "ids": [s.rid for s in S.TO_COUNT]}
    (S.OUT / "REGISTRATION.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    return info["ids"]


def after_change() -> str | None:
    """sha кода после правки, названной в `CODE_CHANGE.json` рядом с рядами (причина и время — в файле; расчётный путь правка не затрагивает или результатов ещё не было)."""
    p = S.OUT / "CODE_CHANGE.json"
    return json.loads(p.read_text())["after"] if p.exists() else None


def need_registered() -> dict:
    """Регистрация внесена до счёта и не изменилась: все 7 пар, sha кода и карточки как при регистрации (или код назван в CODE_CHANGE.json). Возвращает REGISTRATION.json."""
    rows, sha = reg_rows(), S.sha_all()
    if {r["id"] for r in rows} != {s.rid for s in S.TO_COUNT}:
        raise SystemExit("не все пары зарегистрированы до счёта")
    if any(r["code_sha"] != sha["code"] and sha["code"] != after_change() for r in rows):
        raise SystemExit("sha кода изменился после регистрации — расчёт остановлен (доложить)")
    if any(f"карточка {sha['card'][:16]}" not in r["note"] for r in rows):
        raise SystemExit("карточка изменена после регистрации — расчёт остановлен (доложить)")
    p = S.OUT / "REGISTRATION.json"
    if not p.exists():
        raise SystemExit("нет REGISTRATION.json")
    return json.loads(p.read_text())
