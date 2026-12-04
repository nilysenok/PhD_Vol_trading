"""HARJ-K3: регистрация пар (id `K3.<ступень>`, h) ДО счёта и запись результатов — только через `common/reestr.py` (блокировка, только дополняется). Единица N — пара (id, h): 13 кандидатов × 3 горизонта = 39 пар
и 3 пары контроля K3.K0 (только dev) — всего 42. Регистрация — после записи карточки и до первого обучения. Тесты подменяют `S.REGISTRY` временным файлом."""
from __future__ import annotations

from datetime import datetime

from models_v2.gl3v.common import reestr, reestr_pary as P

from . import k3_spec as S


def registry():
    return S.REGISTRY or reestr.REESTR


def rows() -> list:
    return reestr.read(registry())


def is_registered(st: S.St, h: int) -> bool:
    return any(r["kind"] == "reg" and r["id"] == st.id and r.get("h") == str(h) for r in rows())


def register_all() -> list:
    """Регистрация 42 пар: sha карточки, кода и входов — в примечании. Если хоть одна уже есть — отказ без записи (частичной регистрации не бывает)."""
    if not S.CARD.exists():
        raise SystemExit("карточка LESTNICA_KRUG3.md не записана")
    done = [(s.id, h) for s, h in S.PAIRS if is_registered(s, h)]
    if done:
        raise SystemExit(f"уже зарегистрированы: {done}")
    code, card, inp = S.code_sha(), S.card_sha(), S.inputs_sha()
    for s, h in S.PAIRS:
        reestr.register(s.id, S.TEAM, S.CYCLE, "dev", code, S.params_sha(s, h), f"HARJ K3 ступень {s.n}; карточка {card[:16]}; код {code[:16]}; входы {inp[:16]}", path=registry(), h=h)
    return [f"{s.id}.h{h}" for s, h in S.PAIRS]


def need_registered() -> None:
    """Расчёт запрещён, пока не зарегистрированы все 42 пары, и после правки счётного кода или карточки."""
    miss = [f"{s.id}.h{h}" for s, h in S.PAIRS if not is_registered(s, h)]
    if miss:
        raise SystemExit(f"не зарегистрированы до счёта: {miss}")
    reg = P.rows_of_pairs(rows(), [(s.id, h) for s, h in S.PAIRS], "reg")
    if any(r["code_sha"] != S.code_sha() for r in reg):
        raise SystemExit("sha счётного кода изменился после регистрации — расчёт остановлен")
    if any(f"карточка {S.card_sha()[:16]}" not in r["note"] for r in reg):
        raise SystemExit("карточка изменена после регистрации — расчёт остановлен")


def record(st: S.St, h: int, m17_dev: float) -> None:
    reestr.record(st.id, m17_dev, registry(), h=h)


def counts() -> dict:
    rs = rows()
    mine = P.rows_of_pairs(rs, [(s.id, h) for s, h in S.PAIRS])
    return {"all": len(rs), "reg": sum(r["kind"] == "reg" for r in mine), "res": sum(r["kind"] == "res" for r in mine), "n_program": reestr.n_program(registry(), reestr.N_PRIOR_CSV)}


def check() -> list:
    """Только чтение: 42 пары по одной регистрации; sha карточки = текущая; регистрация раньше любого ряда; результат ровно один, если ряд dev записан."""
    bad, rs = [], rows()
    for s, h in S.PAIRS:
        reg = [r for r in rs if r["kind"] == "reg" and r["id"] == s.id and r.get("h") == str(h)]
        res = [r for r in rs if r["kind"] == "res" and r["id"] == s.id and r.get("h") == str(h)]
        if len(reg) != 1:
            bad.append(f"{s.id} h{h}: регистраций {len(reg)}")
            continue
        if f"карточка {S.card_sha()[:16]}" not in reg[0]["note"]:
            bad.append(f"{s.id} h{h}: sha карточки не совпадает с регистрацией")
        files = [S.series_path(s, h, w) for w in ("dev", "full") if S.series_path(s, h, w).exists()]
        if files and min(p.stat().st_mtime for p in files) < datetime.fromisoformat(reg[0]["time"]).timestamp():
            bad.append(f"{s.id} h{h}: ряд записан раньше регистрации")
        if files and len(res) != 1:
            bad.append(f"{s.id} h{h}: результатов {len(res)}")
    return bad
