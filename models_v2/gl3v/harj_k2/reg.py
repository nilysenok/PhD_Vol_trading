"""HARJ-K2: регистрация пар (id `LS2.H{h}.{n}`, h) ДО счёта и запись результатов — только через `common/reestr.py` (блокировка, только дополняется). Единица N — пара (id, h);
14 пар: по семь ступеней (1а, 1б, 1в, 2, 3, 4, 5) на h = 1 и h = 5; ступень 6 не пересчитывается. Регистрация — после скана (SKAN.csv есть) и до первого обучения. Тесты передают `S.REGISTRY` во временный файл."""
from __future__ import annotations

from datetime import datetime

from models_v2.gl3v.common import reestr

from . import spec as S


def registry():
    return S.REGISTRY or reestr.REESTR


def rows() -> list:
    return reestr.read(registry())


def is_registered(st: S.St) -> bool:
    return any(r["kind"] == "reg" and r["id"] == st.id and r.get("h") == str(st.h) for r in rows())


def register_all() -> list:
    """Регистрация 14 пар: sha карточки круга 2, кода и входов — в примечании. Если хоть одна уже есть — отказ без записи (частичной регистрации не бывает)."""
    if not S.CARD.exists():
        raise SystemExit("карточка LESTNICA_KRUG2.md не записана")
    if not (S.DOCS / "SKAN.csv").exists():
        raise SystemExit("скан панели не выполнен (SKAN.csv нет): регистрация после скана, до обучения")
    done = [s.id for s in S.ALL if is_registered(s)]
    if done:
        raise SystemExit(f"уже зарегистрированы: {done}")
    code, card, inp = S.code_sha(), S.card_sha(), S.inputs_sha()
    for s in S.ALL:
        reestr.register(s.id, S.TEAM, S.CYCLE, "dev", code, S.params_sha(s), f"HARJ K2 ступень {s.name}; карточка {card[:16]}; код {code[:16]}; входы {inp[:16]}", path=registry(), h=s.h)
    return [s.id for s in S.ALL]


def need_registered() -> None:
    """Расчёт запрещён, пока не зарегистрированы все 14 пар, и после правки счётного кода или карточки."""
    miss = [s.id for s in S.ALL if not is_registered(s)]
    if miss:
        raise SystemExit(f"не зарегистрированы до счёта: {miss}")
    reg = [r for r in rows() if r["kind"] == "reg" and r["id"] in S.BY_ID]
    if any(r["code_sha"] != S.code_sha() for r in reg):
        raise SystemExit("sha счётного кода изменился после регистрации — расчёт остановлен")
    if any(f"карточка {S.card_sha()[:16]}" not in r["note"] for r in reg):
        raise SystemExit("карточка изменена после регистрации — расчёт остановлен")


def record(st: S.St, m17_dev: float) -> None:
    reestr.record(st.id, m17_dev, registry(), h=st.h)


def counts() -> dict:
    """Число записей реестра: все, наши reg / res, пар программы N."""
    rs = rows()
    mine = [r for r in rs if r["id"].startswith(S.PFX + ".")]
    return {"all": len(rs), "reg": sum(r["kind"] == "reg" for r in mine), "res": sum(r["kind"] == "res" for r in mine), "n_program": reestr.n_program(registry(), reestr.N_PRIOR_CSV)}


def check() -> list:
    """Только чтение: 14 пар по одной регистрации; sha карточки в регистрации = текущая; регистрация раньше любого ряда; результат ровно один, если ряд dev записан."""
    bad, rs = [], rows()
    for s in S.ALL:
        reg = [r for r in rs if r["kind"] == "reg" and r["id"] == s.id and r.get("h") == str(s.h)]
        res = [r for r in rs if r["kind"] == "res" and r["id"] == s.id and r.get("h") == str(s.h)]
        if len(reg) != 1:
            bad.append(f"{s.id}: регистраций {len(reg)}")
            continue
        if f"карточка {S.card_sha()[:16]}" not in reg[0]["note"]:
            bad.append(f"{s.id}: sha карточки не совпадает с регистрацией")
        files = [S.series_path(s.h, s.n, w) for w in ("dev", "full") if S.series_path(s.h, s.n, w).exists()]
        if files and min(p.stat().st_mtime for p in files) < datetime.fromisoformat(reg[0]["time"]).timestamp():
            bad.append(f"{s.id}: ряд записан раньше регистрации")
        if files and len(res) != 1:
            bad.append(f"{s.id}: результатов {len(res)}")
    return bad
