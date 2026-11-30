"""T2S5 / T3S4: общие команды CLI случая (регистрация, расчёт, решение, запись результатов, проверки порядка). Движок (`compute`) и `control` передаёт вызывающий.

Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`) ничего не пишут. Расчёт без регистрации отказывает до создания каталога и файлов.
"""
from __future__ import annotations

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s5 import lad
from models_v2.gl3v.t2s5.case import ADD_YEARS, DEV_YEARS, Case

CMDS = ("register", "compute", "decide", "record", "full", "fullcalc", "recordfull")


def check_card(C: Case) -> int:
    rows = [r for r in reestr.read() if r["id"].startswith(C.prefix + ".") and r["kind"] == "reg" and r["h"] == str(C.h)]
    card = [r for r in rows if r["id"] == f"{C.prefix}.CARD"]
    if not card:
        print(f"h{C.h}: {C.prefix}.CARD в реестре нет; строк {C.prefix}.* без карточки:", len(rows))
        return 1 if rows else 0
    same = card[0]["params_sha"] == reg.sha_files([C.card])
    bad = [r["id"] for r in rows if r["time"] < card[0]["time"]]
    print(f"h{C.h}: карточка зарегистрирована {card[0]['time']}; sha совпал: {same}; строк раньше карточки: {bad if bad else 0}")
    return 0 if same and not bad else 1


def accepted_ids(C: Case) -> set:
    return {r["id"] for r in lad.status(C) if r["status"] == "принята"}


def check_order(C: Case) -> int:
    bad = reg.order_violations(C.prefix, C.h, C.mtimes(), reg.sha_files([C.card]))
    acc, pre = accepted_ids(C), C.rsuf("")
    full_bad = [r["id"] for r in reestr.read() if r["kind"] == "reg" and r["h"] == str(C.h) and r["id"].startswith(C.prefix + ".") and r["id"].endswith(".full") and r["id"][len(C.prefix) + 1:-5].removeprefix(pre) not in acc]
    for r in lad.status(C):
        print(f"h{C.h}", r["id"], r["status"])
    print(f"h{C.h}: нарушений порядка:", bad if bad else 0, "| full без принятия:", full_bad if full_bad else 0)
    return 1 if bad or full_bad else 0


def record(C: Case, k: str) -> None:
    """Результаты в реестр после решения: ряд — М17 dev выбранной версии; калибровки — М17 dev варианта (full не используется)."""
    d = lad.dec(C)[k]
    have = {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(C.h)}
    if C.rid(k) not in have:
        reestr.record(C.rid(k), d["dev"]["M17"], h=C.h)
    for c in d["cal_rows"]:
        if f"{C.rid(k)}.{c['variant']}" not in have:
            reestr.record(f"{C.rid(k)}.{c['variant']}", c["M17"], h=C.h)


def full(C: Case, k: str, do_calc: bool, engine) -> None:
    d = lad.dec(C)
    if k not in d or not d[k]["accepted"]:
        raise SystemExit(f"{k}: full только принятой ступени — ничего не записано")
    cfg = lad.cfg_of(C, k)
    if not do_calc:
        print("новых строк:", C.register_full(k, cfg))
        return
    C.registered(k, cfg, "add")
    engine.compute(cfg, C.files(k, "add", cfg.seeds), ADD_YEARS, {"id": f"{C.rid(k)}.full", "stage": "add", "code_sha": C.code_sha(), "params_sha": C.params_sha(k, cfg, "add")})


def record_full(C: Case, k: str) -> None:
    i = f"{C.rid(k)}.full"
    if i not in {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(C.h)}:
        reestr.record(i, sel.m17_pair(lad.raw_of(C, k, "full"), lad.fin_of(C, k, "full"), C.h, "full")["M17"], h=C.h)


def run_case(C: Case, a: list, engine, control) -> int:
    """a = [команда] или [команда, id ступени]."""
    if a == ["status"]:
        for r in lad.status(C):
            print(f"h{C.h}", r["id"], r["status"])
        return 0
    if a == ["control"]:
        return control(C)
    if len(a) != 2 or a[0] not in CMDS:
        return 2
    cmd, k = a
    known = set(C.cand) | {"S1"} | {f"K{m}" for m in range(2, 6)}
    if k not in known:
        return 2
    if cmd == "record":
        record(C, k)
    elif cmd in ("full", "fullcalc"):
        full(C, k, cmd == "fullcalc", engine)
    elif cmd == "recordfull":
        record_full(C, k)
    elif cmd == "decide":
        d = lad.decide(C, k)
        print(f"h{C.h}", k, "принята" if d["accepted"] else "не принята", f"потеря {d['ni']['loss_pct']:+.3f} %, верхняя 90 % {d['ni']['upper90_pct']:+.3f} %")
    elif k not in lad.next_ids(C):
        raise SystemExit(f"h{C.h} {k}: ступень не к счёту (к счёту: {lad.next_ids(C)}) — ничего не записано")
    elif cmd == "register":
        print("новых строк:", C.register(k, lad.cfg_of(C, k), C.desc(k)))
    else:
        cfg = lad.cfg_of(C, k)
        if k in C.reuse:
            raise SystemExit(f"{k}: ряд dev готов (вход, посчитан раньше) — расчёт dev не требуется")
        C.registered(k, cfg)  # отказ до любой записи, если регистрации нет или ключ/код другие
        engine.compute(cfg, C.files(k, "dev", cfg.seeds), DEV_YEARS, {"id": C.rid(k), "stage": "dev", "code_sha": C.code_sha(), "params_sha": C.params_sha(k, cfg)})
    return 0
