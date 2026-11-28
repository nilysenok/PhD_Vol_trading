"""Р5-SIMPLGB: CLI. Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`) ничего не пишут.

register <id> [full] | compute <id> dev|full | decide <id> | record <id> | chain | --check-card | --check-base | --check-chain
Счёт больше минуты — через `python3 -W ignore -m models_v2.gl3v.common.zapusk start --task … --model LightGBM --h 5 --threads 1 --out … -- <команда>`.
"""
from __future__ import annotations

import sys

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3s2 import chain, fit, sel, spec as S

USAGE = __doc__


def check_card() -> int:
    rows = [r for r in reestr.read() if r["id"].startswith("T3S2.") and r["kind"] == "reg"]
    card = [r for r in rows if r["id"] == "T3S2.CARD"]
    if not card:
        print("T3S2.CARD в реестре нет; строк T3S2.* без карточки:", len(rows))
        return 1 if rows else 0
    bad = [r["id"] for r in rows if r["time"] < card[0]["time"]]
    same = card[0]["params_sha"] == S.sha_files([S.CARD])
    print(f"карточка зарегистрирована {card[0]['time']}; sha совпал: {same}; строк T3S2.* раньше карточки: {bad if bad else 0}")
    return 0 if same and not bad else 1


def check_base() -> int:
    from models_v2.gl3v.us import sel as usel
    want = usel.m17_pair("L4", "KL1", "dev")["M17"]
    got = sel.m17_pair(S.BASE_ID, S.BASE_KL, "dev")["M17"]
    ok = abs(got - want) < 1e-12
    print(f"US.L4 {S.BASE_KL}: М17 dev {got:.10f}; прежний лист {want:.10f}; {'совпало' if ok else 'РАСХОЖДЕНИЕ'}")
    return 0 if ok else 1


def check_chain() -> int:
    reg = {r["id"]: r["time"] for r in reestr.read() if r["kind"] == "reg"}
    dec = {r["id"]: r for r in chain.load()}
    bad, order = [], [c[0] for c in S.CHAIN]
    for i, k in enumerate(order):
        if f"T3S2.{k}" in reg and i and order[i - 1] in dec and reg[f"T3S2.{k}"] < dec[order[i - 1]]["time"]:
            bad.append(f"{k}: зарегистрирован раньше решения {order[i - 1]}")
        if f"T3S2.{k}.full" in reg and not (k in dec and dec[k]["accepted"]):
            bad.append(f"{k}: full зарегистрирован без принятия на dev")
        if f"T3S2.{k}.full" in reg and reg[f"T3S2.{k}.full"] < dec[k]["time"]:
            bad.append(f"{k}: full зарегистрирован раньше решения")
    for r in chain.status():
        print(r["id"], r["status"])
    print("нарушений порядка:", bad if bad else 0)
    return 1 if bad else 0


def record(k: str) -> None:
    """Результаты в реестр после появления рядов: ряд — D1 dev исходного; калибровки — М17 dev варианта."""
    have = {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "res"}
    d = {r["id"]: r for r in chain.load()}[k]
    if (S.series_id(k), "5") not in have and k != "KL0":
        reestr.record(S.series_id(k), sel.m17_pair(k, "KL0", "dev")["D1"], h=S.H)
    for c in d["cal_rows"]:
        if (f"T3S2.{k}.{c['variant']}", "5") not in have:
            reestr.record(f"T3S2.{k}.{c['variant']}", c["M17"], h=S.H)
    if k == "KL0" and ("T3S2.KL0", "5") not in have:
        reestr.record("T3S2.KL0", d["dev"]["M17"], h=S.H)


def _state_of(k: str, stage: str) -> dict:
    rows = {r["id"]: r for r in chain.status()}
    if k not in rows or rows[k]["status"] not in (("не считался",) if stage == "dev" else ("принята",)):
        raise SystemExit(f"{k}: для этапа {stage} недопустим (статус: {rows.get(k, {}).get('status')}) — ничего не записано")
    return rows[k]["state"]


def main(a: list) -> int:
    flags = {"--check-card": check_card, "--check-base": check_base, "--check-chain": check_chain}
    if len(a) == 1 and a[0] in flags:
        return flags[a[0]]()
    if a == ["chain"]:
        for r in chain.status():
            print(r["id"], r["dim"], r["status"])
        n = chain.next_candidate()
        print("следующий к счёту:", n["id"] if n else None)
        return 0
    ids = {c[0] for c in S.CHAIN}
    if len(a) >= 2 and a[0] in ("register", "compute", "decide", "record") and a[1] in ids:
        k, stage = a[1], (a[2] if len(a) > 2 else "dev")
        if stage not in ("dev", "full") or len(a) > 3 or (a[0] in ("decide", "record") and len(a) > 2):
            print(USAGE)
            return 2
        if a[0] == "decide":
            d = chain.decide(k)
            print(k, "принята" if d["accepted"] else "не принята", f"потеря {d['ni']['loss_pct']:+.3f} %, верхняя 90 % {d['ni']['upper90_pct']:+.3f} %")
        elif a[0] == "record":
            record(k)
        elif a[0] == "register":
            print("новых строк:", S.register(k, _state_of(k, stage), stage))
        elif k == "KL0":
            raise SystemExit("KL0: нового ряда нет")
        else:
            fit.compute(k, _state_of(k, "dev") if stage == "dev" else {r["id"]: r for r in chain.status()}[k]["state"], stage)
        return 0
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
