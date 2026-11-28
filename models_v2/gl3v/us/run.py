"""Р4-T23S, часть 1: CLI. Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`) ничего не пишут.

register <id> | compute <id> | record <id> | chain <LGB|XGB> | --check-card | --check-base | --check-chain
"""
from __future__ import annotations

import sys

from models_v2.gl3v.common import reestr
from models_v2.gl3v.us import chain, sel, spec as S

USAGE = __doc__
FIX_DEV = {"U5": 0.3765746035, "Kv": 0.3801950758}  # `STAT/NI_FIX.csv`: m17_dev_fix_simple (свой ключ), КЛ1


def check_card() -> int:
    rows = [r for r in reestr.read() if r["id"].startswith("US.") and r["kind"] == "reg"]
    card = [r for r in rows if r["id"] == "US.CARD"]
    if not card:
        print("US.CARD в реестре нет; строк US.* без карточки:", len(rows))
        return 1 if rows else 0
    bad = [r["id"] for r in rows if r["time"] < card[0]["time"]]
    same = card[0]["params_sha"] == S.sha_files([S.CARD])
    print(f"карточка зарегистрирована {card[0]['time']}; sha совпал: {same}; строк US.* раньше карточки: {bad if bad else 0}")
    return 0 if same and not bad else 1


def check_base() -> int:
    bad = 0
    for k, want in FIX_DEV.items():
        got = sel.m17_pair(k, chain.BASE_KL, "dev")["M17"]
        ok = abs(got - want) < 1e-9
        bad += not ok
        print(f"{S.series_id(k)} {chain.BASE_KL}: М17 dev {got:.10f}; NI_FIX {want:.10f}; {'совпало' if ok else 'РАСХОЖДЕНИЕ'}")
    return 1 if bad else 0


def _allowed(k: str) -> None:
    fam = S.CAND[k][0]
    order = S.CHAIN[fam]
    for p in order[:order.index(k)]:
        if not any(r["id"] == p and r["state"] == "принята" for r in chain.status(fam)):
            raise SystemExit(f"{k}: предыдущий кандидат {p} не принят по (42) — регистрация и счёт запрещены (карточка §1)")


def check_chain() -> int:
    bad = []
    for fam in S.CHAIN:
        st = chain.status(fam)
        reg = {r["id"] for r in reestr.read() if r["kind"] == "reg"}
        stop = False
        for r in st:
            if stop and f"US.{r['id']}" in reg and r["id"] != "L1":
                bad.append(f"{r['id']}: зарегистрирован после остановки цепочки")
            stop = stop or r["state"] == "не принята"
        print(fam, [(r["id"], r["state"]) for r in st])
    print("нарушений порядка:", bad if bad else 0)
    return 1 if bad else 0


def record(k: str) -> None:
    """Результаты в реестр после появления рядов: ряд — D1 full; калибровки — М17 dev варианта (ряд обязан быть на диске раньше строки)."""
    have = {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "res"}
    if k != "L1" and (f"US.{k}", "5") not in have:
        reestr.record(f"US.{k}", sel.d1_full(k), h=S.H)
    for r in sel.rows_dev(k)[0]:
        if (f"US.{k}.{r['variant']}", "5") not in have:
            reestr.record(f"US.{k}.{r['variant']}", r["M17"], h=S.H)


def main(a: list) -> int:
    if a == ["--check-card"]:
        return check_card()
    if a == ["--check-base"]:
        return check_base()
    if a == ["--check-chain"]:
        return check_chain()
    if len(a) == 2 and a[0] == "chain" and a[1] in S.CHAIN:
        for r in chain.status(a[1]):
            print(r["id"], r["state"], r.get("pick", ""))
        print("следующий к счёту:", chain.next_to_compute(a[1]))
        return 0
    if len(a) == 2 and a[0] in ("register", "compute", "record") and a[1] in S.CAND:
        k = a[1]
        if a[0] == "register":
            _allowed(k)
            print("новых строк:", S.register(k))
        elif a[0] == "record":
            record(k)
        elif k == "L1":
            raise SystemExit("L1 = T3c6.U5s: ряд цикла 6 не пересчитывается")
        elif S.CAND[k][0] == "XGB":
            from models_v2.gl3v.us import xgbc
            xgbc.compute(k)
        else:
            from models_v2.gl3v.us import lgbc
            lgbc.compute(k)
        return 0
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
