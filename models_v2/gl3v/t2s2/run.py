"""Р5-SIMPXGB: CLI. Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`) ничего не пишут.

list H | chain H | register ID H | compute ID H | record ID H | base H | time H | --check-card | --check-base | --check-chain
"""
from __future__ import annotations

import json
import sys

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s2 import chain, sel, spec as S

USAGE = __doc__
FIX_DEV = {5: 0.3801950758, 22: 0.5521706571}  # `STAT/NI_FIX.csv`: m17_dev_fix_simple базы со своей КЛ


def check_card() -> int:
    rows = [r for r in reestr.read() if r["id"].startswith("T2S2.") and r["kind"] == "reg"]
    card = [r for r in rows if r["id"] == "T2S2.CARD"]
    if not card:
        print("T2S2.CARD в реестре нет; строк T2S2.* без карточки:", len(rows))
        return 1 if rows else 0
    bad = [r["id"] for r in rows if r["time"] < card[0]["time"]]
    same = card[0]["params_sha"] == S.sha_files([S.CARD])
    print(f"карточка зарегистрирована {card[0]['time']}; sha совпал: {same}; строк T2S2.* раньше карточки: {bad if bad else 0}")
    return 0 if same and not bad else 1


def check_base() -> int:
    bad = 0
    for h, want in FIX_DEV.items():
        got = sel.m17_pair("B", h, S.BASE_KL[h], "dev")["M17"]
        ok = abs(got - want) < 1e-9
        bad += not ok
        print(f"{S.BASE_LABEL[h]} {S.BASE_KL[h]} h{h}: М17 dev {got:.10f}; NI_FIX {want:.10f}; {'совпало' if ok else 'РАСХОЖДЕНИЕ'}")
    return 1 if bad else 0


def allowed(k: str, h: int) -> None:
    """Ступень лестницы — только после принятия предыдущей; комбинация — только по плану карточки §3."""
    if k in S.CAND[h]:
        d = S.CAND[h][k][0]
        for r in chain.ladder_status(h, d)[:S.ladder(h, d).index(k)]:
            if r["state"] != "принята":
                raise SystemExit(f"{k} h{h}: предыдущая ступень {r['id']} не принята — регистрация и счёт запрещены (50)")
        return
    nc = chain.next_combo(h)
    if k in chain.combos(h) or (nc and nc["id"] == k):
        return
    raise SystemExit(f"{k} h{h}: нет такой ступени и комбинация не по плану (карточка §3)")


def check_chain() -> int:
    bad, reg = [], {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "reg"}
    for h in S.HS:
        for d in S.DIMS:
            stop = False
            for r in chain.ladder_status(h, d):
                if stop and (f"T2S2.{r['id']}", str(h)) in reg:
                    bad.append(f"h{h} {r['id']}: зарегистрирован после остановки лестницы")
                stop = stop or r["state"] == "не принята"
            print(f"h{h}", d, [(r["id"], r["state"]) for r in chain.ladder_status(h, d)])
    print("нарушений порядка:", bad if bad else 0)
    return 1 if bad else 0


def record(k: str, h: int) -> None:
    """Результаты в реестр после появления ряда: ряд — D1 full; калибровки — М17 dev варианта."""
    have = {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "res"}
    if (f"T2S2.{k}", str(h)) not in have:
        reestr.record(f"T2S2.{k}", sel.d1_full(k, h), h=h)
    for r in sel.rows_dev(k, h)[0]:
        if (f"T2S2.{k}.{r['variant']}", str(h)) not in have:
            reestr.record(f"T2S2.{k}.{r['variant']}", r["M17"], h=h)


def do_register(k: str, h: int) -> None:
    allowed(k, h)
    if k in S.CAND[h]:
        print("новых строк:", S.register(k, S.cfg_of(h, k), S.CAND[h][k][1]))
        return
    nc = chain.next_combo(h)
    cs = chain.combos(h)
    if k not in cs:
        cs[k] = {"tips": nc["tips"], "cfg": nc["cfg"]}
        S.OUT.mkdir(parents=True, exist_ok=True)
        chain.combos_path(h).write_text(json.dumps(cs, indent=1, sort_keys=True))
    print("новых строк:", S.register(k, S.Cfg(**cs[k]["cfg"]), chain.desc_of(k, h)))


def main(a: list) -> int:
    if a == ["--check-card"]:
        return check_card()
    if a == ["--check-base"]:
        return check_base()
    if a == ["--check-chain"]:
        return check_chain()
    if len(a) == 2 and a[0] in ("list", "chain", "base", "time") and a[1] in ("5", "22"):
        h = int(a[1])
        if a[0] == "list":
            print({k: v[1] for k, v in S.CAND[h].items()})
        elif a[0] == "chain":
            for d in S.DIMS:
                print(d, [(r["id"], r["state"]) for r in chain.ladder_status(h, d)])
            print("к счёту:", chain.pending(h), "комбинация:", chain.next_combo(h))
        else:
            from models_v2.gl3v.t2s2 import cplx
            cplx.measure_base(h) if a[0] == "base" else cplx.measure_times(h, chain.all_done(h))
        return 0
    if len(a) == 3 and a[0] in ("register", "compute", "record") and a[2] in ("5", "22"):
        k, h = a[1], int(a[2])
        if a[0] == "register":
            do_register(k, h)
        elif a[0] == "record":
            record(k, h)
        else:
            allowed(k, h)
            from models_v2.gl3v.t2s2 import calc
            calc.compute(k, chain.cfg_by_id(k, h))
        return 0
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
