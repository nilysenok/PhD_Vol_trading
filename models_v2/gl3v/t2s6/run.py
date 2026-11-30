"""T2S6: CLI XGBoost h22, устойчивость (`S6_CARD.md`). Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`) ничего не пишут.

status | control | register ID | compute ID | decide ID | record ID | full ID | fullcalc ID | recordfull ID | --check-card | --check-order
Счёт: `python3 -W ignore -m models_v2.gl3v.t2s6.run compute M50` (XGBoost `n_jobs = 2`). Регистрация — до счёта, решение — до регистрации следующей ступени лестницы.
Диагностика и показатели устойчивости — `t2s6.dx`, `t2s6.ustoj` (свои строки реестра `T2S6.DX`, `T2S6.U`).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s5 import cli
from models_v2.gl3v.t2s5.case import ADD_YEARS, DEV_YEARS
from models_v2.gl3v.t2s6 import calc, chain, spec as S

USAGE = __doc__
ALL_YEARS = tuple(range(2017, 2026))
CMDS = ("register", "compute", "decide", "record", "full", "fullcalc", "recordfull")


def control() -> int:
    """Вложение: база собственным движком (n_jobs = 2) = записанный ряд `T2S4.Kc` побитно (F, trees) по всем годам 2017–2025; сведения о моделях — в `T2S6.B_control_h22.json`."""
    C = S.C
    out = C.out / "T2S6.B_control_h22.json"
    calc.refuse_overwrite([out])
    cx = calc.make_ctx(C.h)
    df, inf = calc.series(cx, S.BASE_CFG, 42, ALL_YEARS)
    ref = pd.read_parquet(S.KC_FILE).sort_values(["date", "ticker"], ignore_index=True)
    got = df.sort_values(["date", "ticker"], ignore_index=True)
    if not (len(ref) == len(got) and np.array_equal(got["F"].to_numpy(), ref["F"].to_numpy()) and np.array_equal(got["trees"].to_numpy(), ref["trees"].to_numpy())):
        raise SystemExit("T2S4.Kc: движок t2s6 не совпал с записанным рядом побитно — ничего не записано")
    out.write_text(json.dumps({"id": C.base_label, "cfg": S.BASE_CFG.__dict__, "models": inf}, indent=1, sort_keys=True, default=str))
    print("T2S4.Kc: побитно совпал по F и trees, 9 лет")
    return 0


def check_order() -> int:
    """Порядок: ряд записан не раньше регистрации; все строки `T2S6.*` (кандидаты, `DX`, `U`) не раньше карточки; full — только принятым."""
    C = S.C
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PREFIX + ".") and r["h"] == str(C.h)]
    card = [r for r in rows if r["id"] == f"{S.PREFIX}.CARD"]
    cand = rows
    bad = [] if not cand else ([f"{S.PREFIX}.CARD нет"] if not card else [])
    if card and card[0]["params_sha"] != reg.sha_files([C.card]):
        bad.append("sha карточки не совпал")
    mt = C.mtimes()
    for r in cand:
        if card and r["time"] < card[0]["time"]:
            bad.append(f"{r['id']}: раньше карточки")
        if r["id"] in mt and datetime.fromtimestamp(mt[r["id"]]).isoformat(timespec="seconds") < r["time"]:
            bad.append(f"{r['id']}: ряд записан раньше регистрации")
    acc = {r["id"] for r in chain.status(C) if r["status"] == "принята"}
    full_bad = [r["id"] for r in cand if r["id"].endswith(".full") and r["id"].split(".")[1] not in acc]
    for r in chain.status(C):
        print(r["id"], r["status"])
    print("нарушений порядка:", bad if bad else 0, "| full без принятия:", full_bad if full_bad else 0)
    return 1 if bad or full_bad else 0


def record_full(k: str) -> None:
    C = S.C
    i = f"{C.rid(k)}.full"
    if i not in {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(C.h)}:
        reestr.record(i, sel.m17_pair(chain.raw_of(C, k, "full"), chain.fin_of(C, k, "full"), C.h, "full")["M17"], h=C.h)


def run(cmd: str, k: str) -> int:
    C = S.C
    d = chain.dec(C)
    if cmd == "record":
        cli.record(C, k)
    elif cmd in ("full", "fullcalc"):
        if k not in d or not d[k]["accepted"]:
            raise SystemExit(f"{k}: full только принятой ступени — ничего не записано")
        cfg = chain.cfg_of(C, k)
        if cmd == "full":
            print("новых строк:", C.register_full(k, cfg))
        elif k in C.reuse:
            print(f"{k}: ряд базы содержит все годы — расчёт добавки не нужен")
        else:
            C.registered(k, cfg, "add")
            calc.compute(cfg, C.files(k, "add", cfg.seeds), ADD_YEARS, {"id": f"{C.rid(k)}.full", "stage": "add", "code_sha": C.code_sha(), "params_sha": C.params_sha(k, cfg, "add")})
    elif cmd == "recordfull":
        record_full(k)
    elif cmd == "decide":
        r = chain.decide(C, k)
        print(k, "принята" if r["accepted"] else "не принята", f"потеря {r['ni']['loss_pct']:+.3f} %, верхняя 90 % {r['ni']['upper90_pct']:+.3f} %, КЛ {r['pick']}")
    elif k not in chain.next_ids(C):
        raise SystemExit(f"{k}: ступень не к счёту (к счёту: {chain.next_ids(C)}) — ничего не записано")
    elif cmd == "register":
        print("новых строк:", C.register(k, chain.cfg_of(C, k), C.cand[k][1] if k in C.cand else "сочетание вершин принятых лестниц"))
    elif k in C.reuse:
        raise SystemExit(f"{k}: ряд готов (ряд базы) — расчёт не требуется")
    else:
        cfg = chain.cfg_of(C, k)
        C.registered(k, cfg)  # отказ до любой записи, если регистрации нет или ключ/код другие
        calc.compute(cfg, C.files(k, "dev", cfg.seeds), DEV_YEARS, {"id": C.rid(k), "stage": "dev", "code_sha": C.code_sha(), "params_sha": C.params_sha(k, cfg)})
    return 0


def main(a: list) -> int:
    if a == ["--check-card"]:
        return cli.check_card(S.C)
    if a == ["--check-order"]:
        return check_order()
    if a == ["status"]:
        for r in chain.status(S.C):
            print(r["id"], r["status"])
        return 0
    if a == ["control"]:
        return control()
    if len(a) == 2 and a[0] in CMDS and (a[1] in S.C.cand or (a[1].startswith("K") and a[1][1:].isdigit())):
        return run(*a)
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
