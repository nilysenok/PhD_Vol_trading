"""T2S7: CLI XGBoost h22, ES-потолок как улучшение (`S7_CARD.md`). Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`) ничего не пишут.

status | winner | control | register ID | compute ID | decide ID | record ID | full ID | fullcalc ID | recordfull ID | --check-card | --check-order
Счёт: `python3 -W ignore -m models_v2.gl3v.t2s7.run compute E80` (XGBoost `n_jobs = 2`). Регистрация — до счёта, решение — после ряда dev всех зёрен; full — только принятой.
Показатели устойчивости — `t2s7.ustoj` (своя строка реестра `T2S7.U`).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s5 import cli
from models_v2.gl3v.t2s5.case import ADD_YEARS, DEV_YEARS
from models_v2.gl3v.t2s6 import calc
from models_v2.gl3v.t2s7 import dec, spec as S

USAGE = __doc__
ALL_YEARS = tuple(range(2017, 2026))
CMDS = ("register", "compute", "decide", "record", "full", "fullcalc", "recordfull")


def control() -> int:
    """Вложение: движок листа на спецификации базы (3 зерна, потолок 51) = ряды `T2S4.D3` побитно (F, trees) за 2017–2025; зерно 42 = ряд `T2S4.Kc` побитно. Сведения о моделях — в `T2S7.B_control_h22.json`."""
    C = S.C
    out = C.control_path()
    calc.refuse_overwrite([out])
    cx, models = calc.make_ctx(C.h), []
    for s, p in zip(C.seeds, C.base_dev):
        df, inf = calc.series(cx, S.BASE_CFG, s, ALL_YEARS)
        models += inf
        ref = pd.read_parquet(p).sort_values(["date", "ticker"], ignore_index=True)
        got = df.sort_values(["date", "ticker"], ignore_index=True)
        if not (len(ref) == len(got) and np.array_equal(got["F"].to_numpy(), ref["F"].to_numpy()) and np.array_equal(got["trees"].to_numpy(), ref["trees"].to_numpy())):
            raise SystemExit(f"зерно {s}: движок t2s7 не совпал с рядом T2S4.D3 побитно — ничего не записано")
        if s == 42:
            kc = pd.read_parquet(S.KC_FILE).sort_values(["date", "ticker"], ignore_index=True)
            if not (np.array_equal(kc["F"].to_numpy(), got["F"].to_numpy()) and np.array_equal(kc["trees"].to_numpy(), got["trees"].to_numpy())):
                raise SystemExit("зерно 42: ряд T2S4.Kc не совпал с движком побитно — ничего не записано")
    out.write_text(json.dumps({"id": C.base_label, "cfg": S.BASE_CFG.__dict__, "models": models}, indent=1, sort_keys=True, default=str))
    print("T2S4.D3 (зёрна 42–44) и T2S4.Kc (зерно 42): побитно совпали по F и trees, 9 лет")
    return 0


def check_order() -> int:
    """Порядок: ряд записан не раньше регистрации; все строки `T2S7.*` не раньше карточки; full — только принятым."""
    C = S.C
    bad = reg.order_violations(C.prefix, C.h, C.mtimes(), reg.sha_files([C.card]))
    acc = {r["id"] for r in dec.status(C) if r["status"] == "принята"}
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PREFIX + ".") and r["h"] == str(C.h)]
    full_bad = [r["id"] for r in rows if r["id"].endswith(".full") and r["id"].split(".")[1] not in acc]
    for r in dec.status(C):
        print(r["id"], r["status"])
    print("нарушений порядка:", bad if bad else 0, "| full без принятия:", full_bad if full_bad else 0)
    return 1 if bad or full_bad else 0


def record_full(k: str) -> None:
    C = S.C
    i = f"{C.rid(k)}.full"
    if i not in {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(C.h)}:
        reestr.record(i, sel.m17_pair(dec.raw_of(C, k, "full"), dec.fin_of(C, k, "full"), C.h, "full")["M17"], h=C.h)


def run(cmd: str, k: str) -> int:
    C = S.C
    if cmd == "record":
        cli.record(C, k)
    elif cmd in ("full", "fullcalc"):
        d = dec.dec(C)
        if k not in d or not d[k]["accepted"]:
            raise SystemExit(f"{k}: full только принятой ступени — ничего не записано")
        cfg = C.cfg_of(k)
        if cmd == "full":
            print("новых строк:", C.register_full(k, cfg))
        else:
            C.registered(k, cfg, "add")
            calc.compute(cfg, C.files(k, "add", cfg.seeds), ADD_YEARS, {"id": f"{C.rid(k)}.full", "stage": "add", "code_sha": C.code_sha(), "params_sha": C.params_sha(k, cfg, "add")})
    elif cmd == "recordfull":
        record_full(k)
    elif cmd == "decide":
        r = dec.decide(C, k)
        print(k, "принята" if r["accepted"] else "не принята", "A:", {a: bool(v) for a, v in r["A"]["A"].items()}, f"эффект D1 {r['A']['gain_pct']:+.3f} %, КЛ {r['pick']}")
    elif k not in dec.next_ids(C):
        raise SystemExit(f"{k}: ступень не к счёту (к счёту: {dec.next_ids(C)}) — ничего не записано")
    elif cmd == "register":
        print("новых строк:", C.register(k, C.cfg_of(k), C.cand[k][1]))
    else:
        cfg = C.cfg_of(k)
        C.registered(k, cfg)  # отказ до любой записи, если регистрации нет или ключ/код другие
        calc.compute(cfg, C.files(k, "dev", cfg.seeds), DEV_YEARS, {"id": C.rid(k), "stage": "dev", "code_sha": C.code_sha(), "params_sha": C.params_sha(k, cfg)})
    return 0


def main(a: list) -> int:
    if a == ["--check-card"]:
        return cli.check_card(S.C)
    if a == ["--check-order"]:
        return check_order()
    if a == ["status"]:
        for r in dec.status(S.C):
            print(r["id"], r["status"])
        return 0
    if a == ["winner"]:
        print("принятая версия:", dec.winner(S.C))
        return 0
    if a == ["control"]:
        return control()
    if len(a) == 2 and a[0] in CMDS and a[1] in S.C.cand:
        return run(*a)
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
