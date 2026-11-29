"""T3S3: CLI. Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`) ничего не пишут.

status | control | register ID | compute ID | decide ID | record ID | full ID | fullcalc ID | recordfull ID | --check-card | --check-order | --check-base
ID — G250 | ABL | S1. `compute` — dev 2017–2021 (три зерна, у S1 одно); `full`/`fullcalc` — регистрация и расчёт добавки 2022–2025 только принятой ступени. LightGBM `n_jobs = 4`.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t3s3 import chain, fit, spec as S

USAGE = __doc__


def check_card() -> int:
    rows = [r for r in reestr.read() if r["id"].startswith(S.PREFIX + ".") and r["kind"] == "reg"]
    card = [r for r in rows if r["id"] == f"{S.PREFIX}.CARD"]
    if not card:
        print(f"{S.PREFIX}.CARD в реестре нет; строк {S.PREFIX}.* без карточки:", len(rows))
        return 1 if rows else 0
    same = card[0]["params_sha"] == reg.sha_files([S.CARD])
    bad = [r["id"] for r in rows if r["time"] < card[0]["time"]]
    print(f"карточка зарегистрирована {card[0]['time']}; sha совпал: {same}; строк раньше карточки: {bad if bad else 0}")
    return 0 if same and not bad else 1


def mtimes() -> dict:
    out = {}
    for k in S.ORDER:
        cfg = chain.cfg_of(k)
        for st, i in (("dev", f"{S.PREFIX}.{S.rid(k)}"), ("add", f"{S.PREFIX}.{S.rid(k)}.full")):
            fs = S.files(k, st, cfg.seeds)
            if all(p.exists() for p in fs):
                out[i] = min(p.stat().st_mtime for p in fs)
    return out


def check_order() -> int:
    bad = reg.order_violations(S.PREFIX, S.H, mtimes(), reg.sha_files([S.CARD]))
    acc = {r["id"] for r in chain.status() if r["status"] == "принята"}
    full_bad = [r["id"] for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PREFIX + ".") and r["id"].endswith(".full") and r["id"].split(".")[2] not in acc]
    for r in chain.status():
        print(r["id"], r["status"])
    print("нарушений порядка:", bad if bad else 0, "| full без принятия:", full_bad if full_bad else 0)
    return 1 if bad or full_bad else 0


def control() -> int:
    """Вложение: «R2 с ES и тремя зёрнами» тем же кодом = `T3S2.R2.h5.s{42,43,44}` (dev) и `T3S2.R2.full.h5.s*` (2022–2025) побитно; сведения о моделях — `T3S3.h5.B_control.json`."""
    out = S.OUT / "T3S3.h5.B_control.json"
    fit.refuse_overwrite([out])
    models, mat = [], None
    from models_v2.gl3v.t3 import eng
    from models_v2.gl3v.t3s2 import spec as S2
    mat = eng.matrix(fit.H, S2.spec_of(fit.STATE)[0]["feat"], "full")
    for seed, pd_, pa in zip(S.SEEDS, S.BASE_FILES["dev"], S.BASE_FILES["add"]):
        fc, meta, _ = fit.forecast(S.BASE_CFG, seed, S.DEV_YEARS + S.ADD_YEARS, mat)
        ref = pd.concat([pd.read_parquet(pd_), pd.read_parquet(pa)]).sort_values(["date", "ticker"], ignore_index=True)
        got = fc.sort_values(["date", "ticker"], ignore_index=True)
        if len(ref) != len(got) or not np.array_equal(got["f"].to_numpy(), ref["f"].to_numpy()):
            raise SystemExit(f"R2 зерно {seed}: код t3s3 не совпал с записанным рядом побитно — ничего не записано")
        models += [dict(m, seed=seed) for m in meta]
    out.write_text(json.dumps({"id": S.BASE_LABEL, "cfg": S.BASE_CFG.__dict__, "models": models}, indent=1, sort_keys=True, default=str))
    print("R2: побитно совпал, 3 зерна × 9 лет")
    return 0


def check_base() -> int:
    want = json.loads((S.ROOT / "docs/otchety/gl3v/T3/S2/S2_DECISIONS.json").read_text())["decisions"]
    want = next(r for r in want if r["id"] == "R2")["dev"]["M17"]
    got = sel.m17_pair(chain.base_raw(), chain.base_fin(), S.H, "dev")["M17"]
    ok = abs(got - want) < 1e-9
    print(f"{S.BASE_LABEL} {S.BASE_KL}: М17 dev {got:.10f}; S2_DECISIONS {want:.10f}; {'совпало' if ok else 'РАСХОЖДЕНИЕ'}")
    return 0 if ok else 1


def record(k: str) -> None:
    d = {r["id"]: r for r in chain.load()}[k]
    have = {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}
    if f"{S.PREFIX}.{S.rid(k)}" not in have:
        reestr.record(f"{S.PREFIX}.{S.rid(k)}", d["dev"]["M17"], h=S.H)
    for c in d.get("cal_rows", []):
        if f"{S.PREFIX}.{S.rid(k)}.{c['variant']}" not in have:
            reestr.record(f"{S.PREFIX}.{S.rid(k)}.{c['variant']}", c["M17"], h=S.H)


def full(k: str, do_calc: bool) -> None:
    d = {r["id"]: r for r in chain.load()}
    if k not in d or not d[k]["accepted"]:
        raise SystemExit(f"{k}: full только принятой ступени — ничего не записано")
    cfg = chain.cfg_of(k)
    if not do_calc:
        print("новых строк:", S.register_full(k, cfg))
        return
    S.registered(k, cfg, "add")
    fit.compute(cfg, S.files(k, "add", cfg.seeds), S.ADD_YEARS, {"id": f"{S.PREFIX}.{S.rid(k)}.full", "stage": "add", "code_sha": S.code_sha(), "params_sha": S.params_sha(k, cfg, "add")})


def record_full(k: str) -> None:
    i = f"{S.PREFIX}.{S.rid(k)}.full"
    if i not in {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}:
        reestr.record(i, sel.m17_pair(chain.raw_of(k, "full"), chain.fin_of(k, "full"), S.H, "full")["M17"], h=S.H)


def main(a: list) -> int:
    flags = {"--check-card": check_card, "--check-order": check_order, "--check-base": check_base}
    if len(a) == 1 and a[0] in flags:
        return flags[a[0]]()
    if a == ["status"]:
        for r in chain.status():
            print(r["id"], r["status"])
        return 0
    if a == ["control"]:
        return control()
    if len(a) == 2 and a[0] in ("register", "compute", "decide", "record", "full", "fullcalc", "recordfull") and a[1] in S.CAND:
        k = a[1]
        if a[0] == "record":
            record(k)
        elif a[0] in ("full", "fullcalc"):
            full(k, a[0] == "fullcalc")
        elif a[0] == "recordfull":
            record_full(k)
        elif k not in chain.next_ids() and a[0] != "decide":
            raise SystemExit(f"{k}: ступень не к счёту (к счёту: {chain.next_ids()}) — ничего не записано")
        elif a[0] == "register":
            print("новых строк:", S.register(k, chain.cfg_of(k)))
        elif a[0] == "compute":
            cfg = chain.cfg_of(k)
            S.registered(k, cfg)
            fit.compute(cfg, S.files(k, "dev", cfg.seeds), S.DEV_YEARS, {"id": f"{S.PREFIX}.{S.rid(k)}", "stage": "dev", "code_sha": S.code_sha(), "params_sha": S.params_sha(k, cfg)})
        else:
            d = chain.decide(k)
            print(k, "принята" if d["accepted"] else "не принята", f"потеря {d['ni']['loss_pct']:+.3f} %, верхняя 90 % {d['ni']['upper90_pct']:+.3f} %")
        return 0
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
