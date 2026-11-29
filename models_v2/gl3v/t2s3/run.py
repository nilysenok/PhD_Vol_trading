"""T2S3: CLI. Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`) ничего не пишут.

status | control | register ID | compute ID | decide ID | record ID | full ID | recordfull ID | --check-card | --check-order | --check-base
`compute` — dev 2017–2021 (три зерна, у S1 одно); `full` — регистрация и расчёт добавки 2022–2025 только принятой ступени. XGBoost `n_jobs = 4`.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s3 import chain, spec as S
from models_v2.gl3v.t2s4 import calc, reg, sel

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
    for r in chain.status():
        k = r["id"]
        try:
            cfg = chain.cfg_of(k)
        except (SystemExit, KeyError):
            continue
        for st, rid in (("dev", f"{S.PREFIX}.{k}"), ("add", f"{S.PREFIX}.{k}.full")):
            fs = S.files(k, st, cfg.seeds)
            if all(p.exists() for p in fs):
                out[rid] = min(p.stat().st_mtime for p in fs)
    return out


def check_order() -> int:
    bad = reg.order_violations(S.PREFIX, S.H, mtimes(), reg.sha_files([S.CARD]))
    full_bad = [r["id"] for r in reestr.read() if r["kind"] == "reg" and r["id"].endswith(".full") and r["id"].startswith(S.PREFIX + ".")
                and r["id"][len(S.PREFIX) + 1:-5] not in {x["id"] for x in chain.status() if x["status"] == "принята"}]
    for r in chain.status():
        print(r["id"], r["status"])
    print("нарушений порядка:", bad if bad else 0, "| full без принятия:", full_bad if full_bad else 0)
    return 1 if bad or full_bad else 0


def control() -> int:
    """Вложение: «глубина 8, ES 764, переобучение каждый год, три зерна» собственным движком = `T2-FULL_h1_s{42,43,44}` побитно (2017–2025); сведения — `B_control_h1.json`."""
    out = S.OUT / "B_control_h1.json"
    calc.refuse_overwrite([out])
    S.OUT.mkdir(parents=True, exist_ok=True)
    cx, info = calc.make_ctx(S.H), []
    for seed, p in zip(S.SEEDS, S.BASE_FILES):
        df, inf = calc.series(cx, S.BASE_CFG, seed, S.DEV_YEARS + S.ADD_YEARS)
        ref = pd.read_parquet(p)
        ref = ref[ref["step"] <= 2025].sort_values(["date", "ticker"], ignore_index=True)
        got = df.sort_values(["date", "ticker"], ignore_index=True)
        if not (np.array_equal(got["F"].to_numpy(), ref["F"].to_numpy()) and np.array_equal(got["trees"].to_numpy(), ref["trees"].to_numpy())):
            raise SystemExit(f"T2-FULL зерно {seed}: движок не совпал с записанным рядом побитно — ничего не записано")
        info += inf
    out.write_text(json.dumps({"id": S.BASE_LABEL, "cfg": S.BASE_CFG.__dict__, "models": info}, indent=1, sort_keys=True, default=str))
    print("T2-FULL: побитно совпал по F и trees, 3 зерна × 9 лет")
    return 0


def check_base() -> int:
    m = sel.m17_pair(chain.base_raw(), chain.base_fin(), S.H, "dev")["M17"]
    ok = abs(m - 0.2850326597) < 1e-9
    print(f"{S.BASE_LABEL} {S.BASE_KL}: М17 dev {m:.10f}; NI_FIX 0.2850326597; {'совпало' if ok else 'РАСХОЖДЕНИЕ'}")
    return 0 if ok else 1


def record(k: str) -> None:
    d = {r["id"]: r for r in chain.load()}[k]
    have = {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}
    if f"{S.PREFIX}.{k}" not in have:
        reestr.record(f"{S.PREFIX}.{k}", d["dev"]["M17"], h=S.H)
    for c in d["cal_rows"]:
        if f"{S.PREFIX}.{k}.{c['variant']}" not in have:
            reestr.record(f"{S.PREFIX}.{k}.{c['variant']}", c["M17"], h=S.H)


def full(k: str, do_calc: bool) -> None:
    d = {r["id"]: r for r in chain.load()}
    if k not in d or not d[k]["accepted"]:
        raise SystemExit(f"{k}: full только принятой ступени — ничего не записано")
    cfg = chain.cfg_of(k)
    if not do_calc:
        print("новых строк:", S.register_full(k, cfg))
        return
    S.registered(k, cfg, "add")
    calc.compute(cfg, S.files(k, "add", cfg.seeds), S.ADD_YEARS, S.meta_path(k, "add"),
                 {"id": f"{S.PREFIX}.{k}.full", "code_sha": S.code_sha(), "params_sha": S.params_sha(k, cfg, "add")})


def record_full(k: str) -> None:
    """Результат добавки в реестр: М17 full версии (с её КЛ) — результат принятой ступени, не выбор (70)."""
    rid = f"{S.PREFIX}.{k}.full"
    if rid not in {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}:
        reestr.record(rid, sel.m17_pair(chain.raw_of(k, "full"), chain.fin_of(k, "full"), S.H, "full")["M17"], h=S.H)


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
    if len(a) == 2 and a[0] in ("register", "compute", "decide", "record", "full", "fullcalc", "recordfull"):
        k = a[1]
        if k not in {r["id"] for r in chain.status()}:
            print(USAGE)
            return 2
        if a[0] == "record":
            record(k)
        elif a[0] in ("full", "fullcalc"):
            full(k, a[0] == "fullcalc")
        elif a[0] == "recordfull":
            record_full(k)
        elif k not in chain.next_ids() and a[0] != "decide":
            raise SystemExit(f"{k}: ступень не к счёту (к счёту: {chain.next_ids()}) — ничего не записано")
        elif a[0] == "register":
            cfg = chain.cfg_of(k)
            print("новых строк:", S.register(k, cfg, S.CAND[k][1] if k in S.CAND else ("сочетание вершин: " + str(chain.next_combo({r["id"]: r for r in chain.load()}) or "") if k.startswith("K") else "одно зерно 42 на вершине принятых")))
        elif a[0] == "compute":
            cfg = chain.cfg_of(k)
            S.registered(k, cfg)
            calc.compute(cfg, S.files(k, "dev", cfg.seeds), S.DEV_YEARS, S.meta_path(k, "dev"), {"id": f"{S.PREFIX}.{k}", "code_sha": S.code_sha(), "params_sha": S.params_sha(k, cfg)})
        else:
            d = chain.decide(k)
            print(k, "принята" if d["accepted"] else "не принята", f"потеря {d['ni']['loss_pct']:+.3f} %, верхняя 90 % {d['ni']['upper90_pct']:+.3f} %")
        return 0
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
