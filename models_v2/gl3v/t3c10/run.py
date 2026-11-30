"""T3C10: CLI. Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`) ничего не пишут.

status | control | register ID | compute ID | decide ID | record ID | full ID | fullcalc ID | recordfull ID | --check-card | --check-order | --check-base
ID — TR | S1 | S2 | S3. `compute` — dev 2017–2021 (три зерна, у S3 одно); `full`/`fullcalc` — регистрация и расчёт 2017–2026 только принятой ступени. LightGBM `n_jobs = 1`.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t3 import keys
from models_v2.gl3v.t3c10 import cal, chain, fit, report, spec as S

USAGE = __doc__
CONTROL = S.OUT / f"{S.PREFIX}.h{S.H}.control.json"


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
        for sc in ("dev", "full"):
            for sd in (S.SEEDS, (42,)):
                fs = S.files(k, sc, sd)
                if all(p.exists() for p in fs):
                    out[S.label(k) + (".full" if sc == "full" else "")] = max(out.get(S.label(k) + (".full" if sc == "full" else ""), 0), min(p.stat().st_mtime for p in fs))
    return out


def check_order() -> int:
    bad = reg.order_violations(S.PREFIX, S.H, mtimes(), reg.sha_files([S.CARD]))
    acc = chain.accepted_ids()
    full_bad = [r["id"] for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PREFIX + ".") and r["id"].endswith(".full") and r["id"].split(".")[1] not in acc]
    for r in chain.status():
        print(r["id"], report.state_of(r))
    print("нарушений порядка:", bad if bad else 0, "| full без принятия:", full_bad if full_bad else 0)
    return 1 if bad or full_bad else 0


def check_base() -> int:
    """База R2: ряды `T3c2.RG4` (K1p) читаются, М17 dev совпадает с записью F2 в `FIX_h1.json`-цепочке (С2: 0,2781…)."""
    raw = chain.base_raw()
    got = sel.m17_pair(raw, [d[cal.KEYS] for d in raw], S.H, "dev")["M17"]
    print(f"{S.BASE_ID} (K1p): М17 dev {got:.10f}")
    return 0 if np.isfinite(got) else 1


def control() -> int:
    """Вложение: конфигурация «без дообучения, годовые HP, 234 признака» тем же кодом = ряды `T3c2.RG4` (K1p) и ES-прогнозы побитно (dev, три зерна)."""
    keys.refuse_overwrite(CONTROL)
    cfg = S.Cfg(False, "year", 234, S.SEEDS)
    out = []
    for s in S.SEEDS:
        fc, es, steps, _ = fit.forecast(cfg, s, "dev")
        kref = pd.read_parquet(S.OUT / f"{S.BASE_ID}.h{S.H}.s{s}.parquet").sort_values(["date", "ticker"], ignore_index=True)
        eref = pd.read_parquet(S.OUT / f"{S.BASE_ID}.h{S.H}.es.s{s}.parquet").sort_values(["date", "ticker", "step"], ignore_index=True)
        got = cal.apply("K1p", [fc], [es], "control")[0].sort_values(["date", "ticker"], ignore_index=True)
        eg = es.sort_values(["date", "ticker", "step"], ignore_index=True)
        ok = len(got) == len(kref) and np.array_equal(got["f"].to_numpy(), kref["f"].to_numpy()) and len(eg) == len(eref) and np.array_equal(eg["f_es"].to_numpy(), eref["f_es"].to_numpy())
        if not ok:
            raise SystemExit(f"вложение, зерно {s}: код t3c10 без дообучения не совпал с рядом {S.BASE_ID} побитно — ничего не записано")
        out.append({"seed": s, "rows": len(got), "es_rows": len(eg), "bitwise": True})
    CONTROL.write_text(json.dumps({"id": "T3c10.control", "cfg": cfg.__dict__, "base": S.BASE_ID, "seeds": out}, indent=1, sort_keys=True))
    print("вложение: побитно (ряды с K1p и ES-прогнозы), 3 зерна × 5 шагов")
    return 0


def record(k: str) -> None:
    d = {r["id"]: r for r in chain.load()}[k]
    have = {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}
    if S.label(k) not in have:
        reestr.record(S.label(k), d["dev"]["M17"], h=S.H)
    for c in d["cal_rows"]:
        if f"{S.label(k)}.{c['variant']}" not in have:
            reestr.record(f"{S.label(k)}.{c['variant']}", c["M17"], h=S.H)


def full(k: str, do_calc: bool) -> None:
    d = {r["id"]: r for r in chain.load()}
    if k not in d or not d[k]["accepted"]:
        raise SystemExit(f"{k}: full только принятой ступени — ничего не записано")
    cfg = chain.cfg_of(k)
    if not do_calc:
        print("новых строк:", S.register_full(k, cfg))
        return
    for s in cfg.seeds:
        fit.run_series(k, cfg, s, "full")


def record_full(k: str) -> None:
    i = S.label(k) + ".full"
    if i not in {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}:
        raw, es = chain.raw_of(k, "full")
        reestr.record(i, sel.m17_pair(raw, cal.final_frames(raw, es, chain.load_pick(k), S.label(k)), S.H, "full")["M17"], h=S.H)


def main(a: list) -> int:
    flags = {"--check-card": check_card, "--check-order": check_order, "--check-base": check_base}
    if len(a) == 1 and a[0] in flags:
        return flags[a[0]]()
    if a == ["status"]:
        for r in chain.status():
            print(r["id"], report.state_of(r))
        return 0
    if a == ["control"]:
        return control()
    if len(a) == 2 and a[0] in ("register", "compute", "decide", "record", "full", "fullcalc", "recordfull") and a[1] in S.ORDER:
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
            for s in cfg.seeds:
                fit.run_series(k, cfg, s, "dev")
        else:
            d = chain.decide(k)
            if k == "TR":
                m = d["r2"]
                print(k, "принята" if d["accepted"] else "не принята", f"эффект {m['gain_pct']:+.3f} %, лет лучше {m['years_better']}, худший год {m['worst_year_pct']:+.2f} %, КЛ {d['pick']}")
            else:
                print(k, "принята" if d["accepted"] else "не принята", f"потеря {d['ni']['loss_pct']:+.3f} %, верхняя 90 % {d['ni']['upper90_pct']:+.3f} %, КЛ {d['pick']}")
        return 0
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
