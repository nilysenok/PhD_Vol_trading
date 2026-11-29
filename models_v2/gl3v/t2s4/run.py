"""T2S4: CLI. Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`) ничего не пишут.

status | control | register ID | compute ID | decide ID | record ID | --check-card | --check-order | --check-base
Счёт: `python3 -W ignore -m models_v2.gl3v.t2s4.run compute D3` (XGBoost `n_jobs = 4`, секунды). Регистрация — до счёта, решение — до регистрации следующей ступени.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import calc, chain, reg, sel, spec as S

USAGE = __doc__
FIX_K3_DEV = None  # М17 dev базы K3 + КЛ0 не фиксируется числом: вложение проверяется побитно по рядам (`control`)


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


def check_order() -> int:
    mt = {f"{S.PREFIX}.{k}": min(p.stat().st_mtime for p in S.files(k)) for k in S.ORDER if all(p.exists() for p in S.files(k))}
    bad = reg.order_violations(S.PREFIX, S.H, mt, reg.sha_files([S.CARD]))
    for r in chain.status():
        print(r["id"], r["status"])
    print("нарушений порядка:", bad if bad else 0)
    return 1 if bad else 0


def control() -> int:
    """Вложение: «глубина 6, три зерна» собственным движком = записанный ряд `T2S2.K3` побитно (F, trees); сведения о моделях — в `K3_control_h22.json`."""
    out = S.OUT / "K3_control_h22.json"
    calc.refuse_overwrite([out])
    S.OUT.mkdir(parents=True, exist_ok=True)
    cx, info = calc.make_ctx(S.H), []
    for seed, p in zip(S.SEEDS, S.BASE_FILES):
        df, inf = calc.series(cx, S.BASE_CFG, seed, S.YEARS)
        ref = pd.read_parquet(p).sort_values(["date", "ticker"], ignore_index=True)
        got = df.sort_values(["date", "ticker"], ignore_index=True)
        if not (np.array_equal(got["F"].to_numpy(), ref["F"].to_numpy()) and np.array_equal(got["trees"].to_numpy(), ref["trees"].to_numpy())):
            raise SystemExit(f"K3 зерно {seed}: движок t2s4 не совпал с записанным рядом побитно — ничего не записано")
        info += inf
    out.write_text(json.dumps({"id": S.BASE_LABEL, "cfg": S.BASE_CFG.__dict__, "models": info}, indent=1, sort_keys=True, default=str))
    print("K3: побитно совпал по F и trees, 3 зерна × 9 лет")
    return 0


def check_base() -> int:
    """База читается и калибруется как КЛ0: M17 dev K3 + КЛ0 печатается (сверка с `STAT/NI_FIX.csv` — тестом)."""
    m = sel.m17_pair(chain.base_raw(), chain.base_fin(), S.H, "dev")
    print(f"{S.BASE_LABEL} {S.BASE_KL}: М17 dev {m['M17']:.10f}")
    return 0


def record(k: str) -> None:
    """Результаты в реестр после решения: ряд — М17 dev выбранной версии; калибровки — М17 dev варианта (full не используется)."""
    d = {r["id"]: r for r in chain.load()}[k]
    have = {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}
    if f"{S.PREFIX}.{k}" not in have:
        reestr.record(f"{S.PREFIX}.{k}", d["dev"]["M17"], h=S.H)
    for c in d["cal_rows"]:
        if f"{S.PREFIX}.{k}.{c['variant']}" not in have:
            reestr.record(f"{S.PREFIX}.{k}.{c['variant']}", c["M17"], h=S.H)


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
    if len(a) == 2 and a[0] in ("register", "compute", "decide", "record"):
        k = a[1]
        if k not in S.CAND:
            print(USAGE)
            return 2
        if a[0] == "record":
            record(k)
            return 0
        if k not in chain.next_ids() and a[0] != "decide":
            raise SystemExit(f"{k}: ступень не к счёту (к счёту: {chain.next_ids()}) — ничего не записано")
        cfg = chain.cfg_of(k)
        if a[0] == "register":
            print("новых строк:", S.register(k, cfg))
        elif a[0] == "compute":
            S.registered(k, cfg)  # отказ до любой записи, если регистрации нет или ключ/код другие
            calc.compute(cfg, S.files(k), S.YEARS, S.meta_path(k), {"id": f"{S.PREFIX}.{k}", "code_sha": S.code_sha(), "params_sha": S.params_sha(k, cfg), "features": calc.COLS[cfg.cols]})
        else:
            d = chain.decide(k)
            print(k, "принята" if d["accepted"] else "не принята", f"потеря {d['ni']['loss_pct']:+.3f} %, верхняя 90 % {d['ni']['upper90_pct']:+.3f} %")
        return 0
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
