"""T3C10H22: CLI. Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`) ничего не пишут.

status | control | register | compute | decide | record | full | fullcalc | recordfull | --check-card | --check-order
`compute` — dev 2017–2021, три зерна; `full`/`fullcalc` — регистрация и расчёт 2017–2026 только принятой ступени. LightGBM `n_jobs = 1`.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3 import keys
from models_v2.gl3v.t3c10h22 import cal, chain, fit, spec as S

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
    for sc in ("dev", "full"):
        fs = S.files(sc)
        if all(p.exists() for p in fs):
            out[S.label() + (".full" if sc == "full" else "")] = min(p.stat().st_mtime for p in fs)
    return out


def check_order() -> int:
    bad = reg.order_violations(S.PREFIX, S.H, mtimes(), reg.sha_files([S.CARD]))
    full_bad = [] if chain.accepted() else [r["id"] for r in reestr.read() if r["kind"] == "reg" and r["id"] == S.label() + ".full"]
    print(S.ID, chain.status())
    print("нарушений порядка:", bad if bad else 0, "| full без принятия:", full_bad if full_bad else 0)
    return 1 if bad or full_bad else 0


def control() -> int:
    """Вложение: конфигурация «без дообучения» тем же кодом = ряды `T3c3.NOES` побитно (dev, три зерна, пять шагов)."""
    keys.refuse_overwrite(CONTROL)
    cfg, out = S.cfg_nest(), []
    for s in S.SEEDS:
        fc, _, _ = fit.forecast(cfg, s, "dev")
        ref = pd.read_parquet(S.OUT / f"{S.BASE_ID}.h{S.H}.s{s}.parquet")
        ref = ref.sort_values(["date", "ticker"], ignore_index=True)
        got = fc.sort_values(["date", "ticker"], ignore_index=True)
        ok = len(got) == len(ref) and np.array_equal(got["f"].to_numpy(), ref["f"].to_numpy()) and np.array_equal(got["rv"].to_numpy(), ref["rv"].to_numpy())
        if not ok:
            raise SystemExit(f"вложение, зерно {s}: код t3c10h22 без дообучения не совпал с рядом {S.BASE_ID} побитно — ничего не записано")
        out.append({"seed": s, "rows": len(got), "bitwise": True})
    CONTROL.write_text(json.dumps({"id": f"{S.PREFIX}.control", "cfg": cfg.__dict__, "base": S.BASE_ID, "seeds": out}, indent=1, sort_keys=True))
    print("вложение: побитно (ряды NOES), 3 зерна × 5 шагов")
    return 0


def d1_dev(frames: list) -> float:
    L = evalq.align({f"s{i}": f for i, f in enumerate(frames)})
    return float(evalq.d1(L, list(L.columns[4:]), years=range(2017, 2022)).mean())


def record() -> None:
    d, have = chain.decision(), {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}
    raw = chain.raw_of()
    if S.label() not in have:
        reestr.record(S.label(), d1_dev(raw), h=S.H)
    for c in d["cal_rows"]:
        if f"{S.label()}.{c['variant']}" not in have:
            reestr.record(f"{S.label()}.{c['variant']}", c["D1"], h=S.H)


def full(do_calc: bool) -> None:
    if not chain.accepted():
        raise SystemExit(f"{S.ID}: full только принятой ступени — ничего не записано")
    cfg = S.cfg_y1()
    if not do_calc:
        print("новых строк:", S.register_full(cfg))
        return
    for s in S.SEEDS:
        fit.run_series(cfg, s, "full")


def record_full() -> None:
    i = S.label() + ".full"
    if i not in {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}:
        raw = chain.raw_of("full")
        reestr.record(i, float(evalq.d1(evalq.align({f"s{k}": f for k, f in enumerate(cal.final_frames(raw, chain.pick_of(), S.label()))}), [f"s{k}" for k in range(3)],
                                        years=range(2017, 2026)).mean()), h=S.H)


def main(a: list) -> int:
    flags = {"--check-card": check_card, "--check-order": check_order}
    if len(a) == 1 and a[0] in flags:
        return flags[a[0]]()
    if a == ["status"]:
        print(S.ID, chain.status())
        return 0
    if a == ["control"]:
        return control()
    if a == ["register"]:
        print("новых строк:", S.register(S.cfg_y1()))
    elif a == ["compute"]:
        for s in S.SEEDS:
            fit.run_series(S.cfg_y1(), s, "dev")
    elif a == ["decide"]:
        d = chain.decide()
        m = d["r2"]
        print(S.ID, "принята" if d["accepted"] else "не принята", f"эффект {m['gain_pct']:+.3f} %, лет лучше {m['years_better']}, худший год {m['worst_year_pct']:+.2f} %, "
              f"бумаг лучше {m['tickers_better']}, DM p1 {m['dm_nw_p1']:.4f}, КЛ {d['pick']} (база {d['base_pick']})")
    elif a == ["record"]:
        record()
    elif a in (["full"], ["fullcalc"]):
        full(a[0] == "fullcalc")
    elif a == ["recordfull"]:
        record_full()
    else:
        print(USAGE)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
