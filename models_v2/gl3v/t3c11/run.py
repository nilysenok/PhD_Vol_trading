"""T3C11: CLI. Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`) ничего не пишут.

status | control | control-mon | register ID | compute ID [зерно] | decide ID | record ID | full ID | fullcalc ID [зерно] | recordfull ID | --check-card | --check-order
ID — M22 E22 Q22 ME22 MQ22 EQ22 MEQ22 (h22) | E1 Q1 EQ1 TX1 (h1). `compute` — dev 2017–2021, три зерна (или одно, для параллельного счёта); `full`/`fullcalc` — регистрация и расчёт
2017–2026 только принятой ступени. LightGBM `n_jobs = 1`.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t3 import keys
from models_v2.gl3v.t3c11 import cal, chain, fit, spec as S

USAGE = __doc__
CONTROL, CONTROL_MON = S.OUT / f"{S.PREFIX}.control.json", S.OUT / f"{S.PREFIX}.control_mon.json"
IDS = tuple(k for h in (22, 1) for k in S.ORDER[h])


def check_card() -> int:
    rows = [r for r in reestr.read() if r["id"].startswith(S.PREFIX + ".") and r["kind"] == "reg"]
    card = [r for r in rows if r["id"] == f"{S.PREFIX}.CARD"]
    if not card:
        print(f"{S.PREFIX}.CARD в реестре нет; строк {S.PREFIX}.* без карточки:", len(rows))
        return 1 if rows else 0
    same = all(c["params_sha"] == reg.sha_files([S.CARD]) for c in card)
    t0 = min(c["time"] for c in card)
    bad = [r["id"] for r in rows if r["time"] < t0]
    print(f"карточка зарегистрирована {t0}; sha совпал: {same}; строк раньше карточки: {bad if bad else 0}")
    return 0 if same and not bad else 1


def mtimes() -> dict:
    out = {}
    for k in IDS:
        for sc in ("dev", "full"):
            fs = S.files(k, sc)
            if all(p.exists() for p in fs):
                out[S.label(k) + (".full" if sc == "full" else "")] = min(p.stat().st_mtime for p in fs)
    return out


def check_order() -> int:
    bad = [b for h in (1, 22) for b in reg.order_violations(S.PREFIX, h, mtimes(), reg.sha_files([S.CARD]))]
    acc = set(chain.accepted_ids())
    full_bad = [r["id"] for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PREFIX + ".") and r["id"].endswith(".full") and r["id"].split(".")[1] not in acc]
    for k in IDS:
        print(k, chain.status(k) if k != "TX1" or all(chain.dec(x) for x in chain.SRC) else "ждёт решения E1, Q1, EQ1")
    print("нарушений порядка:", bad if bad else 0, "| full без принятия:", full_bad if full_bad else 0)
    return 1 if bad or full_bad else 0


def _same(a: pd.DataFrame, b: pd.DataFrame, col: str) -> bool:
    a, b = (x.sort_values(["date", "ticker"] + (["step"] if "step" in x else []), ignore_index=True) for x in (a, b))
    return len(a) == len(b) and np.array_equal(a[col].to_numpy(), b[col].to_numpy()) and np.array_equal(a["rv"].to_numpy(), b["rv"].to_numpy())


def control() -> int:
    """Вложение: конфигурация без опций тем же кодом = ряды `T3c3.NOES` (h22) и `T3c2.RG4` с K1p и ES-прогнозами (h1) побитно, dev, три зерна, пять шагов."""
    keys.refuse_overwrite(CONTROL)
    out = []
    for s in S.SEEDS:
        fc, _, _, _ = fit.forecast(S.Cfg(22, False, False, False, False, S.SEEDS), s, "dev")
        ok22 = _same(fc, pd.read_parquet(S.OUT / f"{S.BASE[22][0]}.h22.s{s}.parquet"), "f")
        fc1, es1, _, _ = fit.forecast(S.Cfg(1, False, False, False, False, S.SEEDS), s, "dev")
        got = cal.apply("K1p", [fc1], [es1], "control", 1)[0]
        ok1 = _same(got, pd.read_parquet(S.OUT / f"{S.BASE[1][0]}.h1.s{s}.parquet"), "f") and _same(es1, pd.read_parquet(S.OUT / f"{S.BASE[1][0]}.h1.es.s{s}.parquet"), "f_es")
        if not (ok22 and ok1):
            raise SystemExit(f"вложение, зерно {s}: h22 {ok22}, h1 {ok1} — не совпало побитно с основой, ничего не записано")
        out.append({"seed": s, "h22_rows": len(fc), "h1_rows": len(got), "bitwise": True})
    CONTROL.write_text(json.dumps({"id": f"{S.PREFIX}.control", "base": {"22": S.BASE[22][0], "1": S.BASE[1][0]}, "seeds": out}, indent=1, sort_keys=True))
    print("вложение: побитно (h22 NOES; h1 RG4 с K1p и ES-прогнозы), 3 зерна × 5 шагов")
    return 0


def control_mon() -> int:
    """Воспроизводимость: ряд M22 = ряды `T3c7.MON` (цикл 7) побитно — тот же код ограничений, тот же детерминизм; нужен посчитанный M22."""
    keys.refuse_overwrite(CONTROL_MON)
    out = []
    for s in S.SEEDS:
        a, b = pd.read_parquet(S.files("M22", "dev", (s,))[0]), pd.read_parquet(S.OUT / f"T3c7.MON.h22.s{s}.parquet")
        if not _same(a, b, "f"):
            raise SystemExit(f"зерно {s}: M22 ≠ T3c7.MON побитно — ничего не записано")
        out.append({"seed": s, "rows": len(a), "bitwise": True})
    CONTROL_MON.write_text(json.dumps({"id": f"{S.PREFIX}.control_mon", "series": S.label("M22"), "base": "T3c7.MON", "seeds": out}, indent=1, sort_keys=True))
    print("M22 = T3c7.MON побитно, 3 зерна")
    return 0


def d1(frames: list, years) -> float:
    L = evalq.align({f"s{i}": f for i, f in enumerate(frames)})
    return float(evalq.d1(L, list(L.columns[4:]), years=years).mean())


def record(k: str) -> None:
    d, h = chain.dec(k), S.STAGES[k][0]
    have = {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(h)}
    raw, _ = chain.raw_of(k)
    if S.label(k) not in have:
        reestr.record(S.label(k), d1(raw, range(2017, 2022)), h=h)
    for c in d["cal_rows"]:
        if f"{S.label(k)}.{c['variant']}" not in have:
            reestr.record(f"{S.label(k)}.{c['variant']}", c["D1"], h=h)


def full(k: str, do_calc: bool, seed: int | None = None) -> None:
    d = chain.dec(k)
    if d is None or not d["accepted"]:
        raise SystemExit(f"{k}: full только принятой ступени — ничего не записано")
    cfg = chain.cfg_of(k)
    if not do_calc:
        print("новых строк:", S.register_full(k, cfg))
        return
    for s in ([seed] if seed else cfg.seeds):
        fit.run_series(k, cfg, s, "full")


def record_full(k: str) -> None:
    i, h = S.label(k) + ".full", S.STAGES[k][0]
    if i not in {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(h)}:
        raw, es = chain.raw_of(k, "full")
        reestr.record(i, sel.m17_pair(raw, cal.final_frames(raw, es, chain.dec(k)["pick"], S.label(k), h), h, "full")["M17"], h=h)


def main(a: list) -> int:
    flags = {"--check-card": check_card, "--check-order": check_order, "control": control, "control-mon": control_mon}
    if len(a) == 1 and a[0] in flags:
        return flags[a[0]]()
    if a == ["status"]:
        return check_order()
    if len(a) in (2, 3) and a[0] in ("register", "compute", "decide", "record", "full", "fullcalc", "recordfull") and a[1] in IDS and (len(a) == 2 or (a[0] in ("compute", "fullcalc") and a[2].isdigit())):
        k, cmd = a[1], a[0]
        seed = int(a[2]) if len(a) == 3 else None
        if cmd == "record":
            record(k)
        elif cmd in ("full", "fullcalc"):
            full(k, cmd == "fullcalc", seed)
        elif cmd == "recordfull":
            record_full(k)
        elif cmd == "decide":
            d = chain.decide(k)
            m = d["r2"]
            print(k, "принята" if d["accepted"] else "не принята", f"эффект {m['gain_pct']:+.3f} %, лет лучше {m['years_better']}, худший год {m['worst_year_pct']:+.2f} %, бумаг лучше {m['tickers_better']}, "
                  f"DM p1 {m['dm_nw_p1']:.4f}, все зёрна лучше {m['seeds_all_better']}, КЛ {d['pick']} (основа {d['base_pick']}), М17 dev {d['dev']['M17']:.5f} против {d['base_dev']['M17']:.5f}")
        elif chain.status(k) != "к счёту":
            raise SystemExit(f"{k}: ступень не к счёту ({chain.status(k)}) — ничего не записано")
        elif cmd == "register":
            print("новых строк:", S.register(k, chain.cfg_of(k)))
        else:
            cfg = chain.cfg_of(k)
            for s in ([seed] if seed else cfg.seeds):
                fit.run_series(k, cfg, s, "dev")
        return 0
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
