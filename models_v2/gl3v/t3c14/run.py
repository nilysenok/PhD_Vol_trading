"""T3C14: CLI. Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`, `pit`) ничего не пишут.

status | control | pit | register ID | compute ID [зерно] | decide ID | record ID | full ID | fullcalc ID [зерно] | recordfull ID | --check-card | --check-order
ID — F23 F15 G5 G22 G522 TRF23 TRF15 TRG5 TRG22 TRG522 (состав — правило карточки, разд. 3, по решениям). `control` — набор «все 234» без добавок тем же кодом = ряды `T3c2.RG4` с K1p и
ES-прогнозами побитно (dev, три зерна, пять шагов), пишет `T3c14.control.json` один раз. `compute` — dev 2017–2021, три зерна (или одно, для параллельного счёта); LightGBM `n_jobs = 1`.
`full`/`fullcalc` — регистрация и расчёт 2017–2025 только принятой ступени.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t3 import keys
from models_v2.gl3v.t3c14 import cal, chain, fit, spec as S

USAGE = __doc__
CONTROL = S.OUT / f"{S.PREFIX}.control.json"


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
    for k in S.ORDER:
        for sc in ("dev", "full"):
            fs = S.files(k, sc)
            if all(p.exists() for p in fs):
                out[S.label(k) + (".full" if sc == "full" else "")] = min(p.stat().st_mtime for p in fs)
    return out


def check_order() -> int:
    bad = reg.order_violations(S.PREFIX, S.H, mtimes(), reg.sha_files([S.CARD]))
    acc = set(chain.accepted_ids())
    full_bad = [r["id"] for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PREFIX + ".") and r["id"].endswith(".full") and r["id"].split(".")[1] not in acc]
    for k in S.ORDER:
        print(k, chain.status(k))
    print("нарушений порядка:", bad if bad else 0, "| full без принятия:", full_bad if full_bad else 0)
    return 1 if bad or full_bad else 0


def pit() -> int:
    bad = fit.check_pit("full")
    if bad:
        print("PIT рядов g НАРУШЕН:", "; ".join(bad))
        return 1
    print("нарушений PIT нет (dev и full): g5 — модель года m на закрытых парах h5 (t⁺ ≤ 31.12.(m−2)), g22 — шаг Y на парах h22 с t⁺ ≤ 31.12.(Y−2)")
    return 0


def _same(a: pd.DataFrame, b: pd.DataFrame, col: str) -> bool:
    a, b = (x.sort_values(["date", "ticker"] + (["step"] if "step" in x else []), ignore_index=True) for x in (a, b))
    return len(a) == len(b) and np.array_equal(a[col].to_numpy(), b[col].to_numpy()) and np.array_equal(a["rv"].to_numpy(), b["rv"].to_numpy())


def control() -> int:
    """Вложение: «все 234» без добавок тем же кодом = ряд `T3c2.RG4` с K1p и ES-прогнозами побитно."""
    keys.refuse_overwrite(CONTROL)
    out = []
    for s in S.SEEDS:
        fc, es, _, cols = fit.forecast(S.Cfg("all", (), False, S.SEEDS), s, "dev")
        got = cal.apply("K1p", [fc], [es], "control", S.H)[0]
        base = S.OUT / f"{S.BASE['dev']}.h1.s{s}.parquet"
        ok = len(cols) == 234 and _same(got, pd.read_parquet(base), "f") and _same(es, pd.read_parquet(S.OUT / f"{S.BASE['dev']}.h1.es.s{s}.parquet"), "f_es")
        if not ok:
            raise SystemExit(f"вложение, зерно {s}: не совпало побитно с {S.BASE['dev']} — ничего не записано")
        out.append({"seed": s, "rows": len(got), "bitwise": True})
    CONTROL.write_text(json.dumps({"id": f"{S.PREFIX}.control", "base": S.BASE["dev"], "seeds": out}, indent=1, sort_keys=True))
    print("вложение: побитно (RG4 с K1p и ES-прогнозы), 3 зерна × 5 шагов")
    return 0


def d1(frames: list, years) -> float:
    L = evalq.align({f"s{i}": f for i, f in enumerate(frames)})
    return float(evalq.d1(L, list(L.columns[4:]), years=years).mean())


def record(k: str) -> None:
    d = chain.dec(k)
    have = {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}
    raw, _ = chain.raw_of(k)
    if S.label(k) not in have:
        reestr.record(S.label(k), d1(raw, range(2017, 2022)), h=S.H)
    for c in d["cal_rows"]:
        if f"{S.label(k)}.{c['variant']}" not in have:
            reestr.record(f"{S.label(k)}.{c['variant']}", c["D1"], h=S.H)


def full(k: str, do_calc: bool, seed: int | None = None) -> None:
    d = chain.dec(k)
    if d is None or not d["accepted"]:
        raise SystemExit(f"{k}: full только принятой ступени — ничего не записано")
    cfg = S.cfg_of(k)
    if not do_calc:
        print("новых строк:", S.register_full(k, cfg))
        return
    for s in ([seed] if seed else cfg.seeds):
        fit.run_series(k, cfg, s, "full")


def record_full(k: str) -> None:
    d = chain.dec(k)
    if d is None or not d["accepted"]:
        raise SystemExit(f"{k}: full только принятой ступени — ничего не записано")
    i = S.label(k) + ".full"
    if i not in {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}:
        raw, es = chain.raw_of(k, "full")
        reestr.record(i, sel.m17_pair(raw, cal.final_frames(raw, es, chain.dec(k)["pick"], S.label(k), S.H), S.H, "full")["M17"], h=S.H)


def main(a: list) -> int:
    flags = {"--check-card": check_card, "--check-order": check_order, "pit": pit, "control": control, "status": check_order}
    if len(a) == 1 and a[0] in flags:
        return flags[a[0]]()
    cmds = ("register", "compute", "decide", "record", "full", "fullcalc", "recordfull")
    if len(a) in (2, 3) and a[0] in cmds and a[1] in S.ORDER and (len(a) == 2 or (a[0] in ("compute", "fullcalc") and a[2].isdigit())):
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
                  f"DM p1 {m['dm_nw_p1']:.4f}, все зёрна лучше {m['seeds_all_better']}, КЛ {d['pick']}, М17 dev {d['dev']['M17']:.5f} против {d['base_dev']['M17']:.5f}")
        elif chain.status(k) != "к счёту":
            raise SystemExit(f"{k}: ступень не к счёту ({chain.status(k)}) — ничего не записано")
        elif cmd == "register":
            print("новых строк:", S.register(k, S.cfg_of(k)))
        else:
            for s in ([seed] if seed else S.SEEDS):
                fit.run_series(k, S.cfg_of(k), s, "dev")
        return 0
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
