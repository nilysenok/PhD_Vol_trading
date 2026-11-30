"""T3C13: CLI. Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`, `h5pit`) ничего не пишут.

status | nest | h5pit | register ID | compute ID [зерно] | decide ID | record ID | --check-card | --check-order
ID — L1 L2 (h22). `nest` — набор без добавленных столбцов тем же кодом = ряды `T3c3.NOES` побитно (dev, три зерна, пять шагов), пишет `C13_NEST.json` один раз.
`compute` — dev 2017–2021, три зерна (или одно, для параллельного счёта); LightGBM `n_jobs = 1`.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3 import keys
from models_v2.gl3v.t3c13 import chain, fit, spec as S

USAGE = __doc__
NEST = S.DOC / "C13_NEST.json"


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
        fs = S.files(k, "dev")
        if all(p.exists() for p in fs):
            out[S.label(k)] = min(p.stat().st_mtime for p in fs)
    return out


def check_order() -> int:
    bad = reg.order_violations(S.PREFIX, S.H, mtimes(), reg.sha_files([S.CARD]))
    for k in S.ORDER:
        print(k, chain.status(k))
    print("нарушений порядка:", bad if bad else 0)
    return 1 if bad else 0


def h5pit() -> int:
    try:
        fit.check_h5_pit("full")
    except AssertionError as e:
        print("PIT ряда h5 НАРУШЕН:", e)
        return 1
    print("PIT ряда h5: модель года m обучена на закрытых парах (n_fit ≤ t⁺ ≤ 31.12.(m−2)), применена не раньше года m — dev и full")
    return 0


def _same(a: pd.DataFrame, b: pd.DataFrame, col: str) -> bool:
    a, b = (x.sort_values(["date", "ticker"], ignore_index=True) for x in (a, b))
    return len(a) == len(b) and np.array_equal(a[col].to_numpy(), b[col].to_numpy()) and np.array_equal(a["rv"].to_numpy(), b["rv"].to_numpy())


def nest() -> int:
    """Вложение: без добавленных столбцов тот же код (fit_step, соединение) = ряд основы побитно."""
    keys.refuse_overwrite(NEST)
    out = []
    for s in S.SEEDS:
        fc, _, cols = fit.forecast(S.Cfg((), S.SEEDS), s, "dev")
        ok = _same(fc, pd.read_parquet(S.OUT / f"{S.BASE['dev']}.h22.s{s}.parquet"), "f") and len(cols) == 234
        if not ok:
            raise SystemExit(f"вложение, зерно {s}: не совпало побитно с T3c3.NOES — ничего не записано")
        out.append({"seed": s, "rows": len(fc), "bitwise": True})
    S.DOC.mkdir(parents=True, exist_ok=True)
    NEST.write_text(json.dumps({"id": f"{S.PREFIX}.nest", "base": S.BASE["dev"], "seeds": out}, indent=1, sort_keys=True))
    print("вложение: побитно (h22 NOES, 234 признака), 3 зерна × 5 шагов")
    return 0


def d1(frames: list, years) -> float:
    L = evalq.align({f"s{i}": f for i, f in enumerate(frames)})
    return float(evalq.d1(L, list(L.columns[4:]), years=years).mean())


def record(k: str) -> None:
    d = chain.dec(k)
    have = {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}
    if S.label(k) not in have:
        reestr.record(S.label(k), d1(chain.read("dev", k), range(2017, 2022)), h=S.H)
    for c in d["cal_rows"]:
        if f"{S.label(k)}.{c['variant']}" not in have:
            reestr.record(f"{S.label(k)}.{c['variant']}", c["D1"], h=S.H)


def main(a: list) -> int:
    flags = {"--check-card": check_card, "--check-order": check_order, "h5pit": h5pit, "nest": nest, "status": check_order}
    if len(a) == 1 and a[0] in flags:
        return flags[a[0]]()
    if len(a) in (2, 3) and a[0] in ("register", "compute", "decide", "record") and a[1] in S.ORDER and (len(a) == 2 or (a[0] == "compute" and a[2].isdigit())):
        k, cmd = a[1], a[0]
        if cmd == "record":
            record(k)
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
            for s in ([int(a[2])] if len(a) == 3 else S.SEEDS):
                fit.run_series(k, S.cfg_of(k), s, "dev")
        return 0
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
