"""S-TA-EVAL (Ж-269; `S_TA_SPEC.md`, разд. 6, 10): оценка пилота TA на D_M (t⁺ 2018-01-04…2026-11-10, n = 2198). Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра X1, NTP, W3, Б10, К2, N3.4, N3.6, S-RCK, S-RCD.
Читает СОХРАНЁННЫЕ ряды `data/regen/harj_struct/TA/{ta,tac,tax,tap}.parquet`, `R/rck.parquet`, `RD/rcd.parquet`, ряды X1, W5-G, K1–K3; прогнозов и реестр не трогает. Обвязка — `a_eval_*`; здесь — `ta_eval_cfg` (константы), `_tab`, `_gd`, `_chg`, `_par`.
Публичное API:
- `KEYS` — 10 таблиц `docs/otchety/harj_struct/S_TA_{TABLE,STATS,GUARD,YEARS,SPA,MCS,POWER,PARAMS,DEC,CHANGE}.csv` (`OUTS`); отчёт `S_TA_REPORT.md` — `ta_doc`; `KEY` = "S.TA.eval".
- `load_inputs(ckpt, tadir, rck, rcd)`, `compute(inp) -> dict` таблиц (H-TA1…H-TA4, DX-LVL, наборы А и Б, TA-DEC выводятся из таблиц; разд. 6.4 — CHANGE, PARAMS), `texts(t, tp)`, `merge_checkpoint`.
- `write(rep, ckpt, ...)`: ключ `S.TA.eval` (written_at, хэши входов, выходов, кода) пишется в CHECKPOINT ПЕРВЫМ (слиянием), затем таблицы с p. Допуск не пройден (N не вырос) — оценка отказана (TA-DEC-0: пилот не запускался).
- `check(...)` — только чтение: `ta_eval_chk.problems`; sha256 выходов до и после. `check_dec(...)` — E.G2: решение и DX-LVL из таблиц.
Запуск: `python3 -W ignore -m models_v2.s18.ta_eval [--write | --check | --check-dec]` (только когда есть 4 ряда TA и ключ `S.TA.registered`)."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import ta_eval_cfg as C
from models_v2.s18 import ta_eval_chg as CH
from models_v2.s18 import ta_eval_gd as GD
from models_v2.s18 import ta_eval_par as PAR
from models_v2.s18 import ta_eval_tab as T

ROOT, REP, CKPT, KEY = C.ROOT, C.REP, C.CKPT, C.KEY
KEYS = ("table", "stats", "guard", "years", "spa", "mcs", "power", "params", "dec", "change")
OUTS = tuple("S_TA_%s.csv" % k.upper() for k in KEYS)
REPORT = "S_TA_REPORT.md"
MARK = "исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра X1, NTP, W3, Б10, К2, N3.4, N3.6, S-RCK, S-RCD"
MARK2 = "критерии разд. 6 S_TA_SPEC.md объявлены и зарегистрированы до счёта; «подтверждено» только при p Холма (N из ключа S.TA.registered) < 0,05 и p SPA < 0,05 по своей строке; S-RCK не заменяется без решения владельца"
EXTRA = ("docs/otchety/harj_struct/S_TA_SPEC.md", "docs/otchety/harj_struct/S_TA_SYN.csv", "data/regen/harj_x1/W5/w5g.parquet", "data/regen/harj_struct/AM/act.parquet",
         "data/regen/harj_deep/E1/x1.parquet", "data/fwd/models/new/x1.parquet")


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _rel(p) -> str:
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_absolute() and ROOT in p.parents else str(p)


def head(tp) -> str:
    tp = pd.DatetimeIndex(tp)
    return "# %s\n# %s\n# D_M: t⁺ %s…%s, n = %d; l = RV/F − ln(RV/F) − 1, QLIKE = среднее дневных потерь (без обрезки); Δ в %% QLIKE базы, минус — лучше; DEVELOPMENT / HISTORICAL WALK-FORWARD\n" % (MARK, MARK2, tp.min().date(), tp.max().date(), len(tp))


def load_inputs(ckpt: Path = CKPT, tadir: Path = C.TADIR, rck: Path = C.RCK, rcd: Path = C.RCD) -> dict:
    return C.load_inputs(ckpt, tadir, rck, rcd)


def compute(inp: dict) -> dict:
    rv, tp, F, fr = inp["rv"], inp["tp"], inp["F"], inp["frames"]
    ls = T.losses(rv, F)
    spa = T.spa_blocks(ls)
    tb, st = T.table(rv, tp, F, ls), T.stats(rv, tp, ls, spa, inp["N"], inp["N_wide"])
    yrs = GD.years(tp, ls, inp["s"])
    g = GD.guard(tp, ls, yrs)
    return dict(table=tb, stats=st, guard=g, years=yrs, spa=T.spa_table(spa), mcs=T.mcs(rv, F), power=T.power_table(tp, ls), params=PAR.params(fr),
                dec=GD.dec_rows(tb, g, st, PAR.diag(fr)), change=CH.change(inp["d"], inp["s"], fr), identity=GD.identity_gap(yrs))


def texts(t: dict, tp) -> dict:
    h = head(tp)
    return {n: h + t[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for k, n in zip(KEYS, OUTS)}


def inputs_sha(tadir: Path = C.TADIR, rck: Path = C.RCK, rcd: Path = C.RCD) -> dict:
    ps = [_rel(p) for p in C.paths(tadir, rck, rcd).values()] + list(EXTRA)
    return {p: _sha(ROOT / p) for p in ps if (ROOT / p).exists()}


def code_sha() -> dict:
    code = Path(__file__).resolve().parent
    return {p.name: _sha(p) for p in sorted(code.glob("ta_eval*.py")) + sorted(code.glob("ta_doc*.py"))}


def merge_checkpoint(ckpt: Path, t: dict, tx: dict, inp: dict, now: str | None = None, **paths) -> None:
    from models_v2.s18 import r_reg as RR
    text = ckpt.read_text(encoding="utf-8")
    cp = json.loads(text)
    if json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False) != text:
        raise SystemExit("CHECKPOINT.json: формат не indent 1 / sorted keys — слияние ключа сломало бы прочие ключи")
    d = t["dec"].set_index("id")
    cp[KEY] = dict(written_at=now or RR.now_text(), inputs=inputs_sha(**paths), outputs={k: _sha_text(v) for k, v in tx.items()}, code=code_sha(), n=C.N_D, n_holm=inp["N"], n_holm_wide=inp["N_wide"], m_family=C.M_FAMILY,
                   boot=S.B, boot_block=S.MEAN_BLOCK, boot_seed=S.SEED, lag_main=S.nw_lag(C.N_D), ktrim=C.KTRIM, thr=C.THR, h_ta1=bool(d.loc["H-TA1", "passed"]), h_ta2=bool(d.loc["H-TA2", "passed"]),
                   h_ta3=bool(d.loc["H-TA3", "passed"]), h_ta4=bool(d.loc["H-TA4", "passed"]), lvl=bool(d.loc["LVL", "passed"]), decision=str(d.loc["TA-DEC", "value"]), answer=str(d.loc["ответ Ж-269", "value"]))
    ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def write(rep: Path = REP, ckpt: Path = CKPT, tadir: Path = C.TADIR, rck: Path = C.RCK, rcd: Path = C.RCD) -> dict:
    inp = load_inputs(ckpt, tadir, rck, rcd)
    if C.KEY in json.loads(Path(ckpt).read_text(encoding="utf-8")):
        raise SystemExit("ключ S.TA.eval уже есть — перезапись отказана")
    t = compute(inp)
    tx = texts(t, inp["tp"])
    merge_checkpoint(ckpt, t, tx, inp, tadir=tadir, rck=rck, rcd=rcd)       # ключ S.TA.eval — до таблиц с p-значениями
    for k, v in tx.items():
        (rep / k).write_text(v, encoding="utf-8")
    return t


def tree_hash(rep: Path = REP, ckpt: Path = CKPT, tadir: Path = C.TADIR, rck: Path = C.RCK, rcd: Path = C.RCD) -> dict:
    ps = [rep / n for n in OUTS + (REPORT,) if (rep / n).exists()] + [ckpt, ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"] + [p for p in C.paths(tadir, rck, rcd).values() if p.exists()]
    return {str(p): _sha(p) for p in ps if p.exists()}


def check(rep: Path = REP, ckpt: Path = CKPT, tadir: Path = C.TADIR, rck: Path = C.RCK, rcd: Path = C.RCD) -> list:
    from models_v2.s18 import ta_eval_chk as K
    h0, inp = tree_hash(rep, ckpt, tadir, rck, rcd), load_inputs(ckpt, tadir, rck, rcd)
    t = compute(inp)
    tx = texts(t, inp["tp"])
    bad = [] if all((rep / n).exists() and (rep / n).read_text(encoding="utf-8") == v for n, v in tx.items()) else ["таблицы ≠ пересчёту"]
    bad += K.problems(t, inp, rep, ckpt, tx)
    d = t["dec"].set_index("id")
    print("N Холма %d / %d, m = %d; H-TA1 %s, H-TA2 %s, H-TA3 %s, H-TA4 %s, LVL %s; %s: %s" % (inp["N"], inp["N_wide"], C.M_FAMILY, *(d.loc[k, "passed"] for k in ("H-TA1", "H-TA2", "H-TA3", "H-TA4", "LVL")), d.loc["TA-DEC", "value"], d.loc["TA-DEC", "text"]))
    print("ответ Ж-269: %s" % d.loc["ответ Ж-269", "text"])
    return bad + ([] if tree_hash(rep, ckpt, tadir, rck, rcd) == h0 else ["--check изменил выходы"])


def check_dec(rep: Path = REP, ckpt: Path = CKPT, tadir: Path = C.TADIR, rck: Path = C.RCK, rcd: Path = C.RCD) -> list:
    from models_v2.s18 import ta_eval_chk as K
    h0 = tree_hash(rep, ckpt, tadir, rck, rcd)
    bad = K.problems_dec(rep, ckpt, load_inputs(ckpt, tadir, rck, rcd))
    return bad + ([] if tree_hash(rep, ckpt, tadir, rck, rcd) == h0 else ["--check-dec изменил выходы"])


if __name__ == "__main__":
    if "--write" in sys.argv:
        t = write()
        d = t["dec"].set_index("id")
        print(d.loc["TA-DEC", "value"], "|", d.loc["TA-DEC", "text"])
    elif "--check" in sys.argv or "--check-dec" in sys.argv:
        b = check() if "--check" in sys.argv else check_dec()
        print("S-TA eval %s: %s" % ("--check" if "--check" in sys.argv else "--check-dec", "ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write, --check или --check-dec")
