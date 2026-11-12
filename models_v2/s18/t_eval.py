"""S-T-EVAL (Ж-262, Ж-263; `S_T_SPEC.md`, разд. 9, 11.4): оценка пяти рядов N1.6 (S-RCKT, S-RCKTp, S-RCKTs, S-RCKT0, S-RCDT) на D_M (t⁺ 2018-01-04…2026-11-10, n = 2198).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, исследовательский результат на раскрытой истории, не OOS; гипотеза выбрана после просмотра S-C, S-R, S-RCD, Б10.
Читает СОХРАНЁННЫЕ прогнозы `data/regen/harj_struct/{T,R,RD,Z,L}/*.parquet`, ряды X1, W5-G, K1–K3, B_mix; прогнозов и реестр не трогает. Обвязка — `a_eval_*`; здесь — `t_eval_cfg` (константы), `_tab`, `_gd`, `_par`.
Публичное API:
- `KEYS` — 11 таблиц `docs/otchety/harj_struct/S_TL_{TABLE,STATS,GUARD,CONC,YEARS,SPA,MCS,POWER,PARAMS,SEL,DEC}.csv` (`OUTS`); отчёт `S_TL_REPORT.md` — `t_doc`; `KEY` = "S.T.eval".
- `load_inputs(ckpt)`, `compute(inp) -> dict` таблиц (H-T1, H-T2, наборы А и Б и T-DEC выводятся из таблиц), `texts(t, tp)`, `merge_checkpoint`.
- `write()`: ключ `S.T.eval` (written_at, хэши входов, выходов, кода) пишется в `docs/otchety/harj_x1/CHECKPOINT.json` ПЕРВЫМ (слиянием), затем таблицы с p. `check()` — только чтение: `t_eval_chk.problems`; sha256 выходов до и после.
Запуск: `python3 -W ignore -m models_v2.s18.t_eval [--write | --check]`."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import t_eval_cfg as C
from models_v2.s18 import t_eval_gd as GD
from models_v2.s18 import t_eval_par as PAR
from models_v2.s18 import t_eval_tab as T

ROOT, REP, CKPT, KEY = C.ROOT, C.REP, C.CKPT, C.KEY
KEYS = ("table", "stats", "guard", "conc", "years", "spa", "mcs", "power", "params", "sel", "dec")
OUTS = tuple("S_TL_%s.csv" % k.upper() for k in KEYS)          # S_T_* заняты этапом Ж-256 (`t_table`)
OLD_OUTS = tuple("S_T_%s.csv" % k.upper() for k in KEYS)
REPORT = "S_TL_REPORT.md"
MARK = "исследовательский результат на раскрытой истории, не OOS; гипотеза выбрана после просмотра S-C, S-R, S-RCD, Б10"
MARKS = (MARK, "критерии разд. 9 S_T_SPEC.md объявлены и зарегистрированы до счёта; «подтверждено» только при p Холма (N своей регистрации) < 0,05 и p SPA < 0,05 по своей строке; S-RCK не заменяется без решения владельца")
EXTRA = ("docs/otchety/harj_struct/S_T_SPEC.md", "data/regen/harj_struct/T/feat_t.parquet", "data/regen/harj_x1/W5/w5g.parquet")


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def head(tp) -> str:
    tp = pd.DatetimeIndex(tp)
    return "\n".join("# " + m for m in MARKS) + "\n# D_M: t⁺ %s…%s, n = %d; l = RV/F − ln(RV/F) − 1, QLIKE = среднее дневных потерь (без обрезки); Δ в %% QLIKE базы, минус — лучше; DEVELOPMENT / HISTORICAL WALK-FORWARD\n" % (tp.min().date(), tp.max().date(), len(tp))


def compute(inp: dict) -> dict:
    rv, tp, F = inp["rv"], inp["tp"], inp["F"]
    ls = T.losses(rv, F)
    spa, act = T.spa_blocks(ls), pd.Series(inp["d"] >= pd.Timestamp(C.ACTIVE_FROM)).to_numpy()
    tb, st = T.table(rv, tp, F, ls), T.stats(tp, ls, spa, inp["N"], inp["N_wide"], act)
    yrs, cnc = GD.years(tp, ls), GD.conc(tp, ls)
    g, par = GD.guard(yrs, cnc), PAR.params(inp)
    return dict(table=tb, stats=st, guard=g, conc=cnc, years=yrs, spa=T.spa_table(spa), mcs=T.mcs(rv, F), power=T.power_table(tp, ls), params=par, sel=PAR.sel(inp["frames"]),
                dec=GD.dec_rows(tb, g, st, par), identity=GD.identity_gap(yrs))


def texts(t: dict, tp) -> dict:
    h = head(tp)
    return {n: h + t[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for k, n in zip(KEYS, OUTS)}


def inputs_sha() -> dict:
    return {p: _sha(ROOT / p) for p in [str(p.relative_to(ROOT)) for p, *_ in C.SERIES.values()] + list(EXTRA)}


def code_sha() -> dict:
    code = Path(__file__).resolve().parent
    return {p.name: _sha(p) for p in sorted(code.glob("t_eval*.py")) + sorted(code.glob("t_doc*.py"))}


def merge_checkpoint(ckpt: Path, t: dict, tx: dict, inp: dict, now: str | None = None) -> None:
    from models_v2.s18 import r_reg as RR
    text = ckpt.read_text(encoding="utf-8")
    cp = json.loads(text)
    if json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False) != text:
        raise SystemExit("CHECKPOINT.json: формат не indent 1 / sorted keys — слияние ключа сломало бы прочие ключи")
    d = t["dec"].set_index("id")
    cp[KEY] = dict(written_at=now or RR.now_text(), inputs=inputs_sha(), outputs={k: _sha_text(v) for k, v in tx.items()}, code=code_sha(), n=C.N_D, n_holm=inp["N"], n_holm_wide=inp["N_wide"], m_family=C.M_FAMILY,
                   boot=S.B, boot_block=S.MEAN_BLOCK, boot_seed=S.SEED, lag_main=S.nw_lag(C.N_D), ktrim=C.KTRIM, thr=C.THR, h_t1=bool(d.loc["H-T1", "passed"]), h_t2=bool(d.loc["H-T2", "passed"]), decision=str(d.loc["T-DEC", "value"]))
    ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def write(rep: Path = REP, ckpt: Path = CKPT) -> dict:
    inp = C.load_inputs(ckpt)
    t = compute(inp)
    tx = texts(t, inp["tp"])
    merge_checkpoint(ckpt, t, tx, inp)                  # ключ S.T.eval — до таблиц с p-значениями
    for k, v in tx.items():
        (rep / k).write_text(v, encoding="utf-8")
    return t


def amend_rename(reason: str, rep: Path = REP, ckpt: Path = CKPT) -> list:
    """Поправка имён выходов S_T_* → S_TL_*: числа не меняются. Таблицу, которой нет под новым именем, пишет пересчёт, но только если её sha256 равен записанному в ключе под старым именем.
    В ключе `S.T.eval` имена в `outputs` заменяются на новые (sha прежние), обновляются `code`, поле `amended` (время, причина, пути)."""
    from models_v2.s18 import r_reg as RR
    inp = C.load_inputs(ckpt)
    cp = json.loads(ckpt.read_text(encoding="utf-8"))
    old = cp[KEY]["outputs"]
    tx = texts(compute(inp), inp["tp"]) if any(not (rep / n).exists() for n in OUTS) else {}
    for o, n in zip(OLD_OUTS, OUTS):
        h = old.get(o, old.get(n))
        if not (rep / n).exists():
            if tx.get(n) is None or _sha_text(tx[n]) != h:
                raise SystemExit("%s: нет файла и пересчёт не совпадает с sha ключа — поправка отказана" % n)
            (rep / n).write_text(tx[n], encoding="utf-8")
        if hashlib.sha256((rep / n).read_bytes()).hexdigest() != h:
            raise SystemExit("%s: sha256 файла ≠ ключу — поправка отказана" % n)
    cp[KEY]["outputs"] = {n: old.get(o, old.get(n)) for o, n in zip(OLD_OUTS, OUTS)}
    cp[KEY]["code"] = code_sha()
    cp[KEY]["amended"] = dict(at=RR.now_text(), reason=reason, paths=["docs/otchety/harj_struct/" + n for n in OUTS])
    ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return list(OUTS)


def tree_hash(rep: Path = REP, ckpt: Path = CKPT) -> dict:
    ps = [rep / n for n in OUTS + (REPORT,) if (rep / n).exists()] + [ckpt] + [p for p, *_ in C.SERIES.values()]
    return {str(p): _sha(p) for p in ps}


def check(rep: Path = REP, ckpt: Path = CKPT) -> list:
    from models_v2.s18 import t_eval_chk as K
    h0, inp = tree_hash(rep, ckpt), C.load_inputs(ckpt)
    t = compute(inp)
    tx = texts(t, inp["tp"])
    bad = [] if all((rep / n).exists() and (rep / n).read_text(encoding="utf-8") == v for n, v in tx.items()) else ["таблицы ≠ пересчёту"]
    bad += K.problems(t, inp, rep, ckpt, tx)
    d = t["dec"].set_index("id")
    print("N Холма %d / %d, m = %d; H-T1 %s (Δ %+.4f %%); H-T2 %s (Δ %+.4f %%); T-DEC-%s: %s" % (inp["N"], inp["N_wide"], C.M_FAMILY, d.loc["H-T1", "passed"], d.loc["H-T1", "value"], d.loc["H-T2", "passed"], d.loc["H-T2", "value"], d.loc["T-DEC", "value"], d.loc["T-DEC", "text"]))
    return bad + ([] if tree_hash(rep, ckpt) == h0 else ["--check изменил выходы"])


if __name__ == "__main__":
    if "--write" in sys.argv:
        t = write()
        print("T-DEC-%s | %s" % (t["dec"].iloc[-1]["value"], t["dec"].iloc[-1]["text"]))
    elif "--amend-rename" in sys.argv:
        print("перенесены:", amend_rename("переименование выходов S_T_* → S_TL_* из-за конфликта с Ж-256; числа не менялись"))
    elif "--check" in sys.argv:
        b = check()
        print("S-T eval --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write или --check")
