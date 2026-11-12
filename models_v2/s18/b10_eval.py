"""S-B10-EVAL-1 (Ж-260; `S_B10_SPEC.md`, разд. 8, 9, 10.5): оценка S-B10, S-B10P, S-B10F, S-B10C, S-B10S на D_M (t⁺ 2018-01-04…2026-11-10, n = 2198). Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, исследовательский результат на раскрытой истории, не OOS; история раскрыта, не независимая проверка.
Читает СОХРАНЁННЫЕ прогнозы `data/regen/harj_struct/{B10,R,RD,Z,L}/*.parquet`, ряды X1, W5-G, K1–K3, B_mix; прогнозов, реестр и прочие ключи не трогает. Обвязка — `a_eval_*`; здесь `b10_eval_cfg` (константы), `_tab`, `_gd`, `_par`.
Публичное API:
- `KEYS` — 11 таблиц `docs/otchety/harj_struct/S_B10_{TABLE,STATS,GUARD,CONC,YEARS,SPA,MCS,POWER,PARAMS,SEL,DEC}.csv` (`OUTS`); `KEY` = "S.B10.eval". Таблицы DECOMP / COMP / STAB и отчёт — EVAL-2 (`b10_comp`, `b10_doc`).
- `load_inputs`, `compute(inp, comp) -> dict` (H-B10a/b/R, наборы А и Б, A-B10 и B10-DEC выводятся из таблиц), `texts`, `merge_checkpoint`.
- `write()`: отказ без `S_B10_NULL.csv`; ключ `S.B10.eval` пишется в `docs/otchety/harj_x1/CHECKPOINT.json` ПЕРВЫМ (слиянием), затем таблицы с p. `amend()` — пересчёт только DEC после появления `S_B10_COMP.csv`. `check()` — только чтение: `b10_eval_chk.problems`; sha256 выходов до и после.
Запуск: `python3 -W ignore -m models_v2.s18.b10_eval [--write | --amend | --check]`."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import b10_eval_cfg as C
from models_v2.s18 import b10_eval_gd as GD
from models_v2.s18 import b10_eval_par as PAR
from models_v2.s18 import b10_eval_tab as T

ROOT, REP, CKPT, KEY = C.ROOT, C.REP, C.CKPT, C.KEY
KEYS = ("table", "stats", "guard", "conc", "years", "spa", "mcs", "power", "params", "sel", "dec")
OUTS = tuple("S_B10_%s.csv" % k.upper() for k in KEYS)
NULL, COMP = REP / "S_B10_NULL.csv", REP / "S_B10_COMP.csv"
MARK = "исследовательский, на раскрытой истории, не OOS; гипотеза выбрана после просмотра S-R, S-L, S-Z, S-RCD; история раскрыта, не независимая проверка"
MARKS = (MARK, "критерии разд. 8 S_B10_SPEC.md объявлены и зарегистрированы до счёта; «подтверждено» только при p Холма (N программы) < 0,05 и p SPA < 0,05 по своей строке; S-RCK не заменяется без решения владельца")
EXTRA = ("docs/otchety/harj_struct/S_B10_SPEC.md", "docs/otchety/harj_struct/S_B10_NULL.csv", "docs/otchety/harj_struct/GATES_B10.md", "data/regen/harj_x1/W5/w5g.parquet", "data/regen/harj_struct/B10/restarts.parquet")


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def head(tp) -> str:
    tp = pd.DatetimeIndex(tp)
    return "\n".join("# " + m for m in MARKS) + "\n# D_M: t⁺ %s…%s, n = %d; l = RV/F − ln(RV/F) − 1, QLIKE = среднее дневных потерь (без обрезки); Δ в %% QLIKE базы, минус — лучше; DEVELOPMENT / HISTORICAL WALK-FORWARD\n" % (tp.min().date(), tp.max().date(), len(tp))


def load_inputs(ckpt: Path = CKPT) -> dict:
    return C.load_inputs(ckpt)


def with_caveat(inp: dict, rep: Path) -> dict:
    """Оговорка к COMP (S_B10_VERIFY, дефект 3) — из таблиц NULL и COMP каталога `rep`; кладётся во вход `compute` (ключ `cav`)."""
    return dict(inp, cav=GD.read_caveat(rep))


def compute(inp: dict, comp: str | None = None) -> dict:
    rv, tp, F = inp["rv"], inp["tp"], inp["F"]
    ls = T.losses(rv, F)
    spa, act = T.spa_blocks(ls), np.asarray(inp["d"] >= pd.Timestamp(C.ACTIVE_FROM))
    tb, st = T.table(rv, tp, F, ls), T.stats(rv, tp, ls, spa, inp["N"], inp["N_wide"], act)
    yrs, cnc = GD.years(tp, ls), GD.conc(tp, ls)
    g = GD.guard(yrs, cnc)
    return dict(table=tb, stats=st, guard=g, conc=cnc, years=yrs, spa=T.spa_table(spa), mcs=T.mcs(rv, F), power=T.power_table(tp, ls), params=PAR.params(inp["frames"]), sel=PAR.sel(inp["frames"]),
                dec=GD.dec_rows(tb, g, st, comp, inp.get("cav")), identity=GD.identity_gap(yrs), comp=comp)


def texts(t: dict, tp) -> dict:
    h = head(tp)
    return {n: h + t[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for k, n in zip(KEYS, OUTS)}


def inputs_sha(rep: Path = REP) -> dict:
    ps = [str(p.relative_to(ROOT)) for p, *_ in C.SERIES.values()] + list(EXTRA)
    out = {p: _sha(ROOT / p) for p in ps}
    if (rep / COMP.name).exists():                      # COMP — из каталога оценки (копия в тесте или боевой), как читает проверка `b10_eval_chk.p_key`
        out["docs/otchety/harj_struct/" + COMP.name] = _sha(rep / COMP.name)
    return out


def code_sha() -> dict:
    code = Path(__file__).resolve().parent
    return {p.name: _sha(p) for p in sorted(code.glob("b10_eval*.py"))}


def merge_checkpoint(ckpt: Path, t: dict, tx: dict, inp: dict, now: str | None = None) -> None:
    from models_v2.s18 import r_reg as RR
    text = ckpt.read_text(encoding="utf-8")
    cp = json.loads(text)
    if json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False) != text:
        raise SystemExit("CHECKPOINT.json: формат не indent 1 / sorted keys — слияние ключа сломало бы прочие ключи")
    d = t["dec"].set_index("id")
    cp[KEY] = dict(written_at=now or RR.now_text(), inputs=inputs_sha(), outputs={k: _sha_text(v) for k, v in tx.items()}, code=code_sha(), n=C.N_D, n_holm=inp["N"], n_holm_wide=inp["N_wide"], m_family=C.M_FAMILY,
                   boot=S.B, boot_block=S.MEAN_BLOCK, boot_seed=S.SEED, lag_main=S.nw_lag(C.N_D), ktrim=C.KTRIM, thr=C.THR, h_b10=bool(d.loc["H-B10", "passed"]), a_b10=str(d.loc["A-B10", "value"]), decision=str(d.loc["B10-DEC", "value"]))
    ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def write(rep: Path = REP, ckpt: Path = CKPT) -> dict:
    if not NULL.exists():
        raise SystemExit("нет S_B10_NULL.csv: ключ S.B10.eval не пишется до нулевой синтетики (IMPL-3)")
    inp = with_caveat(load_inputs(ckpt), rep)
    t = compute(inp, GD.read_comp(rep))
    tx = texts(t, inp["tp"])
    merge_checkpoint(ckpt, t, tx, inp)                  # ключ S.B10.eval — до таблиц с p-значениями (№ 147)
    for k, v in tx.items():
        (rep / k).write_text(v, encoding="utf-8")
    return t


def amend(reason: str, only=("S_B10_DEC.csv",), rep: Path = REP, ckpt: Path = CKPT) -> list:
    """Пересчёт только DEC (появился `S_B10_COMP.csv`): запись изменившихся таблиц, слияние их хэшей, входов и кода в ключ `S.B10.eval` + поле `amended`; прочие таблицы и ключи не трогаются."""
    from models_v2.s18 import r_reg as RR
    inp = with_caveat(load_inputs(ckpt), rep)
    tx = texts(compute(inp, GD.read_comp(rep)), inp["tp"])
    changed = [n for n in tx if tx[n] != (rep / n).read_text(encoding="utf-8")]
    if set(changed) - set(only):
        raise SystemExit("поправка касается не только %s: %s" % (only, changed))
    cp = json.loads(ckpt.read_text(encoding="utf-8"))
    for n in changed:
        (rep / n).write_text(tx[n], encoding="utf-8")
        cp[KEY]["outputs"][n] = _sha_text(tx[n])
    cp[KEY]["code"], cp[KEY]["inputs"] = code_sha(), inputs_sha(rep)
    cp[KEY]["amended"] = dict(at=RR.now_text(), reason=reason, tables=changed)
    ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return changed


def tree_hash(rep: Path = REP, ckpt: Path = CKPT) -> dict:
    ps = [rep / n for n in OUTS + ("S_B10_NULL.csv", "S_B10_COMP.csv", "S_B10_REPORT.md") if (rep / n).exists()] + [ckpt] + [p for p, *_ in C.SERIES.values()]
    return {str(p): _sha(p) for p in ps}


def check(rep: Path = REP, ckpt: Path = CKPT) -> list:
    from models_v2.s18 import b10_eval_chk as K
    h0, inp = tree_hash(rep, ckpt), with_caveat(load_inputs(ckpt), rep)
    t = compute(inp, GD.read_comp(rep))
    tx = texts(t, inp["tp"])
    bad = [] if all((rep / n).exists() and (rep / n).read_text(encoding="utf-8") == v for n, v in tx.items()) else ["таблицы ≠ пересчёту"]
    bad += K.problems(t, inp, rep, ckpt, tx)
    d = t["dec"].set_index("id")
    print("N Холма %d / %d, m = %d; H-B10a %s (Δ %+.4f %%); H-B10b %s (Δ %+.4f %%); A-B10 %s; B10-DEC %s: %s" % (inp["N"], inp["N_wide"], C.M_FAMILY, d.loc["H-B10a", "passed"], d.loc["H-B10a", "value"], d.loc["H-B10b", "passed"], d.loc["H-B10b", "value"],
                                                                                                         d.loc["A-B10", "value"], d.loc["B10-DEC", "value"], d.loc["B10-DEC", "text"]))
    return bad + ([] if tree_hash(rep, ckpt) == h0 else ["--check изменил выходы"])


if __name__ == "__main__":
    if "--write" in sys.argv:
        t = write()
        print("B10-DEC:", t["dec"].iloc[-1]["value"], "|", t["dec"].iloc[-1]["text"])
    elif "--amend" in sys.argv:
        print("поправлены:", amend("S_B10_VERIFY дефекты 2–3: COMP переписан после ключа; оговорка к COMP (Ж-261)"))
    elif "--check" in sys.argv:
        b = check()
        print("S-B10 eval --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write, --amend или --check")
