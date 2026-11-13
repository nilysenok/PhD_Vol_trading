"""S-IV-EVAL (Ж-266/Ж-267; `S_IV_SPEC.md`, разд. 7, 11): оценка пилота IV на D_M (t⁺ 2018-01-04…2026-11-10, n = 2198). Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра S-C, S-R, S-RCD, Б10, N1.6.
Читает СОХРАНЁННЫЕ ряды `data/regen/harj_struct/IV/{iv,ivc,ivl,ivp,ivf}.parquet`, `R/rck.parquet`, `RD/rcd.parquet`, ряды X1, W5-G, K1–K3; прогнозов и реестр не трогает. Обвязка — `a_eval_*`; здесь — `iv_eval_cfg` (константы), `_tab`, `_gd`, `_par`.
Публичное API:
- `KEYS` — 10 таблиц `docs/otchety/harj_struct/S_IV_{TABLE,STATS,GUARD,YEARS,SPA,MCS,POWER,PARAMS,SEL,DEC}.csv` (`OUTS`); отчёт `S_IV_REPORT.md` — `iv_doc`; `KEY` = "S.IV.eval".
- `load_inputs(ckpt, ivdir)`, `compute(inp) -> dict` таблиц (H-IV1…H-IV3, наборы А и Б, IV-DEC выводятся из таблиц), `texts(t, tp)`, `merge_checkpoint`.
- `write()`: ключ `S.IV.eval` (written_at, хэши входов, выходов, кода) пишется в `docs/otchety/harj_x1/CHECKPOINT.json` ПЕРВЫМ (слиянием), затем таблицы с p. `write_dec0()` — при непройденном допуске (N не вырос): только DEC с IV-DEC-0. `check()` — только чтение: `iv_eval_chk.problems`; sha256 выходов до и после.
Запуск: `python3 -W ignore -m models_v2.s18.iv_eval [--write | --check]` (только когда есть 5 рядов IV, ключ `S.IV.registered` и проходит `iv_reg --check`)."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import iv_eval_cfg as C
from models_v2.s18 import iv_eval_gd as GD
from models_v2.s18 import iv_eval_par as PAR
from models_v2.s18 import iv_eval_tab as T

ROOT, REP, CKPT, KEY = C.ROOT, C.REP, C.CKPT, C.KEY
KEYS = ("table", "stats", "guard", "years", "spa", "mcs", "power", "params", "sel", "dec")
OUTS = tuple("S_IV_%s.csv" % k.upper() for k in KEYS)
REPORT = "S_IV_REPORT.md"
MARK = "исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра S-C, S-R, S-RCD, Б10, N1.6"
MARK2 = "критерии разд. 7 S_IV_SPEC.md объявлены и зарегистрированы до счёта; «подтверждено» только при p Холма (N из ключа S.IV.registered) < 0,05 и p SPA < 0,05 по своей строке; S-RCK не заменяется без решения владельца"
EXTRA = ("docs/otchety/harj_struct/S_IV_SPEC.md", "docs/otchety/harj_struct/S_IV_SYN.csv", "docs/otchety/harj_struct/GATES_IV_EVAL.md", "data/regen/harj_x1/W5/w5g.parquet")


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def head(tp) -> str:
    tp = pd.DatetimeIndex(tp)
    return "# %s\n# %s\n# D_M: t⁺ %s…%s, n = %d; l = RV/F − ln(RV/F) − 1, QLIKE = среднее дневных потерь (без обрезки); Δ в %% QLIKE базы, минус — лучше; DEVELOPMENT / HISTORICAL WALK-FORWARD\n" % (MARK, MARK2, tp.min().date(), tp.max().date(), len(tp))


def load_inputs(ckpt: Path = CKPT, ivdir: Path = C.IVDIR) -> dict:
    return C.load_inputs(ckpt, ivdir)


def act_mask(inp: dict) -> np.ndarray:
    return np.asarray(inp["d"] >= pd.Timestamp(C.ACTIVE_FROM))


def compute(inp: dict) -> dict:
    rv, tp, F = inp["rv"], inp["tp"], inp["F"]
    ls = T.losses(rv, F)
    spa, act = T.spa_blocks(ls), act_mask(inp)
    tb, st = T.table(rv, tp, F, ls), T.stats(rv, tp, ls, spa, inp["N"], inp["N_wide"], act)
    yrs = GD.years(tp, ls)
    g = GD.guard(tp, ls, yrs)
    return dict(table=tb, stats=st, guard=g, years=yrs, spa=T.spa_table(spa), mcs=T.mcs(rv, F), power=T.power_table(tp, ls), params=PAR.params(inp["frames"], ls, inp["d"], inp["pi"], act),
                sel=PAR.sel(inp["frames"]), dec=GD.dec_rows(tb, g, st, PAR.diag(inp["frames"])), identity=GD.identity_gap(yrs))


def texts(t: dict, tp) -> dict:
    h = head(tp)
    return {n: h + t[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for k, n in zip(KEYS, OUTS)}


def inputs_sha(ivdir: Path = C.IVDIR) -> dict:
    ps = [str(Path(p).relative_to(ROOT)) for p in C.paths(ivdir).values()] + list(EXTRA)
    return {p: _sha(ROOT / p) for p in ps}


def code_sha() -> dict:
    code = Path(__file__).resolve().parent
    return {p.name: _sha(p) for p in sorted(code.glob("iv_eval*.py")) + sorted(code.glob("iv_doc*.py"))}


def merge_checkpoint(ckpt: Path, t: dict, tx: dict, inp: dict, now: str | None = None, ivdir: Path = C.IVDIR) -> None:
    from models_v2.s18 import r_reg as RR
    text = ckpt.read_text(encoding="utf-8")
    cp = json.loads(text)
    if json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False) != text:
        raise SystemExit("CHECKPOINT.json: формат не indent 1 / sorted keys — слияние ключа сломало бы прочие ключи")
    d = t["dec"].set_index("id")
    cp[KEY] = dict(written_at=now or RR.now_text(), inputs=inputs_sha(ivdir), outputs={k: _sha_text(v) for k, v in tx.items()}, code=code_sha(), n=C.N_D, n_holm=inp["N"], n_holm_wide=inp["N_wide"], m_family=C.M_FAMILY,
                   boot=S.B, boot_block=S.MEAN_BLOCK, boot_seed=S.SEED, lag_main=S.nw_lag(C.N_D), ktrim=C.KTRIM, thr=C.THR, h_iv1=bool(d.loc["H-IV1", "passed"]), h_iv2=bool(d.loc["H-IV2", "passed"]),
                   h_iv3=bool(d.loc["H-IV3", "passed"]), decision=str(d.loc["IV-DEC", "value"]))
    ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def write(rep: Path = REP, ckpt: Path = CKPT, ivdir: Path = C.IVDIR) -> dict:
    inp = load_inputs(ckpt, ivdir)
    t = compute(inp)
    tx = texts(t, inp["tp"])
    merge_checkpoint(ckpt, t, tx, inp, ivdir=ivdir)       # ключ S.IV.eval — до таблиц с p-значениями
    for k, v in tx.items():
        (rep / k).write_text(v, encoding="utf-8")
    return t


def write_dec0(rep: Path = REP, ckpt: Path = CKPT) -> str:
    """Допуск IV-SYN не пройден (N не вырос, рядов нет): ключ `S.IV.eval` и одна таблица DEC с IV-DEC-0 (ключ — первым)."""
    from models_v2.s18 import r_reg as RR
    cp = json.loads(ckpt.read_text(encoding="utf-8"))
    own = cp.get(C.REG)
    if not (isinstance(own, dict) and own.get("n") == own.get("n_base") and own.get("n") is not None):
        raise SystemExit("S.IV.registered: допуск пройден или ключа нет — IV-DEC-0 не применим")
    tx = "# %s\n# IV не запускался\n" % MARK + GD.dec0(str(own.get("syn", "—"))).to_csv(index=False, lineterminator="\n")
    cp[KEY] = dict(written_at=RR.now_text(), outputs={"S_IV_DEC.csv": _sha_text(tx)}, code=code_sha(), decision="IV-DEC-0")
    ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    (rep / "S_IV_DEC.csv").write_text(tx, encoding="utf-8")
    return tx


def tree_hash(rep: Path = REP, ckpt: Path = CKPT, ivdir: Path = C.IVDIR) -> dict:
    ps = [rep / n for n in OUTS + (REPORT,) if (rep / n).exists()] + [ckpt] + [p for p in C.paths(ivdir).values() if p.exists()]
    return {str(p): _sha(p) for p in ps}


def check(rep: Path = REP, ckpt: Path = CKPT, ivdir: Path = C.IVDIR) -> list:
    from models_v2.s18 import iv_eval_chk as K
    h0, inp = tree_hash(rep, ckpt, ivdir), load_inputs(ckpt, ivdir)
    t = compute(inp)
    tx = texts(t, inp["tp"])
    bad = [] if all((rep / n).exists() and (rep / n).read_text(encoding="utf-8") == v for n, v in tx.items()) else ["таблицы ≠ пересчёту"]
    bad += K.problems(t, inp, rep, ckpt, tx)
    d = t["dec"].set_index("id")
    print("N Холма %d / %d, m = %d; H-IV1 %s, H-IV2 %s, H-IV3 %s; %s: %s" % (inp["N"], inp["N_wide"], C.M_FAMILY, d.loc["H-IV1", "passed"], d.loc["H-IV2", "passed"], d.loc["H-IV3", "passed"], d.loc["IV-DEC", "value"], d.loc["IV-DEC", "text"]))
    return bad + ([] if tree_hash(rep, ckpt, ivdir) == h0 else ["--check изменил выходы"])


if __name__ == "__main__":
    if "--write-dec0" in sys.argv:
        write_dec0()
        print("IV-DEC-0 записан")
    elif "--write" in sys.argv:
        t = write()
        print(t["dec"].set_index("id").loc["IV-DEC", "value"], "|", t["dec"].set_index("id").loc["IV-DEC", "text"])
    elif "--check" in sys.argv:
        b = check()
        print("S-IV eval --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write или --check")
