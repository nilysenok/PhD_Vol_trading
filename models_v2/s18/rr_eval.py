"""S-RR-EVAL (Ж-273; `S_RR_SPEC.md` разд. 5, 6, 9): оценка пилота RR. Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, исследовательский результат на изученной истории, не независимое подтверждение; механизм выбран после AC (Ж-273).
Девять таблиц `docs/otchety/harj_struct/S_RR_{TABLE,STATS,GUARD,YEARS,SPA,MCS,POWER,CHANGE,DEC}.csv` (H-RR1…H-RR4, семейство Холма m = 10, правило 5.5 `AC_DIAG.md`, коды RR-DEC выводятся из таблиц). Отчёт `S_RR_REPORT.md` — `rr_doc`.
Оценка — по обычной RV (`inp["rv"]` = `rck.parquet`), не по цели обучения (М2). Холм: N и N_wide из `S.RR.registered` (не максимум по ключам, № 178; не число строк, № 103).
Ключ `S.RR.eval` пишется в CHECKPOINT ПЕРВЫМ (слиянием), затем таблицы с p (№ 30). Перезапись и запись поверх существующих таблиц отказана. `--check*` только читают (sha256 выходов до и после; М9, № 123).
Публичное API: `KEYS`, `OUTS`, `KEY`, `MARK`; `compute(inp, p1=None) -> dict` таблиц, `texts(t, tp)`, `merge_checkpoint`, `write(rep, ckpt, inp=None, **paths)`, `check(rep, ckpt, inp=None, **paths)`.
Запуск: `python3 -W ignore -m models_v2.s18.rr_eval [--write | --check | --check-syn]` (боевой `--write` — только по разрешению дирижёра; `--check-syn` — на синтетике во временном каталоге; env `RR_CKPT`, `RR_REP` — копии)."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import r_reg as RR
from models_v2.s18 import rr_eval_cfg as C
from models_v2.s18 import rr_eval_chg as CH
from models_v2.s18 import rr_eval_dec as D
from models_v2.s18 import rr_eval_tab as T

ROOT, REP, CKPT, KEY = C.ROOT, C.REP, C.CKPT, C.KEY
KEYS = ("table", "stats", "guard", "years", "spa", "mcs", "power", "change", "dec")
OUTS = tuple("S_RR_%s.csv" % k.upper() for k in KEYS)
REPORT = "S_RR_REPORT.md"
MARK = "исследовательский результат на изученной истории, не независимое подтверждение; механизм выбран после AC (Ж-273); роль испытана вне гибрида в Д17 F и проиграла"
MARK2 = "критерии разд. 5 S_RR_SPEC.md объявлены и зарегистрированы до счёта; «подтверждено» только при p Холма (N из ключа S.RR.registered) < 0,05 и p SPA своей строки < 0,05; S-RCK не заменяется без решения владельца"
EXTRA = ("docs/otchety/harj_struct/S_RR_SPEC.md", "docs/otchety/harj_struct/RR_AUDIT.md", "data/regen/harj_struct/RR/rr_days.parquet", "data/regen/harj_x1/W5/w5g.parquet", "data/regen/harj_struct/AM/act.parquet")


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _rel(p) -> str:
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_absolute() and ROOT in p.parents else str(p)


def _cp(ckpt: Path) -> dict:
    text = Path(ckpt).read_text(encoding="utf-8")
    cp = json.loads(text)
    if RR._dump(cp) != text:
        raise SystemExit("CHECKPOINT.json: формат не indent 1 / sorted keys — слияние ключа сломало бы прочие ключи")
    return cp


def head(tp) -> str:
    tp = pd.DatetimeIndex(tp)
    return "# %s\n# %s\n# D_M: t⁺ %s…%s, n = %d; l = RV/F − ln(RV/F) − 1, QLIKE = среднее дневных потерь (без обрезки); Δ в %% QLIKE базы, минус — лучше; DEVELOPMENT / HISTORICAL WALK-FORWARD\n" % (MARK, MARK2, tp.min().date(), tp.max().date(), len(tp))


def compute(inp: dict, p1: bool | None = None) -> dict:
    rv, tp, F, fr = inp["rv"], inp["tp"], inp["F"], inp["frames"]
    ls = T.losses(rv, F)
    spa = T.spa_blocks(ls)
    act, tr34 = np.asarray(inp["d"] >= pd.Timestamp(C.ACTIVE_FROM)), inp["feat"]["trunc22"].astype(bool).to_numpy()
    tb, st = T.table(rv, tp, F, ls), T.stats(rv, tp, ls, spa, inp["N"], inp["N_wide"], act)
    yrs = D.years(tp, ls, act, tr34)
    g, ch = D.guard(tp, ls, yrs), CH.change(rv, inp["d"], F, fr, act)
    dec = D.dec_rows(tb, g, st, CH.texts(ch), C.p1_true() if p1 is None else p1)
    return dict(table=tb, stats=st, guard=g, years=yrs, spa=T.spa_table(spa), mcs=T.mcs(rv, F), power=T.power_table(tp, ls), change=ch, dec=dec, identity=D.identity_gap(yrs))


def texts(t: dict, tp) -> dict:
    h = head(tp)
    return {n: h + t[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for k, n in zip(KEYS, OUTS)}


def inputs_sha(**paths) -> dict:
    ps = [_rel(p) for p in C.paths(**paths).values()] + list(EXTRA)
    return {p: _sha(ROOT / p) for p in ps if (ROOT / p).exists()}


def code_sha() -> dict:
    code = Path(__file__).resolve().parent
    return {p.name: _sha(p) for p in sorted(code.glob("rr_eval*.py")) + sorted(code.glob("rr_doc*.py"))}


def hyp_numbers(st: pd.DataFrame) -> dict:
    """Числа гипотез для ключа (отчёт берёт их из ключа, не из текста)."""
    out = {}
    for h, (a, b) in T.HYP.items():
        r = T._r(st, a, b)
        out[h] = dict(series=a, base=b, delta_pct=float(r["delta_pct"]), lo90=float(r["lo90"]), hi90=float(r["hi90"]), p_dm=float(r["p_dm"]), p_holm_N=float(r["p_holm_N"]), p_spa_c=float(r["p_spa_c"]), better=T.better(st, a, b))
    return out


def merge_checkpoint(ckpt: Path, t: dict, tx: dict, inp: dict, now: str | None = None, **paths) -> None:
    cp, d = _cp(ckpt), t["dec"].set_index("id")
    cp[KEY] = dict(written_at=now or RR.now_text(), inputs=inputs_sha(**paths), outputs={k: _sha_text(v) for k, v in tx.items()}, code=code_sha(), n=C.N_D, n_holm=inp["N"], n_holm_wide=inp["N_wide"], m_family=C.M_FAMILY,
                   boot=S.B, boot_block=S.MEAN_BLOCK, boot_seed=S.SEED, lag_main=S.nw_lag(C.N_D), ktrim=C.KTRIM, thr=C.THR, p1=bool(d.loc["П1", "passed"]), hyp=hyp_numbers(t["stats"]), decision=str(d.loc["RR-DEC", "value"]),
                   answer=str(d.loc["ответ Ж-273", "value"]), chg=CH.texts(t["change"]))
    _put(ckpt, cp)


def _put(ckpt: Path, cp: dict) -> None:
    tmp = Path(ckpt).with_suffix(".json.tmp")
    tmp.write_text(RR._dump(cp), encoding="utf-8")
    tmp.replace(ckpt)


def write(rep: Path = REP, ckpt: Path = CKPT, inp: dict | None = None, **paths) -> dict:
    cp = _cp(ckpt)
    if KEY in cp:
        raise SystemExit("ключ S.RR.eval уже есть — перезапись отказана")
    have = [n for n in OUTS if (Path(rep) / n).exists()]
    if have:
        raise SystemExit("таблицы %s уже есть без ключа S.RR.eval — запись отказана" % have)
    inp = inp or C.load_inputs(ckpt, **paths)
    t = compute(inp)
    tx = texts(t, inp["tp"])
    merge_checkpoint(ckpt, t, tx, inp, **paths)       # ключ S.RR.eval — до таблиц с p-значениями
    for k, v in tx.items():
        (Path(rep) / k).write_text(v, encoding="utf-8")
    return t


def tree_hash(rep: Path = REP, ckpt: Path = CKPT, **paths) -> dict:
    ps = [Path(rep) / n for n in OUTS + (REPORT,) if (Path(rep) / n).exists()] + [Path(ckpt), ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"] + [p for p in C.paths(**paths).values() if p.exists()]
    return {str(p): _sha(p) for p in ps if p.exists()}


def check(rep: Path = REP, ckpt: Path = CKPT, inp: dict | None = None, **paths) -> list:
    from models_v2.s18 import rr_eval_chk as K
    h0 = tree_hash(rep, ckpt, **paths)
    inp = inp or C.load_inputs(ckpt, **paths)
    t = compute(inp)
    tx = texts(t, inp["tp"])
    bad = [] if all((Path(rep) / n).exists() and (Path(rep) / n).read_text(encoding="utf-8") == v for n, v in tx.items()) else ["таблицы ≠ пересчёту"]
    bad += K.problems(t, inp, Path(rep), Path(ckpt), tx)
    d = t["dec"].set_index("id")
    print("N Холма %d / %d, m = %d; %s: %s" % (inp["N"], inp["N_wide"], C.M_FAMILY, d.loc["RR-DEC", "value"], d.loc["RR-DEC", "text"]))
    return bad + ([] if tree_hash(rep, ckpt, **paths) == h0 else ["--check изменил выходы (М9)"])


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--write"]:
        print(write()["dec"].set_index("id").loc["RR-DEC", "text"])
    elif a in (["--check"], ["--check-syn"]):
        if a == ["--check"]:
            b = check()
        else:
            from models_v2.s18 import rr_eval_syn as Y
            b = Y.check_syn()
        print("S-RR eval %s: %s" % (a[0], "ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write, --check или --check-syn")
