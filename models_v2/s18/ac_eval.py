"""S-AC-EVAL (Ж-271/Ж-272; `S_AC_SPEC.md` разд. 8.2–8.4, `S_AC_SPEC_ADD.md` разд. 4): оценка пилота AC и исход непройденного допуска. Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, исследовательский результат на изученной истории, не независимое подтверждение; эксперимент предложен после результатов AL (Ж-270, AL-DEC-0д), Ж-271.
Две ветки (`ac_eval_cfg.branch` по ключам): допуск не пройден (AC-DEC-0п: предпроверка AC-OR; AC-DEC-0д-А / AC-DEC-0д-0: допуск AC-SYN) — пишется только `S_AC_DEC.csv` (реальных рядов нет, QLIKE не считается); допуск пройден — 10 таблиц
`docs/otchety/harj_struct/S_AC_{TABLE,STATS,GUARD,YEARS,SPA,MCS,POWER,TIES,DEC,CHANGE}.csv` (H-AC1…H-AC4, DX-LVL, 2 × 2 (i)…(iii-н), семейство Холма m = 13, коды AC-DEC-1…5 выводятся из таблиц). Отчёт `S_AC_REPORT.md` — `ac_doc`.
Холм: N и N_wide из `S.AC.registered` (не максимум по `S.*.registered`, № 178; не число строк, № 103). Ключ `S.AC.eval` пишется в CHECKPOINT ПЕРВЫМ (слиянием), затем таблицы с p (№ 30). Перезапись отказана. `--check*` только читают (sha256 выходов до и после).
Публичное API: `KEYS`, `OUTS`, `KEY`, `MARK`; `load_inputs`, `compute(inp) -> dict` таблиц, `texts(t, tp)`, `merge_checkpoint`, `write(rep, ckpt, ...)`, `check(rep, ckpt, ...)`, `check_2x2(...)`, `write_dec0`, `check_dec0`.
Запуск: `python3 -W ignore -m models_v2.s18.ac_eval [--write | --check | --check-2x2]` (пилотные ветки — когда есть 4 ряда AC и ключ `S.AC.registered`; env `AC_CKPT`, `AC_REP` — копии для проверки)."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import ac_eval_cfg as C
from models_v2.s18 import ac_eval_chg as CH
from models_v2.s18 import ac_eval_dec0 as D0
from models_v2.s18 import ac_eval_gd as GD
from models_v2.s18 import ac_eval_tab as T
from models_v2.s18 import r_reg as RR

ROOT, REP, CKPT, KEY = C.ROOT, C.REP, C.CKPT, C.KEY
KEYS = ("table", "stats", "guard", "years", "spa", "mcs", "power", "ties", "dec", "change")
OUTS = tuple("S_AC_%s.csv" % k.upper() for k in KEYS)
DEC, REPORT = "S_AC_DEC.csv", "S_AC_REPORT.md"
MARK = "исследовательский результат на изученной истории, не независимое подтверждение; эксперимент предложен после результатов AL (Ж-270, AL-DEC-0д), Ж-271"
MARK2 = "критерии разд. 8 S_AC_SPEC.md объявлены и зарегистрированы до счёта; «подтверждено» только при p Холма (N из ключа S.AC.registered) < 0,05 и p SPA < 0,05 по своей строке (для (i), (ii), (iii-о), I — только Холм); S-RCK не заменяется без решения владельца"
EXTRA = ("docs/otchety/harj_struct/S_AC_SPEC.md", "docs/otchety/harj_struct/S_AC_SPEC_ADD.md", "docs/otchety/harj_struct/S_AC_SYN.csv", "docs/otchety/harj_struct/S_AC_OR.csv", "data/regen/harj_x1/W5/w5g.parquet", "data/regen/harj_struct/AM/act.parquet")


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


def load_inputs(ckpt: Path = CKPT, acdir: Path = C.ACDIR, rck: Path = C.RCK, rcd: Path = C.RCD, feat: Path = C.FEAT) -> dict:
    return C.load_inputs(ckpt, acdir, rck, rcd, feat)


def masks(inp: dict) -> tuple:
    return np.asarray(inp["d"] >= pd.Timestamp(C.ACTIVE_FROM)), inp["feat"]["trunc22"].astype(bool).to_numpy()


def compute(inp: dict) -> dict:
    rv, tp, F, fr = inp["rv"], inp["tp"], inp["F"], inp["frames"]
    ls = T.losses(rv, F)
    spa, (act, tr34) = T.spa_blocks(ls), masks(inp)
    tb, st = T.table(rv, tp, F, ls), T.stats(rv, tp, ls, spa, inp["N"], inp["N_wide"], act)
    yrs = GD.years(tp, ls, act, tr34)
    g = GD.guard(tp, ls, yrs)
    diag = {"доля дней с ничьей (S-AC, активные)": float(fr["S-AC"]["tie"].to_numpy(bool)[act].mean()), "доля активных дней с изменённым λ* (S-AC)": float(CH.ties(fr).query("variant == 'S-AC' and key == 'share_lam_changed_active'")["value"].iloc[0])}
    return dict(table=tb, stats=st, guard=g, years=yrs, spa=T.spa_table(spa), mcs=T.mcs(rv, F), power=T.power_table(tp, ls), ties=CH.ties(fr), dec=GD.dec_rows(tb, g, st, diag), change=CH.change(inp["d"], fr, act), identity=GD.identity_gap(yrs))


def texts(t: dict, tp) -> dict:
    h = head(tp)
    return {n: h + t[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for k, n in zip(KEYS, OUTS)}


def inputs_sha(acdir: Path = C.ACDIR, rck: Path = C.RCK, rcd: Path = C.RCD) -> dict:
    ps = [_rel(p) for p in C.paths(acdir, rck, rcd).values()] + list(EXTRA)
    return {p: _sha(ROOT / p) for p in ps if (ROOT / p).exists()}


def code_sha() -> dict:
    code = Path(__file__).resolve().parent
    return {p.name: _sha(p) for p in sorted(code.glob("ac_eval*.py")) + sorted(code.glob("ac_doc*.py"))}


def two_by_two(st: pd.DataFrame) -> dict:
    """Числа 2 × 2 и I для ключа (отчёт берёт их из ключа, не из текста)."""
    out = {}
    for i, h, b, _ in GD.TWO + (("I", T.AC, T.I, ""),):
        r = GD._r(st, h, b)
        out[i] = dict(delta_pct=float(r["delta_pct"]), lo90=float(r["lo90"]), hi90=float(r["hi90"]), p_dm=float(r["p_dm"]), p_holm_N=float(r["p_holm_N"]), p_spa_c=float(r["p_spa_c"]) if T.need_spa(h, b) else None, better=GD.better(st, h, b) if i != "I" else bool(r["delta_pct"] < 0 and r["p_holm_N"] < S.ALPHA))
    return out


def merge_checkpoint(ckpt: Path, t: dict, tx: dict, inp: dict, now: str | None = None, **paths) -> None:
    cp, d = _cp(ckpt), t["dec"].set_index("id")
    cp[KEY] = dict(written_at=now or RR.now_text(), branch="ok", inputs=inputs_sha(**paths), outputs={k: _sha_text(v) for k, v in tx.items()}, code=code_sha(), n=C.N_D, n_holm=inp["N"], n_holm_wide=inp["N_wide"], m_family=C.M_FAMILY,
                   boot=S.B, boot_block=S.MEAN_BLOCK, boot_seed=S.SEED, lag_main=S.nw_lag(C.N_D), ktrim=C.KTRIM, thr=C.THR, h_ac1=bool(d.loc["H-AC1", "passed"]), h_ac2=bool(d.loc["H-AC2", "passed"]), h_ac3=bool(d.loc["H-AC3", "passed"]),
                   h_ac4=bool(d.loc["H-AC4", "passed"]), lvl=bool(d.loc["LVL", "passed"]), decision=str(d.loc["AC-DEC", "value"]), answer=str(d.loc["ответ Ж-271", "value"]), phrase=bool(d.loc["фраза Ж-272", "passed"]), two_by_two=two_by_two(t["stats"]))
    _put(ckpt, cp)


def _put(ckpt: Path, cp: dict) -> None:
    tmp = Path(ckpt).with_suffix(".json.tmp")
    tmp.write_text(RR._dump(cp), encoding="utf-8")
    tmp.replace(ckpt)


def write_dec0(rep: Path = REP, ckpt: Path = CKPT) -> str:
    cp = _cp(ckpt)
    if KEY in cp:
        raise SystemExit("ключ S.AC.eval уже есть — перезапись отказана")
    df = D0.dec0(cp, rep)                      # отказ до первой записи: ветка, sha S_AC_SYN.csv
    tx = "# %s\n# S-AC не запускался\n" % MARK + df.to_csv(index=False, lineterminator="\n")
    cp[KEY] = dict(written_at=RR.now_text(), branch=C.branch(cp), outputs={DEC: _sha_text(tx)}, code=code_sha(), decision=str(df.loc[0, "value"]), answer=D0.NOT_CHECKED, n=cp[C.REG]["n"], n_wide=cp[C.REG]["n_wide"],
                   or_csv_sha256=(cp.get(C.OR) or {}).get("csv_sha256"), syn_csv_sha256=(cp.get(C.SYN) or {}).get("csv_sha256"))
    _put(ckpt, cp)                              # ключ — первым
    (rep / DEC).write_text(tx, encoding="utf-8")
    return tx


def write(rep: Path = REP, ckpt: Path = CKPT, acdir: Path = C.ACDIR, rck: Path = C.RCK, rcd: Path = C.RCD) -> dict | str:
    cp = _cp(ckpt)
    if KEY in cp:
        raise SystemExit("ключ S.AC.eval уже есть — перезапись отказана")
    if C.branch(cp) != "ok":
        return write_dec0(rep, ckpt)
    inp = load_inputs(ckpt, acdir, rck, rcd)
    t = compute(inp)
    tx = texts(t, inp["tp"])
    merge_checkpoint(ckpt, t, tx, inp, acdir=acdir, rck=rck, rcd=rcd)       # ключ S.AC.eval — до таблиц с p-значениями
    for k, v in tx.items():
        (rep / k).write_text(v, encoding="utf-8")
    return t


def tree_hash(rep: Path = REP, ckpt: Path = CKPT, acdir: Path = C.ACDIR, rck: Path = C.RCK, rcd: Path = C.RCD) -> dict:
    ps = [rep / n for n in OUTS + (REPORT,) if (rep / n).exists()] + [ckpt, ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"] + [p for p in C.paths(acdir, rck, rcd).values() if p.exists()]
    return {str(p): _sha(p) for p in ps if p.exists()}


def check_dec0(rep: Path = REP, ckpt: Path = CKPT) -> list:
    """Только чтение: таблица DEC = `dec0` по ключам; ключ ↔ хэш таблицы; sha исходных CSV = ключам; N в ключе = S.AC.registered, N не вырос."""
    cp = json.loads(Path(ckpt).read_text(encoding="utf-8"))
    k, p = cp.get(KEY) or {}, rep / DEC
    tx = "# %s\n# S-AC не запускался\n" % MARK + D0.dec0(cp, rep).to_csv(index=False, lineterminator="\n")
    bad = ["DEC-0: таблица ≠ dec0 по ключам"] * (not (p.exists() and p.read_text(encoding="utf-8") == tx))
    bad += ["DEC-0: ключ S.AC.eval ≠ таблице"] * (k.get("outputs") != {DEC: _sha_text(tx)} or k.get("decision") != D0.dec0(cp, rep).loc[0, "value"] or k.get("answer") != D0.NOT_CHECKED)
    for key, name in ((C.OR, "S_AC_OR.csv"), (C.SYN, "S_AC_SYN.csv")):
        want, f = (cp.get(key) or {}).get("csv_sha256"), rep / name
        bad += ["sha %s ≠ ключу %s" % (name, key)] * (want is not None and (not f.exists() or _sha(f) != want))
    own = cp[C.REG]
    return bad + ["N в ключе S.AC.eval ≠ S.AC.registered или N вырос"] * (k.get("n") != own["n"] or k.get("n_wide") != own["n_wide"] or own["n"] != own["n_base"])


def check(rep: Path = REP, ckpt: Path = CKPT, acdir: Path = C.ACDIR, rck: Path = C.RCK, rcd: Path = C.RCD) -> list:
    from models_v2.s18 import ac_eval_chk as K
    h0, cp = tree_hash(rep, ckpt, acdir, rck, rcd), json.loads(Path(ckpt).read_text(encoding="utf-8"))
    if C.branch(cp) != "ok":
        return check_dec0(rep, ckpt) + ([] if tree_hash(rep, ckpt, acdir, rck, rcd) == h0 else ["--check изменил выходы (AC-M12)"])
    inp = load_inputs(ckpt, acdir, rck, rcd)
    t = compute(inp)
    tx = texts(t, inp["tp"])
    bad = [] if all((rep / n).exists() and (rep / n).read_text(encoding="utf-8") == v for n, v in tx.items()) else ["таблицы ≠ пересчёту"]
    bad += K.problems(t, inp, rep, ckpt, tx)
    d = t["dec"].set_index("id")
    print("N Холма %d / %d, m = %d; %s: %s" % (inp["N"], inp["N_wide"], C.M_FAMILY, d.loc["AC-DEC", "value"], d.loc["AC-DEC", "text"]))
    return bad + ([] if tree_hash(rep, ckpt, acdir, rck, rcd) == h0 else ["--check изменил выходы (AC-M12)"])


def check_2x2(rep: Path = REP, ckpt: Path = CKPT, acdir: Path = C.ACDIR, rck: Path = C.RCK, rcd: Path = C.RCD) -> list:
    from models_v2.s18 import ac_eval_chk as K
    h0, cp = tree_hash(rep, ckpt, acdir, rck, rcd), json.loads(Path(ckpt).read_text(encoding="utf-8"))
    bad = K.problems_2x2(rep, ckpt) if cp.get(C.REG) and C.branch(cp) == "ok" else K.known_answer_2x2()      # без пилотных таблиц — только известный ответ и мутанты
    return bad + ([] if tree_hash(rep, ckpt, acdir, rck, rcd) == h0 else ["--check-2x2 изменил выходы (AC-M12)"])


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--write"]:
        r = write()
        print(r if isinstance(r, str) else r["dec"].set_index("id").loc["AC-DEC", "text"])
    elif a in (["--check"], ["--check-2x2"]):
        b = check() if a == ["--check"] else check_2x2()
        print("S-AC eval %s: %s" % (a[0], "ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write, --check или --check-2x2")
