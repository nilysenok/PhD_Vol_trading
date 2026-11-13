"""S-AM-EVAL (Ж-268; `S_AM_SPEC.md`, разд. 6, 10): оценка пилота К2 на D_M (t⁺ 2018-01-04…2026-11-10, n = 2198). Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра S-C, S-R, S-RCD, Б10, N1.6, N3.4, N3.6, IV, Г1.
Читает СОХРАНЁННЫЕ ряды `data/regen/harj_struct/AM/{am,amt,amx,amp}.parquet`, `R/rck.parquet`, `RD/rcd.parquet`, ряды X1, W5-G, K1–K3 и окна `AM/feat_am.parquet` (span5, span22, trunc22); прогнозов и реестр не трогает. Обвязка — `a_eval_*`; здесь — `am_eval_cfg` (константы), `_tab`, `_gd`, `_chg`, `_par`.
Публичное API:
- `KEYS` — 11 таблиц `docs/otchety/harj_struct/S_AM_{TABLE,STATS,GUARD,YEARS,SPA,MCS,POWER,PARAMS,SEL,DEC,CHANGE}.csv` (`OUTS`); отчёт `S_AM_REPORT.md` — `am_doc`; `KEY` = "S.AM.eval".
- `load_inputs(ckpt, amdir, rck, rcd, feat)`, `compute(inp) -> dict` таблиц (H-AM1…H-AM4, DX-LVL, наборы А и Б, AM-DEC выводятся из таблиц; разд. 6.4 — CHANGE), `texts(t, tp)`, `merge_checkpoint`.
- `write(rep, ckpt, amdir, ...)`: ключ `S.AM.eval` (written_at, хэши входов, выходов, кода) пишется в CHECKPOINT ПЕРВЫМ (слиянием), затем таблицы с p. `write_dec0()` — при непройденном допуске (N не вырос): только DEC с AM-DEC-0. `check()` — только чтение: `am_eval_chk.problems`; sha256 выходов до и после.
Запуск: `python3 -W ignore -m models_v2.s18.am_eval [--write | --check | --write-dec0]` (только когда есть 4 ряда AM и ключ `S.AM.registered`; пути входов и выходов — параметры функций, для проверки кода на подставных рядах)."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import am_eval_cfg as C
from models_v2.s18 import am_eval_chg as CH
from models_v2.s18 import am_eval_gd as GD
from models_v2.s18 import am_eval_par as PAR
from models_v2.s18 import am_eval_tab as T

ROOT, REP, CKPT, KEY = C.ROOT, C.REP, C.CKPT, C.KEY
KEYS = ("table", "stats", "guard", "years", "spa", "mcs", "power", "params", "sel", "dec", "change")
OUTS = tuple("S_AM_%s.csv" % k.upper() for k in KEYS)
REPORT = "S_AM_REPORT.md"
MARK = "исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра S-C, S-R, S-RCD, Б10, N1.6, N3.4, N3.6, IV, Г1"
MARK2 = "критерии разд. 6 S_AM_SPEC.md объявлены и зарегистрированы до счёта; «подтверждено» только при p Холма (N из ключа S.AM.registered) < 0,05 и p SPA < 0,05 по своей строке; S-RCK не заменяется без решения владельца"
EXTRA = ("docs/otchety/harj_struct/S_AM_SPEC.md", "docs/otchety/harj_struct/S_AM_SYN.csv", "docs/otchety/harj_struct/GATES_AM_EVAL.md", "data/regen/harj_x1/W5/w5g.parquet")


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


def load_inputs(ckpt: Path = CKPT, amdir: Path = C.AMDIR, rck: Path = C.RCK, rcd: Path = C.RCD, feat: Path = C.FEAT) -> dict:
    return C.load_inputs(ckpt, amdir, rck, rcd, feat)


def masks(inp: dict) -> tuple:
    return np.asarray(inp["d"] >= pd.Timestamp(C.ACTIVE_FROM)), inp["feat"]["trunc22"].astype(bool).to_numpy()


def compute(inp: dict) -> dict:
    rv, tp, F, fr = inp["rv"], inp["tp"], inp["F"], inp["frames"]
    ls = T.losses(rv, F)
    spa, (act, tr34) = T.spa_blocks(ls), masks(inp)
    tb, st = T.table(rv, tp, F, ls), T.stats(rv, tp, ls, spa, inp["N"], inp["N_wide"], act)
    yrs = GD.years(tp, ls, act, tr34)
    g = GD.guard(tp, ls, yrs)
    a, r = fr["S-AM"], fr["S-RCK"]
    chg = CH.change(inp["d"], a["F"], r["F"], a["C"], r["C"], a["pi"], r["pi"], act, inp["feat"])
    return dict(table=tb, stats=st, guard=g, years=yrs, spa=T.spa_table(spa), mcs=T.mcs(rv, F), power=T.power_table(tp, ls), params=PAR.params(fr), sel=PAR.sel(fr),
                dec=GD.dec_rows(tb, g, st, PAR.diag(fr)), change=chg, identity=GD.identity_gap(yrs))


def texts(t: dict, tp) -> dict:
    h = head(tp)
    return {n: h + t[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for k, n in zip(KEYS, OUTS)}


def inputs_sha(amdir: Path = C.AMDIR, rck: Path = C.RCK, rcd: Path = C.RCD, feat: Path = C.FEAT) -> dict:
    ps = [_rel(p) for p in C.paths(amdir, rck, rcd).values()] + [_rel(feat)] + list(EXTRA)
    return {p: _sha(ROOT / p) for p in ps if (ROOT / p).exists()}


def code_sha() -> dict:
    code = Path(__file__).resolve().parent
    return {p.name: _sha(p) for p in sorted(code.glob("am_eval*.py")) + sorted(code.glob("am_doc*.py"))}


def merge_checkpoint(ckpt: Path, t: dict, tx: dict, inp: dict, now: str | None = None, **paths) -> None:
    from models_v2.s18 import r_reg as RR
    text = ckpt.read_text(encoding="utf-8")
    cp = json.loads(text)
    if json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False) != text:
        raise SystemExit("CHECKPOINT.json: формат не indent 1 / sorted keys — слияние ключа сломало бы прочие ключи")
    d = t["dec"].set_index("id")
    cp[KEY] = dict(written_at=now or RR.now_text(), inputs=inputs_sha(**paths), outputs={k: _sha_text(v) for k, v in tx.items()}, code=code_sha(), n=C.N_D, n_holm=inp["N"], n_holm_wide=inp["N_wide"], m_family=C.M_FAMILY,
                   boot=S.B, boot_block=S.MEAN_BLOCK, boot_seed=S.SEED, lag_main=S.nw_lag(C.N_D), ktrim=C.KTRIM, thr=C.THR, h_am1=bool(d.loc["H-AM1", "passed"]), h_am2=bool(d.loc["H-AM2", "passed"]),
                   h_am3=bool(d.loc["H-AM3", "passed"]), h_am4=bool(d.loc["H-AM4", "passed"]), lvl=bool(d.loc["LVL", "passed"]), decision=str(d.loc["AM-DEC", "value"]), answer=str(d.loc["ответ Ж-268", "value"]))
    ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def write(rep: Path = REP, ckpt: Path = CKPT, amdir: Path = C.AMDIR, rck: Path = C.RCK, rcd: Path = C.RCD, feat: Path = C.FEAT) -> dict:
    inp = load_inputs(ckpt, amdir, rck, rcd, feat)
    t = compute(inp)
    tx = texts(t, inp["tp"])
    merge_checkpoint(ckpt, t, tx, inp, amdir=amdir, rck=rck, rcd=rcd, feat=feat)       # ключ S.AM.eval — до таблиц с p-значениями
    for k, v in tx.items():
        (rep / k).write_text(v, encoding="utf-8")
    return t


def _dec0_text(cp: dict) -> str:
    syn = cp.get("S.AM.SYN")
    if not (isinstance(syn, dict) and syn.get("admitted") is False):
        raise SystemExit("S.AM.SYN: нет ключа или допуск пройден — AM-DEC-0 не применим")
    return "# %s\n# К2 не запускался\n" % MARK + GD.dec0(syn).to_csv(index=False, lineterminator="\n")


def write_dec0(rep: Path = REP, ckpt: Path = CKPT) -> str:
    """Допуск AM-SYN не пройден (N не вырос, рядов нет): ключ `S.AM.eval` и одна таблица DEC с AM-DEC-0 (ключ — первым)."""
    from models_v2.s18 import r_reg as RR
    cp = json.loads(ckpt.read_text(encoding="utf-8"))
    own = cp.get(C.REG)
    if KEY in cp:
        raise SystemExit("ключ S.AM.eval уже есть — перезапись отказана")
    if not (isinstance(own, dict) and own.get("n") == own.get("n_base") and own.get("n") is not None and not own.get("syn")):
        raise SystemExit("S.AM.registered: допуск пройден или ключа нет — AM-DEC-0 не применим")
    tx = _dec0_text(cp)
    cp[KEY] = dict(written_at=RR.now_text(), outputs={"S_AM_DEC.csv": _sha_text(tx)}, code=code_sha(), decision="AM-DEC-0", answer="нет", syn_written_at=cp["S.AM.SYN"]["written_at"], syn_csv_sha256=cp["S.AM.SYN"]["csv_sha256"])
    ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    (rep / "S_AM_DEC.csv").write_text(tx, encoding="utf-8")
    return tx


def check_dec0(rep: Path, ckpt: Path) -> list:
    """AM-DEC-0 (допуск не пройден): таблица DEC = `dec0` по ключу реестра; ключ `S.AM.eval` — с хэшем этой таблицы; ничего не пишет."""
    cp = json.loads(ckpt.read_text(encoding="utf-8"))
    k, p, tx = cp.get(KEY) or {}, rep / "S_AM_DEC.csv", _dec0_text(cp)
    return ["DEC-0: таблица ≠ dec0 по ключу реестра"] * (not (p.exists() and p.read_text(encoding="utf-8") == tx)) + ["DEC-0: ключ S.AM.eval ≠ таблице"] * (k.get("outputs") != {"S_AM_DEC.csv": _sha_text(tx)} or k.get("decision") != "AM-DEC-0")


def tree_hash(rep: Path = REP, ckpt: Path = CKPT, amdir: Path = C.AMDIR, rck: Path = C.RCK, rcd: Path = C.RCD) -> dict:
    ps = [rep / n for n in OUTS + (REPORT,) if (rep / n).exists()] + [ckpt] + [p for p in C.paths(amdir, rck, rcd).values() if p.exists()]
    return {str(p): _sha(p) for p in ps}


def check(rep: Path = REP, ckpt: Path = CKPT, amdir: Path = C.AMDIR, rck: Path = C.RCK, rcd: Path = C.RCD, feat: Path = C.FEAT) -> list:
    from models_v2.s18 import am_eval_chk as K
    n, _, nb, _ = C.registered_n(ckpt)
    if n == nb:
        return check_dec0(rep, ckpt)
    h0, inp = tree_hash(rep, ckpt, amdir, rck, rcd), load_inputs(ckpt, amdir, rck, rcd, feat)
    t = compute(inp)
    tx = texts(t, inp["tp"])
    bad = [] if all((rep / n).exists() and (rep / n).read_text(encoding="utf-8") == v for n, v in tx.items()) else ["таблицы ≠ пересчёту"]
    bad += K.problems(t, inp, rep, ckpt, tx)
    d = t["dec"].set_index("id")
    print("N Холма %d / %d, m = %d; H-AM1 %s, H-AM2 %s, H-AM3 %s, H-AM4 %s, LVL %s; %s: %s" % (inp["N"], inp["N_wide"], C.M_FAMILY, *(d.loc[k, "passed"] for k in ("H-AM1", "H-AM2", "H-AM3", "H-AM4", "LVL")), d.loc["AM-DEC", "value"], d.loc["AM-DEC", "text"]))
    print("ответ Ж-268: %s" % d.loc["ответ Ж-268", "text"])
    return bad + ([] if tree_hash(rep, ckpt, amdir, rck, rcd) == h0 else ["--check изменил выходы"])


if __name__ == "__main__":
    if "--write-dec0" in sys.argv:
        write_dec0()
        print("AM-DEC-0 записан")
    elif "--write" in sys.argv:
        t = write()
        print(t["dec"].set_index("id").loc["AM-DEC", "value"], "|", t["dec"].set_index("id").loc["AM-DEC", "text"])
    elif "--check" in sys.argv:
        b = check()
        print("S-AM eval --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write или --check")
