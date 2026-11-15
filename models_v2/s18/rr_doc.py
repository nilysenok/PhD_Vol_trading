"""S-RR-DOC (Ж-273; `S_RR_SPEC.md` разд. 5.6, 9; гейт O.G1): отчёт `S_RR_REPORT.md`. Собирается ТОЛЬКО из таблиц `S_RR_*.csv` оценки, ключей CHECKPOINT (`S.RR.eval`, `S.RR.registered`) и реестра `ALL_TRIALS.csv`. Ни одно число не вписано вручную (№ 151).
Структура: строка 1 — пометка разд. 5.6; строка 2 — «улучшает ли менее шумная цель обучения R итог сверх медленной калибровки: <да / численно да, не подтверждено / нет> — <код RR-DEC и Δ>»; затем разделы:
решение; QLIKE всех 11 рядов на общих датах D_M с Δ к S-RCK и S-RCD; гипотезы; годы; защита; изменение прогноза и компенсация; мощность; просмотр до регистрации; ограничения; что не утверждается; реестр и N.
Публичное API: `load`, `build(d)`, `current()`, `HEADS`; проверки — `rr_doc_chk` (`problems(txt, d)`, `check()`, `check_syn()`; только чтение; № 182 б: таблица DEC ↔ вывод `rr_eval_dec` по таблицам и ключам).
Запуск: `python3 -W ignore -m models_v2.s18.rr_doc [--write | --check | --check-syn]` (боевой `--write` — только по разрешению дирижёра)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

from models_v2.s18 import r_reg as RR
from models_v2.s18 import rr_doc_sec as S
from models_v2.s18 import rr_eval as E
from models_v2.s18 import rr_eval_cfg as C

REP, CKPT, REPORT, MARK = E.REP, E.CKPT, "S_RR_REPORT.md", E.MARK
TRIALS = Path(os.environ.get("RR_TRIALS") or RR.TRIALS)
IDS = ("S-RRK", "S-RRKl", "S-RRKp", "S-RRD")
QUESTION = "улучшает ли менее шумная цель обучения R итог сверх медленной калибровки"
HEADS = ("Решение RR-DEC", "QLIKE на 2198 общих датах", "Гипотезы H-RR1…H-RR4", "Годы и срезы", "Защита", "Изменение прогноза и компенсация", "Мощность", "Просмотр до регистрации", "Ограничения", "Что не утверждается", "Реестр и N")
FUNCS = (S.sec_dec, S.sec_qlike, S.sec_hyp, S.sec_years, S.sec_guard, S.sec_change, S.sec_power, S.sec_view, S.sec_limits, S.sec_not, S.sec_reg)
TABLES = (("tb", "S_RR_TABLE.csv"), ("st", "S_RR_STATS.csv"), ("gd", "S_RR_GUARD.csv"), ("yrs", "S_RR_YEARS.csv"), ("chg", "S_RR_CHANGE.csv"), ("pw", "S_RR_POWER.csv"))


def _rd(rep, name) -> pd.DataFrame:
    return pd.read_csv(Path(rep) / name, comment="#", keep_default_na=False, na_values=["nan", "NaN", ""])


def load(rep: Path = REP, ckpt: Path = CKPT, trials: Path = TRIALS) -> dict:
    cp = json.loads(Path(ckpt).read_text(encoding="utf-8"))
    if C.KEY not in cp or C.REG not in cp:
        raise SystemExit("нет ключей S.RR.eval / S.RR.registered — отчёт отказан")
    tr = RR._read(trials)
    d = dict(cp=cp, rep=Path(rep), key=cp[C.KEY], reg=cp[C.REG], dec=_rd(rep, "S_RR_DEC.csv").set_index("id"), tr=tr[tr["id"].isin(IDS)].reset_index(drop=True))
    for k, n in TABLES:
        d[k] = _rd(rep, n)
    d["gd"]["passed"] = d["gd"]["passed"].astype(str) == "True"
    return d


def lines2(d: dict) -> list:
    dec, st = d["dec"], d["st"]
    r = S.T._r(st, "S-RRK", "S-RRKl")
    return [MARK, "%s: %s — %s, Δ(S-RRK к S-RRKl) = %s %% %s: %s" % (QUESTION, dec.loc["ответ Ж-273", "value"], dec.loc["RR-DEC", "value"], S.num(r["delta_pct"], "%+.4f"), S._ci(r["lo90"], r["hi90"]), dec.loc["RR-DEC", "text"]), ""]


def build(d: dict) -> str:
    L = lines2(d)
    for i, f in enumerate(FUNCS):
        L += ["## %d. %s" % (i + 1, HEADS[i]), *f(d)]
    return "\n".join(L)


def current(rep: Path = REP, ckpt: Path = CKPT, **kw) -> str:
    return build(load(rep, ckpt, **kw))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--write"]:
        p = REP / REPORT
        if p.exists():
            raise SystemExit("%s уже есть — перезапись отказана" % REPORT)
        p.write_text(current(), encoding="utf-8")
        print("записано", REPORT)
    elif len(a) == 1 and a[0] in ("--check", "--check-syn"):
        from models_v2.s18 import rr_doc_chk as K
        b = {"--check": K.check, "--check-syn": K.check_syn}[a[0]]()
        print("S-RR doc %s: %s" % (a[0], "ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write, --check или --check-syn")
