"""S-AC-DOC (Ж-271/Ж-272; `S_AC_SPEC.md` разд. 8.3–8.4; `S_AC_SPEC_ADD.md` разд. 3–4; гейты D.G1, A.G4, A.G5): отчёт `S_AC_REPORT.md` — для исхода непройденного допуска (AC-DEC-0п, AC-DEC-0д-А, AC-DEC-0д-0) и для пилота (AC-DEC-1…5, 2 × 2).
Собирается ТОЛЬКО из таблиц `S_AC_*.csv` оценки, ключей CHECKPOINT (`S.AC.OR`, `S.AC.SYN`, `S.AC.registered`, `S.AC.eval`), `S_AC_SYN.csv`, `S_AL_SYN.csv`, `AC_DX.csv` и реестра `ALL_TRIALS.csv`. Ни одно число не вписано вручную (№ 151).
Структура: первая строка — пометка разд. 8.3; вторая — «сохраняется ли польза памяти по активности после рабочих слоёв: <ответ> — <код AC-DEC и результат>»; при better(i) ∧ better(ii) ∧ ¬better(iii-н) — третья строка с фразой Ж-272; затем разделы.
Публичное API: `load`, `build(d)`, `current()`, `HEADS`; проверки — `ac_doc_chk` (`problems(txt, d)`, `check()`, `check_phrase()`, `check_limits()`; только чтение; № 182 б: таблица DEC ↔ вывод `ac_eval_gd` / `ac_eval_dec0`).
Запуск: `python3 -W ignore -m models_v2.s18.ac_doc [--write | --check | --check-phrase | --check-limits]`."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

from models_v2.s18 import ac_doc_sec as S
from models_v2.s18 import ac_eval as E
from models_v2.s18 import ac_eval_cfg as C
from models_v2.s18 import ac_eval_dec0 as D0
from models_v2.s18 import r_reg as RR

REP, CKPT, REPORT, MARK = E.REP, E.CKPT, E.REPORT, E.MARK
HS = C.ROOT / "docs/otchety/harj_struct"
TRIALS = Path(os.environ.get("AC_TRIALS") or RR.TRIALS)
IDS = ("S-AC", "S-ACT", "S-ACP", "S-ACO")
HEADS = {"ok": ("Решение AC-DEC", "Разложение 2 × 2 (Ж-272)", "Гипотезы и DX-LVL", "QLIKE на 2198 общих датах", "Защита", "Допуск AC-SYN", "Ограничения", "Что не утверждается", "Реестр и N"),
         "0p": ("Решение AC-DEC", "Предпроверка AC-OR", "Ограничения", "Что не утверждается", "Реестр и N"),
         "0d": ("Решение AC-DEC", "Допуск AC-SYN", "Ограничения", "Что не утверждается", "Реестр и N")}
FUNCS = {"ok": (S.sec_dec, S.sec_2x2, S.sec_hyp, S.sec_qlike, S.sec_guard, S.sec_syn, S.sec_limits, S.sec_not, S.sec_reg), "0p": (S.sec_dec, S.sec_or, S.sec_limits, S.sec_not, S.sec_reg),
         "0d": (S.sec_dec, S.sec_syn, S.sec_limits, S.sec_not, S.sec_reg)}


def _kv(p) -> dict:
    t = pd.read_csv(p)
    return dict(zip(t["key"], t["value"]))


def _rd(rep, name) -> pd.DataFrame:
    return pd.read_csv(Path(rep) / name, comment="#")


def load(rep: Path = REP, ckpt: Path = CKPT, trials: Path = TRIALS) -> dict:
    cp = json.loads(Path(ckpt).read_text(encoding="utf-8"))
    br = C.branch(cp)
    tr = RR._read(trials)
    d = dict(cp=cp, rep=Path(rep), br=br, pilot=br == "ok", dec=_rd(rep, E.DEC).set_index("id"), al=_kv(HS / "S_AL_SYN.csv"), dx=_kv(HS / "AC_DX.csv"), tr=tr[tr["id"].isin(IDS)].reset_index(drop=True), rob=None)
    if br != "0p":
        d["syn_a"] = D0.a_level(cp, rep)
        t = _kv(Path(rep) / "S_AC_SYN.csv")
        d["rob"] = tuple(float(t["Y.rob.B.new.share_e.%s" % q]) for q in ("mean", "lo", "hi")) + (bool(float(t["Y.rob.B.new.crit_a1_lo_ge_share_min"])),)
    if br == "ok":
        g = _rd(rep, "S_AC_GUARD.csv")
        g["passed"] = g["passed"].astype(str) == "True"
        d.update(st=_rd(rep, "S_AC_STATS.csv"), tb=_rd(rep, "S_AC_TABLE.csv"), gd=g)
    return d


def lines2(d: dict) -> list:
    dec = d["dec"]
    L = [MARK, "%s: %s — %s: %s" % (D0.QUESTION, dec.loc["ответ Ж-271", "value"], dec.loc["AC-DEC", "value"], dec.loc["AC-DEC", "text"])]
    return L + (S.phrase_block(d["st"]) if d["pilot"] else []) + [""]


def build(d: dict) -> str:
    L = lines2(d)
    for i, f in enumerate(FUNCS[d["br"]]):
        L += ["## %d. %s" % (i + 1, HEADS[d["br"]][i]), *f(d)]
    return "\n".join(L)


def current(rep: Path = REP, ckpt: Path = CKPT, **kw) -> str:
    return build(load(rep, ckpt, **kw))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--write"]:
        (REP / REPORT).write_text(current(), encoding="utf-8")
        print("записано", REPORT)
    elif len(a) == 1 and a[0] in ("--check", "--check-phrase", "--check-limits"):
        from models_v2.s18 import ac_doc_chk as K
        b = {"--check": K.check, "--check-phrase": K.check_phrase, "--check-limits": K.check_limits}[a[0]]()
        print("S-AC doc %s: %s" % (a[0], "ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write, --check, --check-phrase или --check-limits")
