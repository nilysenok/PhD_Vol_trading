"""DRe (Ж-301 п. 1; `docs/zadaniya/2026-11-20_dre_paket.md`, раздел H): историческая таблица W15-DRe по сохранённым рядам — T1 (против W9, DRr, K1, K2, K3), T2 (годы, 24.02.2022, без даты, без 22 лучших), T3 (точность парных разностей) и отчёт.
Статус: посчитано по сохранённым рядам, исследовательское, на изученной истории, не независимое подтверждение. Ничего не обучает и не пересчитывает на реальной RV: читает ряды как `w15_eval.load` (rv = rck побитно, sha входов), формулы — функции W15.
Публичное API:
- `compute(ps=None) -> dict(t1, t2, t3, inputs, ties, adm, N)`: сверка с W15 (`dre_hist_tie`) внутри; расхождение — SystemExit до записи.
- `texts(res) -> {имя: текст}`: `DRE_HIST_T1.csv`, `_T2.csv`, `_T3.csv`, `DRE_HIST.md`; шапка — статус, sha кода и входов.
- `write(ps=None)`: все тексты и проверки — до первой записи; существующий файл с иным содержимым — отказ; `check(ps=None) -> list` — только читает.
CLI: `python3 -W ignore -m models_v2.s18.dre_hist --write | --check`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import dre_hist_adm as AD
from models_v2.s18 import dre_hist_md as MD
from models_v2.s18 import dre_hist_t as H
from models_v2.s18 import dre_hist_tie as TI
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w1_eval_tab as T
from models_v2.s18 import w15_eval as E

OWN = ("dre_hist.py", "dre_hist_t.py", "dre_hist_tie.py", "dre_hist_adm.py", "dre_hist_md.py")
OUT = "docs/otchety/harj_struct/DRE"
STATUS = "посчитано по сохранённым рядам, исследовательское, на изученной истории (2018-01-04…2026-11-10, 2198 дат t⁺, 24.02.2022 входит), не независимое подтверждение"
V = "dre-hist-1"
CSV = {"DRE_HIST_T1.csv": "t1", "DRE_HIST_T2.csv": "t2", "DRE_HIST_T3.csv": "t3"}


def compute(ps: C.Paths | None = None) -> dict:
    ps = ps or C.Paths(wave=E.WAVE)
    cp = C.read_cp(ps.ckpt)
    if not E.avail("DR", ps, cp):
        raise SystemExit("нет ключа S.W15.DR.eval или каталога рядов DR — таблица не строится")
    inp = E.load("DR", ps)
    ls, tp = dict(T.losses(inp["rv"], inp["F"]), **inp.get("L", {})), pd.DatetimeIndex(inp["tp"])
    need = (H.DRE, H.DRR, H.W9, "K1", "K2", "K3")
    if [k for k in need if k not in ls] or len(tp) != 2198 or str(tp[0].date()) != "2018-01-04" or str(tp[-1].date()) != "2026-11-10":
        raise SystemExit("ряды или D_M не те: нужны %s на 2198 датах 2018-01-04…2026-11-10" % (need,))
    act = np.asarray(inp["F"][H.DRE] != inp["F"][H.W9])
    t1, t2, t3 = H.t1(ls, tp, inp["N"]), H.t2(ls, tp, act), H.t3(ls, tp)
    return dict(t1=t1, t2=t2, t3=t3, inputs=inp["inputs"], ties=TI.tie(ps, t1, t2, inp["inputs"]), adm=AD.section(ps.root), N=inp["N"], root=ps.root)


def _shas(res: dict) -> tuple:
    ins = "; ".join("%s=%s" % kv for kv in sorted(res["inputs"].items()))
    code = "%s; w15_eval=%s; w15_bound=%s" % (E.sha_text(*OWN), E.sha_text("w15_eval.py"), E.sha_text("w15_bound.py"))
    src = "; ".join("%s=%s" % (f.rsplit("/", 1)[1], C.sha(Path(res["root"]) / f)) for f in AD.FILES)
    return code, ins, src


def texts(res: dict) -> dict:
    code, ins, src = _shas(res)
    base = "# %s · %%s · статус: %s\n# код sha256: %s · B = 10000, блок 20, seed 0; N из S.W15.DR.registered: %d\n# входы sha256: %s\n" % (V, STATUS, code, res["N"], ins)
    out = {n: base % n + res[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for n, k in CSV.items()}
    head = ["Статус: %s." % STATUS, "", "Версия: %s · код sha256: %s" % (V, code), "", "Входы sha256: %s" % ins, "", "Читаемые файлы допуска и W15 sha256: %s" % src]
    out["DRE_HIST.md"] = MD.report(head, res["t1"], res["t2"], res["t3"], res["ties"], res["adm"])
    return out


def _hashes(ps: C.Paths) -> dict:
    return {p.name: C.sha(p) for p in (ps.ckpt, ps.trials)}


def write(ps: C.Paths | None = None) -> dict:
    ps = ps or C.Paths(wave=E.WAVE)
    before, res = _hashes(ps), compute(ps)
    tx, d = texts(res), ps.root / OUT
    stale = [n for n, s in tx.items() if (d / n).exists() and (d / n).read_text(encoding="utf-8") != s]
    if stale:
        raise SystemExit("файл уже есть с иным содержимым: %s — повторная запись отказана до записи" % ", ".join(stale))
    if _hashes(ps) != before:
        raise SystemExit("CHECKPOINT/ALL_TRIALS изменились во время расчёта — отказ до записи")
    for n, s in tx.items():
        p = d / n
        if not p.exists():
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(s, encoding="utf-8")
            tmp.replace(p)
    if _hashes(ps) != before:
        raise SystemExit("CHECKPOINT/ALL_TRIALS изменились во время записи — отказ")
    return res


def check(ps: C.Paths | None = None) -> list:
    ps = ps or C.Paths(wave=E.WAVE)
    before, res = _hashes(ps), compute(ps)
    bad = []
    for n, s in texts(res).items():
        p = ps.root / OUT / n
        if not p.exists() or p.read_text(encoding="utf-8") != s:
            bad.append("%s: файл ≠ пересчёту из сохранённых рядов" % n)
    return bad + ([] if _hashes(ps) == before else ["CHECKPOINT/ALL_TRIALS изменились — проверка не только читает"])


def main(a: list) -> int:
    if a == ["--write"]:
        res = write()
        print("записано: %s; сверка с W15: %s" % (", ".join(sorted(texts(res))), "; ".join(res["ties"])))
        return 0
    if a == ["--check"]:
        bad = check()
        print("\n".join(bad) or "OK: DRE_HIST_T1/T2/T3.csv и DRE_HIST.md = пересчёту; CHECKPOINT/ALL_TRIALS не тронуты")
        return 1 if bad else 0
    print("использование: --write | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
