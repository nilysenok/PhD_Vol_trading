"""DRe (Ж-304; `docs/zadaniya/2026-11-21_dre_razbor_blok.md`, раздел DX): разведочный разбор — когда поправка DRe к W9 помогает, а когда увеличивает ошибку; T1–T5 и отчёт `DX_REPORT.md`.
Статус: разведочный разбор по сохранённым рядам, на изученной истории (2198 дат t⁺), выбор после просмотра; новых дат (`data/fwd2`, `data/dre_fwd`) не читает, ничего не обучает.
Читает ряды как `dre_hist` (`w15_eval.load`: rv = rck побитно, sha входов) и признак x = E_перест[D]/RV склада `wdr-1` из сохранённого `W15-DRe.parquet`.
Публичное API:
- `compute(ps=None) -> dict`: сверки (Δ % DRe к W9 и Q — с `DRE_HIST_T1.csv` до 12 значащих цифр; тождества Σ вкладов = Δ %) внутри; расхождение — SystemExit до записи.
- `texts(res) -> {имя: текст}`: `DX_T1.csv` … `DX_T5.csv`, `DX_REPORT.md`; `write(ps=None)` — отказ до записи, повторная запись иным содержимым — отказ; `check(ps=None) -> list` — только читает.
CLI: `python3 -W ignore -m models_v2.s18.dre_dx --write | --check`. Путь прогноза этот модуль не импортирует (класс № 119)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import dre_dx_feat as FE
from models_v2.s18 import dre_dx_md as MD
from models_v2.s18 import dre_dx_tab as TB
from models_v2.s18 import dre_hist_t as H
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w1_eval_tab as T
from models_v2.s18 import w15_eval as E

OWN = ("dre_dx.py", "dre_dx_feat.py", "dre_dx_tab.py", "dre_dx_md.py")
OUT = "docs/otchety/harj_struct/DRE"
HIST = OUT + "/DRE_HIST_T1.csv"
STATUS = "разведочный разбор, на изученной истории (2018-01-04…2026-11-10, 2198 дат t⁺), выбор после просмотра, не тест и не кандидат"
V = "dre-dx-1"
CSV = {"DX_T1.csv": "t1", "DX_T2.csv": "t2", "DX_T3.csv": "t3", "DX_T4.csv": "t4", "DX_T5.csv": "t5"}
TOL = 1e-10


def _tie(ps: C.Paths, c: dict) -> list:
    """Δ % DRe к W9 и Q_W9, Q_DRe, Q_DRr — с `DRE_HIST_T1.csv` (до 12 значащих цифр, как в файле)."""
    h = pd.read_csv(ps.root / HIST, comment="#").set_index("base")
    mine = {H.W9: (c["dpct"], float(c["Le"].mean()), float(c["L0"].mean())), H.DRR: (100.0 * float(np.mean(c["Le"] - c["Lr"])) / float(c["Lr"].mean()), float(c["Le"].mean()), float(c["Lr"].mean()))}
    out = []
    for b, (dp, qh, qb) in mine.items():
        for nm, x, ref in (("delta_pct", dp, h.loc[b, "delta_pct"]), ("qlike_dre", qh, h.loc[b, "qlike_dre"]), ("qlike_base", qb, h.loc[b, "qlike_base"])):
            if float("%.12g" % x) != float(ref):
                raise SystemExit("сверка с DRE_HIST_T1.csv: %s (%s) %.15g ≠ %.15g — стоп" % (nm, b, x, ref))
        out.append("%s: Δ %% DRe к %s = %s %% (DRE_HIST_T1.csv, 12 знач. цифр) и Q совпали" % (b, b, MD.f(dp, 6)))
    return out


def compute(ps: C.Paths | None = None) -> dict:  # xtask: длинная — чтение рядов, побитная сверка с оценщиком, таблицы и тождества в одном месте до записи
    ps = ps or C.Paths(wave=E.WAVE)
    if not E.avail("DR", ps, C.read_cp(ps.ckpt)):
        raise SystemExit("нет ключа S.W15.DR.eval или каталога рядов DR — разбор не строится")
    inp = E.load("DR", ps)
    ls = dict(T.losses(inp["rv"], inp["F"]), **inp.get("L", {}))
    tp, d, rv = pd.DatetimeIndex(inp["tp"]), pd.DatetimeIndex(inp["d"]), np.asarray(inp["rv"], float)
    if len(tp) != 2198 or str(tp[0].date()) != "2018-01-04" or str(tp[-1].date()) != "2026-11-10":
        raise SystemExit("D_M не та: нужны 2198 дат 2018-01-04…2026-11-10")
    sv = pd.read_parquet(ps.team_dir("DR") / "W15-DRe.parquet", columns=["d", "t_plus", "rv", "F", "W9", "x"])
    F0, Fe, Fr = (np.asarray(inp["F"][k], float) for k in (H.W9, H.DRE, H.DRR))
    same = (np.array_equal(sv["d"].to_numpy("datetime64[ns]"), d.to_numpy("datetime64[ns]")) and np.array_equal(sv["t_plus"].to_numpy("datetime64[ns]"), tp.to_numpy("datetime64[ns]"))
            and np.array_equal(sv["rv"].to_numpy(), rv) and np.array_equal(sv["F"].to_numpy(), Fe) and np.array_equal(sv["W9"].to_numpy(), F0))
    if not same:
        raise SystemExit("W15-DRe.parquet: d, t⁺, rv, F, W9 ≠ рядам оценщика побитно — стоп")
    A = dict(d=d.to_numpy("datetime64[ns]"), tp=tp.to_numpy("datetime64[ns]"), rv=rv, F0=F0, Fe=Fe, Fr=Fr, x=sv["x"].to_numpy(float))
    ft = FE.features(A)
    c = TB.ctx(ls[H.W9], ls[H.DRE], ls[H.DRR], rv, F0, Fe, Fr, tp)
    tabs = dict(t1=TB.t1(c), t2=TB.t2(c), t3=TB.t3(c), t4=TB.t4(c, ft["lab"]), t5=TB.t5(c, ft["lab"]))
    ident = TB.identity(c, tabs)
    if max(ident.values()) > TOL:
        raise SystemExit("тождество Σ вкладов = Δ %% нарушено: %s" % {k: v for k, v in ident.items() if v > TOL})
    return dict(tabs=tabs, ident=ident, ties=_tie(ps, c), inputs=inp["inputs"], N=inp["N"], root=ps.root, feat=ft, ctx=c)


def _shas(res: dict) -> tuple:
    ins = "; ".join("%s=%s" % kv for kv in sorted(res["inputs"].items()) if "W15-DR" in kv[0] or "rck" in kv[0] or "REG" in kv[0])
    ins += "; %s=%s" % (HIST, C.sha(Path(res["root"]) / HIST))
    return "; ".join("%s=%s" % (n, E.sha_text(n)) for n in OWN) + "; w15_eval=" + E.sha_text("w15_eval.py"), ins


def texts(res: dict) -> dict:
    code, ins = _shas(res)
    base = "# %s · %%s · статус: %s\n# код sha256: %s\n# входы sha256: %s\n" % (V, STATUS, code, ins)
    out = {n: base % n + res["tabs"][k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for n, k in CSV.items()}
    head = ["Статус: %s." % STATUS, "", "Версия: %s · код sha256: %s" % (V, code), "", "Входы sha256: %s" % ins]
    out["DX_REPORT.md"] = MD.report(head, res["tabs"], res["ident"], res["ties"])
    return out


def _hashes(ps: C.Paths) -> dict:
    return {p.name: C.sha(p) for p in (ps.ckpt, ps.trials)}


def write(ps: C.Paths | None = None) -> dict:
    ps = ps or C.Paths(wave=E.WAVE)
    before, res = _hashes(ps), compute(ps)
    tx, d = texts(res), ps.root / OUT / "DX"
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
        p = ps.root / OUT / "DX" / n
        if not p.exists() or p.read_text(encoding="utf-8") != s:
            bad.append("%s: файл ≠ пересчёту из сохранённых рядов" % n)
    return bad + ([] if _hashes(ps) == before else ["CHECKPOINT/ALL_TRIALS изменились — проверка не только читает"])


def main(a: list) -> int:
    if a == ["--write"]:
        res = write()
        print("записано: %s; сверки: %s" % (", ".join(sorted(texts(res))), "; ".join(res["ties"])))
        return 0
    if a == ["--check"]:
        bad = check()
        print("\n".join(bad) or "OK: DX_T1…T5.csv и DX_REPORT.md = пересчёту; CHECKPOINT/ALL_TRIALS не тронуты")
        return 1 if bad else 0
    print("использование: --write | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
