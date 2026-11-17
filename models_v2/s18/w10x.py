"""W10, роль M: итоговые таблицы волны (Ж-289; план `docs/otchety/harj_struct/W10/W10_STAT_PLAN.md`, разд. 3, 4, 7, 8). Только чтение рядов W1–W10 и `Y/EVAL_*.csv`; ничего не обучается.
Основной блок (вне `w1_eval`): `a_eval_tab._row`, p Холма = min(1, N·p) построчно, N — из ключа `S.W10.Y.registered` (№ 103, 178); тождество со строками `Y/EVAL_STATS.csv`
(12 значащих цифр, `w6dx_out.same`), иначе отказ. Диагностики 4в — `w10x_diag`. Выходы: W10_MAIN.csv, W10_YEARS.csv, W10_REPORT.md; статус «посчитано, предварительно» до ключа `S.W10.Y.eval`.
Запуск: python3 -W ignore -m models_v2.s18.w10x --write | --check | --preview   (`--check` только читает: sha всех выходов до и после)"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import datetime  # noqa: E402
import hashlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s18 import a_eval_stat as S  # noqa: E402
from models_v2.s18 import a_eval_tab as AT  # noqa: E402
from models_v2.s18 import w1_eval_cfg as C  # noqa: E402
from models_v2.s18 import w1_eval_tab as WT  # noqa: E402
from models_v2.s18 import w6dx_out as IO  # noqa: E402
from models_v2.s18 import w10x_diag as DG  # noqa: E402
from models_v2.s18 import w10x_doc as DOC  # noqa: E402

ROOT = C.ROOT
REP = ROOT / "docs/otchety/harj_struct/W10"
OUT = {"MAIN": REP / "W10_MAIN.csv", "YEARS": REP / "W10_YEARS.csv", "REPORT": REP / "W10_REPORT.md"}
CODE = tuple("models_v2/s18/%s.py" % m for m in ("w10x", "w10x_diag", "w10x_doc", "w10x_chk")) + ("models_v2/s18/w6dx_out.py",)
Y1 = "W10-Y1"
MAINROWS = (("H-Y:U1n", "W9-U1n"), ("H-Y:S2n", "W8-S2n"), ("H-Y:S1c", "W8-S1c"))
FAM = (("H-Y1", Y1, "W10-Y1l"), ("H-Y2", Y1, "S-RCK"), ("H-YK2", Y1, "K2"), ("H-YK3", Y1, "K3"), ("H-Y1c1", Y1, "W10-Y1e"))
REFS = tuple((Y1, b) for b in ("S-RCD", "W1-A", "W6-Q1", "W6-Q2", "W4-O1a", "W8-U1", "X1", "W5-G", "K1")) + (("W10-Y1l", "S-RCK"),)
EXTRA = ("H-Y:Q-L", "W9-U1n", "W10-Y1l")
ID = ("qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_dm_lag5", "p_boot")
COLS = ("block hypothesis series base n qlike_h qlike_b delta_pct lo90 hi90 p_dm p_dm_lag5 p_boot p_spa_c p_adj p_holm_wave adj n_holm nominal ident verdict c_day_20220224 delta_wo_day "
        "delta_2197 p_dm_2197 on_day share_top1 share_top5 share_top3m months_top3 delta_wo_top1 delta_wo_top5").split()
NOTE = "W10-Y1 — единственный main; S-RCK и W1-A не заменяются, победитель не называется"


def verdict(delta, p_dm, p_holm, p_spa, name: str = "") -> str:
    """Разд. 7 плана: «подтверждено» = Δ < 0 ∧ p Холма N < 0,05 ∧ p SPA < 0,05 (№ 158); номинально = Δ < 0 ∧ p DM < 0,05; знак — минус лучше (№ 125/140)."""
    pre = name + ": " if name else ""
    if not delta < 0:
        return pre + "пользы не показала (Δ ≥ 0)"
    if p_holm < S.ALPHA and p_spa < S.ALPHA:
        return pre + "подтверждено (p Холма N < 0,05 и p SPA < 0,05) на изученной истории, после просмотра W9 и W9_DX; не независимое подтверждение"
    if p_dm < S.ALPHA:
        return pre + "номинально (p DM < 0,05); не подтверждено (p Холма N ≥ 0,05 или p SPA ≥ 0,05)"
    return pre + "численно лучше, номинально не значимо (p DM ≥ 0,05)"


def ident(r: dict, f, what: str) -> str:
    bad = [c for c in ID if not IO.same(r[c], f[c])] + (["n"] if int(r["n"]) != int(f["n"]) else [])
    if bad:
        raise SystemExit("%s: строка модуля ≠ строке оценщика по %s — отказ" % (what, bad))
    return "= %s" % what


def load() -> dict:
    ps = C.Paths(wave="W10")
    D = C.load_inputs("Y", ps)
    cp = C.read_cp(ps.ckpt)
    D.update(ls=AT.losses(D["rv"], D["F"]), st=pd.read_csv(REP / "Y/EVAL_STATS.csv", comment="#"), eval_key=cp.get(C.eval_key("Y", "W10")), ps=ps)
    st = D["st"]
    if not (st["n_holm"] == D["N"]).all():
        raise SystemExit("n_holm в EVAL_STATS ≠ N ключа S.W10.Y.registered — отказ")
    return D


def status(D: dict) -> str:
    k = D["eval_key"]
    return ("посчитано; ключ S.W10.Y.eval записан %s" % k["written_at"]) if isinstance(k, dict) else "посчитано, предварительно (ключа S.W10.Y.eval ещё нет)"


def build(D: dict):  # xtask: длинная — один проход по четырём блокам строк плана разд. 4 с общим `add`; дробление разорвало бы замыкание rows/yrs
    ls, tp, N, st = D["ls"], D["tp"], D["N"], D["st"]
    allm = np.ones(len(tp), bool)
    stm = st[(st["kind"] == "main") & (st["window"] == "M")].set_index("hypothesis")
    stref = st[st["kind"] == "reference"].set_index("hypothesis")
    hv = S.holm_n(stm["p_dm"].to_numpy(float), N)
    if not all(IO.same(a, b) for a, b in zip(hv, stm["p_holm_N"])):
        raise SystemExit("Холм N ключа ≠ p_holm_N оценщика — отказ")
    spa = WT.spa_blocks(ls, [f for f in FAM])
    gr = DG.groups(D["rv"], *DG.thresholds(D["rv"], tp, D["d"]))
    rows, yrs = [], []

    def add(block, hid, h, b, adj, p_adj, p_spa, p_wave, idt, vt, diag):
        r = AT._row("main", "M", hid, h, b, ls, tp, allm)
        rec = dict(block=block, hypothesis=hid, series=h, base=b, n=r["n"], **{c: r[c] for c in ID}, p_spa_c=p_spa, p_adj=p_adj, p_holm_wave=p_wave, adj=adj, n_holm=N,
                   nominal=bool(r["delta_pct"] < 0 and r["p_dm"] < S.ALPHA), ident=idt(r), verdict=vt(r, p_adj, p_spa))
        if diag:
            rec.update(DG.day_cols(ls, h, b, tp, r["delta_pct"]))
            rec.update({k: v for k, v in DG.conc(ls[h], ls[b], tp).items() if k.startswith(("share", "months", "delta_wo"))})
            yrs.extend(DG.year_rows(tp, ls, hid, h, b) + DG.price_rows(ls[h], ls[b], gr, hid, h, b, r["delta_pct"]))
        rows.append(rec)
        return r

    for hid, b in MAINROWS:
        r0 = AT._row("main", "M", hid, Y1, b, ls, tp, allm)
        add("main", hid, Y1, b, "Холм N построчно", float(S.holm_n([r0["p_dm"]], N)[0]), float(WT.spa_blocks(ls, [(hid, Y1, b)])[b][1]["p_c"]), np.nan,
            lambda r, f="ref|%s|%s" % (Y1, b): ident(r, stref.loc[f], "ref|W10-Y1|" + r["base"]),
            lambda r, ph, ps, n=("натуральный сплайн против квадратичной формы при равной сложности" if hid == "H-Y:U1n" else ""): verdict(r["delta_pct"], r["p_dm"], ph, ps, n), True)
    for hid, h, b in FAM:
        ps = float(spa[b][1]["p_c"])
        if abs(ps - float(stm.at[hid, "p_spa_c"])) > 1e-12:
            raise SystemExit("p SPA семейства %s ≠ оценщику — отказ" % hid)
        add("family", hid, h, b, "Холм N оценщика", float(stm.at[hid, "p_holm_N"]), ps, float(stm.at[hid, "p_holm_wave"]),
            lambda r, f=hid: ident(r, stm.loc[f], "строка оценщика " + f), lambda r, ph, ps_: verdict(r["delta_pct"], r["p_dm"], ph, ps_), True)
    for h, b in REFS:
        add("ref", "ref|%s|%s" % (h, b), h, b, "Бонферрони N", np.nan, np.nan, np.nan, lambda r, f="ref|%s|%s" % (h, b): ident(r, stref.loc[f], f),
            lambda r, ph, ps: "справочно (Бонферрони N); «подтверждено» не присваивается", False)
    for rec in rows:
        if rec["block"] == "ref":
            rec["p_adj"] = min(1.0, N * rec["p_dm"])
    add("ref-extra", EXTRA[0], EXTRA[1], EXTRA[2], "Бонферрони N", np.nan, np.nan, np.nan, lambda r: "нет справочной строки оценщика (строка модуля W10)",
        lambda r, ph, ps: "справочно (Бонферрони N); без SPA и вердикта «подтверждено»", True)
    rows[-1]["p_adj"] = min(1.0, N * rows[-1]["p_dm"])
    m = pd.DataFrame(rows).reindex(columns=COLS)
    return m, pd.DataFrame(yrs)


def sha_tree(*roots) -> dict:
    out = {}
    for r in roots:
        for p in ([r] if r.is_file() else sorted(r.rglob("*")) if r.exists() else []):
            if p.is_file():
                out[str(p.relative_to(ROOT)) if ROOT in p.parents else str(p)] = IO.sha(p)
    return out


def header(kind: str, D: dict, md: bool = False) -> str:
    h = hashlib.sha256(b"".join((ROOT / p).read_bytes() for p in CODE)).hexdigest()
    ins = dict(D["inputs"]) | {str(p.relative_to(ROOT)): IO.sha(p) for p in (REP / "Y/EVAL_STATS.csv", REP / "W10_STAT_PLAN.md")}
    ins |= {rel: IO.sha(ROOT / rel) for _, rel, _ in D["wave"].saved}
    ins |= {k + "_vector": hashlib.sha256(np.asarray(D["F"][k], float).tobytes()).hexdigest() for k in ("K1", "K2", "K3", "X1", "W5-G")}
    ln = ["w10x-1 · %s · статус: %s · DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение" % (kind, status(D)),
          "записано %s по часам машины; код sha256 %s (%s)" % (datetime.datetime.now().isoformat(timespec="seconds"), h, ", ".join(CODE)),
          "входы sha256: " + "; ".join("%s=%s" % kv for kv in ins.items())]
    return "".join(("<!-- %s -->\n" if md else "# %s\n") % x for x in ln)


def hdr_lines(p, md: bool) -> list:
    pre = "<!--" if md else "#"
    return [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith(pre) and "записано" not in ln and "статус:" not in ln]


def compare(D: dict, m, y, rep: str) -> list:
    bad = []
    for k, text, md in (("MAIN", IO.body(m), False), ("YEARS", IO.body(y), False), ("REPORT", rep, True)):
        p = OUT[k]
        same = p.exists() and IO.file_body(p) == text and hdr_lines(p, md) == [ln.rstrip("\n") for ln in header(k, D, md).splitlines() if "записано" not in ln and "статус:" not in ln]
        bad += [] if same else [k]
    return bad


def main(argv) -> int:
    from models_v2.s18 import w10x_chk as CHK
    if not set(argv) & {"--write", "--check", "--preview"}:
        print(__doc__)
        return 2
    if "--write" in argv and any(p.exists() for p in OUT.values()):
        raise SystemExit("выходы W10 уже есть — повторная запись отказана (№ 182 а)")
    before = sha_tree(REP, ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv")
    D = load()
    m, y = build(D)
    notes = CHK.run(D, m, y)
    rep = DOC.render(m, y, dict(status=status(D), N=D["N"], nw=D["key"]["n_wide"], note=NOTE, notes=notes))
    print("\n".join(notes))
    if "--preview" in argv:
        print(rep)
        return 0
    if "--check" in argv:
        bad = compare(D, m, y, rep)
        ro = sha_tree(REP, ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv") == before
        print("sha256 всех выходов и ключевых файлов до и после проверки: %s" % ("совпадают" if ro else "РАЗЛИЧАЮТСЯ"))
        print("check: %s" % ("ok — файлы совпадают с пересчётом" if not bad and ro else "FAIL: " + ", ".join(bad or ["запись в --check"])))
        return 0 if ro and not bad else 1
    IO.write(OUT["MAIN"], header("MAIN", D) + IO.body(m))
    IO.write(OUT["YEARS"], header("YEARS", D) + IO.body(y))
    IO.write(OUT["REPORT"], header("REPORT", D, True) + rep)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
