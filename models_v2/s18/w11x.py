"""W11, роль M: итоговые таблицы волны (Ж-290 п. 6; план `docs/otchety/harj_struct/W11/W11_STAT_PLAN.md`, разд. 3, 4, 7, 8). Только чтение рядов W1–W11 и `Z/EVAL_*.csv`; ничего не обучается.
Основной блок (вне `w1_eval`): `a_eval_tab._row`, p Холма = min(1, N·p) построчно, N — из ключа `S.W11.Z.registered` (№ 103, 178); тождество со строками `Z/EVAL_STATS.csv` (12 цифр, `w6dx_out.same`),
H-Z:eff-S — со столбцом qlike `W8/S/EVAL_TABLE.csv`, иначе отказ. D-base и коэффициенты — `w11x_dbase`; диагностики 24.02.2022 и годы — `w10x_diag` (импорт, код W10 не правится).
Выходы: W11_MAIN.csv, W11_YEARS.csv, W11_DBASE.csv, W11_COEF.csv, W11_REPORT.md; статус «посчитано, предварительно» до ключа `S.W11.Z.eval`, затем — из ключа.
Запуск: python3 -W ignore -m models_v2.s18.w11x --write | --check | --preview   (`--check` только читает: sha всех выходов и ключевых файлов до и после; шапка сверяется и по sha кода)"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import datetime  # noqa: E402
import hashlib  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s18 import a_eval_stat as S  # noqa: E402
from models_v2.s18 import a_eval_tab as AT  # noqa: E402
from models_v2.s18 import w1_eval_cfg as C  # noqa: E402
from models_v2.s18 import w1_eval_tab as WT  # noqa: E402
from models_v2.s18 import w6dx_out as IO  # noqa: E402
from models_v2.s18 import w10x_diag as DG  # noqa: E402
from models_v2.s18 import w11x_dbase as DB  # noqa: E402
from models_v2.s18.w11x_doc import ID, ident, ident_table, verdict  # noqa: E402,F401  (вердикт и сверки строк — в `w11x_doc`)

ROOT = C.ROOT
REP = ROOT / "docs/otchety/harj_struct/W11"
OUT = {k: REP / ("W11_%s.%s" % (k, "md" if k == "REPORT" else "csv")) for k in ("MAIN", "YEARS", "DBASE", "COEF", "REPORT")}
CODE = tuple("models_v2/s18/%s.py" % m for m in ("w11x", "w11x_dbase", "w11x_doc", "w11x_chk", "w10x_diag", "w10x_doc")) + ("models_v2/s18/w6dx_out.py",)
EXTRA_IN = ("docs/otchety/harj_struct/W11/Z/EVAL_STATS.csv", "docs/otchety/harj_struct/W11/Z/EVAL_TABLE.csv", "docs/otchety/harj_struct/W11/W11_STAT_PLAN.md",
            "docs/otchety/harj_struct/W8/S/EVAL_TABLE.csv", "docs/otchety/harj_struct/W5/P/EVAL_TABLE.csv")
H = "W11-S1cA"
MAINROWS = (("H-Z:U1n", H, "W9-U1n"), ("H-Z:S1c", H, "W8-S1c"))
EFF = ("H-Z:eff-S", "W8-S1c", "W8-S2n")
FAM = (("H-Z1", H, "W11-S1cAe"), ("H-Z2", H, "S-RCK"), ("H-ZK2", H, "K2"), ("H-ZK3", H, "K3"))
REFS = tuple((H, b) for b in ("W8-S2n", "W1-A", "S-RCD", "W6-Q1", "W6-Q2", "W4-O1a", "W8-U1", "W10-Y1", "X1", "W5-G", "K1")) + (("W11-S1cAe", "S-RCK"),)
NAMES = {"H-Z:U1n": "эффект прямого обучения над W1-A (против распределительного W9-U1n)", "H-Z:S1c": "эффект основы W1-A при прямом обучении (против W8-S1c)"}
COLS = ("block hypothesis series base n qlike_h qlike_b dq_abs delta_pct lo90 hi90 p_dm p_dm_lag5 p_boot p_spa_c p_adj p_holm_wave adj n_holm nominal ident verdict c_day_20220224 delta_wo_day "
        "delta_2197 p_dm_2197 on_day").split()
NOTE = "W11-S1cA — не новый метод (процедура W8-S1c над основой W1-A) и не строгий факторный эксперимент; S-RCK и W1-A не заменяются, победитель не называется"


def load() -> dict:
    ps = C.Paths(wave="W11")
    D = C.load_inputs("Z", ps)
    cp = C.read_cp(ps.ckpt)
    D.update(ls=AT.losses(D["rv"], D["F"]), st=pd.read_csv(REP / "Z/EVAL_STATS.csv", comment="#"), eval_key=cp.get(C.eval_key("Z", "W11")), ps=ps,
             w8=pd.read_csv(ROOT / "docs/otchety/harj_struct/W8/S/EVAL_TABLE.csv", comment="#").set_index("series"),
             w5=pd.read_csv(ROOT / "docs/otchety/harj_struct/W5/P/EVAL_TABLE.csv", comment="#").set_index("series"))
    if not (D["st"]["n_holm"] == D["N"]).all():
        raise SystemExit("n_holm в EVAL_STATS ≠ N ключа S.W11.Z.registered — отказ")
    return D


def status(D: dict) -> str:
    k = D["eval_key"]
    return ("посчитано; ключ S.W11.Z.eval записан %s" % k["written_at"]) if isinstance(k, dict) else "посчитано, предварительно (ключа S.W11.Z.eval ещё нет)"


def build_rows(D: dict):  # xtask: длинная — один проход по четырём блокам строк плана разд. 4 с общим `add`; дробление разорвало бы замыкание rows/yrs
    ls, tp, N, st = D["ls"], D["tp"], D["N"], D["st"]
    allm = np.ones(len(tp), bool)
    stm = st[(st["kind"] == "main") & (st["window"] == "M")].set_index("hypothesis")
    stref = st[st["kind"] == "reference"].set_index("hypothesis")
    spa = WT.spa_blocks(ls, list(FAM))
    rows, yrs = [], []

    def add(block, hid, h, b, adj, p_adj, p_spa, p_wave, idt, vt):
        r = AT._row("main", "M", hid, h, b, ls, tp, allm)
        if r["n"] != 2198:
            raise SystemExit("n ≠ 2198 (24.02.2022 из основной оценки не удаляется) — отказ")
        p_adj = min(1.0, N * r["p_dm"]) if adj == "Бонферрони N" else p_adj
        rec = dict(block=block, hypothesis=hid, series=h, base=b, n=r["n"], **{c: r[c] for c in ID}, dq_abs=r["qlike_h"] - r["qlike_b"], p_spa_c=p_spa, p_adj=p_adj, p_holm_wave=p_wave, adj=adj,
                   n_holm=N, nominal=bool(r["delta_pct"] < 0 and r["p_dm"] < S.ALPHA), ident=idt(r), verdict=vt(r, p_adj, p_spa))
        rec.update(DG.day_cols(ls, h, b, tp, r["delta_pct"]))
        yrs.extend(dict(y, split="row") for y in DG.year_rows(tp, ls, hid, h, b))
        rows.append(rec)

    for hid, h, b in MAINROWS:
        r0 = AT._row("main", "M", hid, h, b, ls, tp, allm)
        add("main", hid, h, b, "Холм N построчно", float(S.holm_n([r0["p_dm"]], N)[0]), float(WT.spa_blocks(ls, [(hid, h, b)])[b][1]["p_c"]), np.nan,
            lambda r, f="ref|%s|%s" % (h, b): ident(r, stref.loc[f], "строка оценщика " + f), lambda r, ph, ps, n=NAMES[hid]: verdict(r["delta_pct"], r["p_dm"], ph, ps, n))
    add("main-ref", EFF[0], EFF[1], EFF[2], "Бонферрони N", np.nan, np.nan, np.nan, lambda r: ident_table(r, D["w8"]),
        lambda r, ph, ps: "только числа: эффект прямого обучения над S-RCK (Бонферрони N); без SPA и «подтверждено»")
    for hid, h, b in FAM:
        ps = float(spa[b][1]["p_c"])
        if abs(ps - float(stm.at[hid, "p_spa_c"])) > 1e-12:
            raise SystemExit("p SPA семейства %s ≠ оценщику — отказ" % hid)
        add("family", hid, h, b, "Холм N оценщика", float(stm.at[hid, "p_holm_N"]), ps, float(stm.at[hid, "p_holm_wave"]),
            lambda r, f=hid: ident(r, stm.loc[f], "строка оценщика " + f), lambda r, ph, ps_: verdict(r["delta_pct"], r["p_dm"], ph, ps_))
    for h, b in REFS:
        add("ref", "ref|%s|%s" % (h, b), h, b, "Бонферрони N", np.nan, np.nan, np.nan, lambda r, f="ref|%s|%s" % (h, b): ident(r, stref.loc[f], f),
            lambda r, ph, ps: "справочно (Бонферрони N); «подтверждено» не присваивается")
    return pd.DataFrame(rows).reindex(columns=COLS), pd.DataFrame(yrs)


def build(D: dict) -> dict:
    m, y = build_rows(D)
    db, dy = DB.dbase_rows(D["ls"], D["tp"], D["d"], D["N"])
    fr = D["frames"]
    co = DB.coef_table(fr[H], fr["W9-U1n"], fr["W8-S1c"], D["d"])
    return dict(m=m, y=pd.concat([y, pd.DataFrame(dy)], ignore_index=True), db=pd.DataFrame([db]), co=co)


def sha_files(D: dict) -> dict:
    paths = list(OUT.values()) + [ROOT / p for p in EXTRA_IN] + [REP / "Z/REG.json", REP / "Z/ADMIT.json", ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"]
    paths += [ROOT / p for p in D["inputs"]]
    return {str(p): IO.sha(p) for p in paths if p.is_file()}


def code_sha() -> str:
    return hashlib.sha256(b"".join((ROOT / p).read_bytes() for p in CODE)).hexdigest()


def header(kind: str, D: dict, md: bool = False, code: str | None = None) -> str:
    ins = dict(D["inputs"]) | {p: IO.sha(ROOT / p) for p in EXTRA_IN}
    ins |= {k + "_vector": hashlib.sha256(np.asarray(D["F"][k], float).tobytes()).hexdigest() for k in ("K1", "K2", "K3", "X1", "W5-G")}
    ln = ["w11x-1 · %s · статус: %s · DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение" % (kind, status(D)),
          "записано %s по часам машины; код sha256 %s (%s)" % (datetime.datetime.now().isoformat(timespec="seconds"), code or code_sha(), ", ".join(CODE)),
          "входы sha256: " + "; ".join("%s=%s" % kv for kv in ins.items())]
    return "".join(("<!-- %s -->\n" if md else "# %s\n") % x for x in ln)


def norm_hdr(lines) -> list:
    """Шапка без времени записи и статуса; sha кода и входов СВЕРЯЮТСЯ (класс № 196: строка «записано» несёт sha кода и не исключается целиком)."""
    return [re.sub(r"статус: .*? · DEVELOPMENT", "DEVELOPMENT", re.sub(r"записано \S+ по часам машины; ", "", ln.rstrip("\n"))) for ln in lines]


def hdr_ok(p, kind: str, D: dict, md: bool, code: str | None = None) -> bool:
    pre = "<!--" if md else "#"
    got = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith(pre)][:3]
    return norm_hdr(got) == norm_hdr(header(kind, D, md, code).splitlines())


def body_norm(text: str) -> str:
    return "".join(ln for ln in text.splitlines(keepends=True) if not ln.startswith("Статус выходов:"))


def compare(D: dict, texts: dict) -> list:
    bad = []
    for k, text in texts.items():
        p, md = OUT[k], k == "REPORT"
        same = p.exists() and body_norm(IO.file_body(p)) == body_norm(text) and hdr_ok(p, k, D, md)
        bad += [] if same else [k]
    return bad


def texts_of(D: dict, T: dict, notes: list) -> dict:
    from models_v2.s18 import w11x_doc as DOC
    rep = DOC.render(T, dict(status=status(D), N=D["N"], nw=D["key"]["n_wide"], note=NOTE, notes=notes, w5=float(D["w5"].at["W5-P2", "qlike"])))
    return dict(MAIN=IO.body(T["m"]), YEARS=IO.body(T["y"]), DBASE=IO.body(T["db"]), COEF=IO.body(T["co"]), REPORT=rep)


def main(argv) -> int:
    from models_v2.s18 import w11x_chk as CHK
    if not set(argv) & {"--write", "--check", "--preview"}:
        print(__doc__)
        return 2
    if "--write" in argv and any(p.exists() for p in OUT.values()):
        raise SystemExit("выходы W11 уже есть — повторная запись отказана (№ 182 а)")
    D = load()
    before = sha_files(D)
    T = build(D)
    notes = CHK.run(D, T)
    tx = texts_of(D, T, notes)
    print("\n".join(notes))
    if "--preview" in argv:
        print(tx["REPORT"])
        return 0
    if "--check" in argv:
        bad = compare(D, tx)
        ro = sha_files(D) == before
        print("sha256 всех выходов и ключевых файлов до и после проверки: %s" % ("совпадают" if ro else "РАЗЛИЧАЮТСЯ"))
        print("check: %s" % ("ok — файлы совпадают с пересчётом (тело, шапка, sha кода и входов)" if not bad and ro else "FAIL: " + ", ".join(bad or ["запись в --check"])))
        return 0 if ro and not bad else 1
    for k, text in tx.items():
        IO.write(OUT[k], header(k, D, k == "REPORT") + text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
