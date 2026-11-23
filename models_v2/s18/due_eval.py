"""UE (Ж-307; `docs/otchety/harj_struct/DRE/UE/STAT_PLAN.md` разд. 4, 9, 10): оценка пилота UE по сохранённым рядам `data/regen/harj_struct/DRE/UE/UE-{x,c,k}.parquet` и ключам CHECKPOINT.
Статус: разведочный пилот на изученной истории; гипотеза возникла после просмотра Ж-306, RG выбран после просмотра Ж-304; не подтверждение. N программы — только из `S.UE.registered`
(не число строк, не максимум по ключам, не N ключей RG и DR). Ключ `S.UE.eval` пишет координатор ДО этого модуля (№ 123): `{"series_sha256": {"UE-x": …, "UE-c": …, "UE-k": …}, "code_sha256": {имя файла: sha}}`;
модуль CHECKPOINT и ALL_TRIALS не пишет, без ключа или при sha рядов ≠ ключу — отказ до записи; имена кода в ключе (`due_rule.py`, `due_eval.py`, `due_eval_t.py`, `due_doc.py`) сверяются с файлами.
Публичное API: `registered(cp)`; `load(ps) -> dict` (боевое чтение); `compute(ps=None, L=None) -> dict` (L — подмена загрузки для проверок на синтетическом корне); `texts(res)`; `write(ps=None, L=None)`; `check(ps=None, L=None) -> list` (только читает).
`write`: все сверки и таблицы — в памяти до первой записи; существующий файл с иным содержимым — отказ; CHECKPOINT и ALL_TRIALS до и после равны.
CLI: `python3 -W ignore -m models_v2.s18.due_eval --write | --check`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import due_doc as DOC
from models_v2.s18 import due_eval_t as T
from models_v2.s18 import due_rule as UR
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w1_eval_tab as WT
from models_v2.s18 import w15_eval as E

V, KEY_REG, KEY_EVAL, IDS = "due-eval-1", UR.KEY, "S.UE.eval", UR.IDS
OUT = {"UE_MAIN.csv": ("main", "ue-main-1"), "UE_BOUND.csv": ("bound", "ue-bound-1"), "UE_ACT.csv": ("act", "ue-act-1"), "UE_COEF.csv": ("coef", "ue-coef-1"), "UE_YEARS.csv": ("years", "ue-years-1"),
       "UE_ANSWERS.csv": ("answers", "ue-answers-1")}
REPORT, CODE = "UE_REPORT.md", ("due_eval.py", "due_eval_t.py", "due_doc.py", "due_rule.py")
STATUS = "разведочный пилот на изученной истории (2018-01-04…2026-11-10, 2198 дат t⁺, 24.02.2022 входит); гипотеза после просмотра Ж-306, RG выбран после просмотра Ж-304; независимой проверки гипотезы нет"
DRE_DIR = "docs/otchety/harj_struct/DRE"
REFS = {"t1": (DRE_DIR + "/DRE_HIST_T1.csv", "b021b1d7735ac10cfe4e86d4222bf6a0c4c2c1ff9073a5721b8319d5fd9eb29a"), "rg": (DRE_DIR + "/RG/RG_MAIN.csv", "9e1470901b2facd1b75177851bfd9f4f4226549e30f5d0355e4c9db11449982f"),
        "or": (DRE_DIR + "/OR/OR_DAYS.csv", "4237d695c3c7e727afd5bb6fc49da5cf2f52a83e7311ecd374f07bb49c193168"),
        "store": ("data/regen/harj_struct/W3/K/store/wk_store.npz", "d377b46b168f986cecde321e186ef94622db3cb7119840621d7e678f1b5e9ae3")}
N_D, N_OR = 2198, 22


def registered(cp: dict) -> dict:
    k = cp.get(KEY_REG)
    ks = ("n", "n_base", "n_wide", "n_wide_base", "rows")
    if not (isinstance(k, dict) and all(isinstance(k.get(f), int) for f in ks) and isinstance(k.get("ids"), list)):
        raise SystemExit("нет %s с n, n_base, n_wide, n_wide_base, rows, ids — оценка отказана" % KEY_REG)
    bad = []
    if k["n"] != k["n_base"] + k["rows"] or k["n_wide"] < k["n_wide_base"] + 2 * k["rows"]:
        bad.append("n ≠ n_base + rows или n_wide < n_wide_base + 2·rows")
    if sorted(k["ids"]) != sorted(IDS) or k["rows"] != len(IDS):
        bad.append("ids %s ≠ %s" % (k["ids"], list(IDS)))
    if bad:
        raise SystemExit("%s: %s — оценка отказана" % (KEY_REG, "; ".join(bad)))
    return k


def _sha_code() -> dict:
    here = Path(__file__).resolve().parent
    return {n: C.sha(here / n) for n in CODE}


def _ref(ps, k: str) -> Path:
    p = ps.root / REFS[k][0]
    if not p.exists() or C.sha(p) != REFS[k][1]:
        raise SystemExit("%s: нет файла или sha256 ≠ CARD разд. 4 — оценка отказана" % REFS[k][0])
    return p


def _z1(ps, d) -> np.ndarray:
    z = np.load(_ref(ps, "store"), allow_pickle=False)
    pos = pd.DatetimeIndex(z["dates"]).get_indexer(pd.DatetimeIndex(d))
    return np.where(pos >= 0, np.asarray(z["z1"], float)[np.maximum(pos, 0)], np.nan)


def load(ps: UR.Paths) -> dict:
    """Боевое чтение: ключи и допуск (`require`), входы и ряды UE-x/UE-c/UE-k; K1–K3 — `w15_eval.load("DR")` (N оттуда не берётся). Реальную RV кроме сохранённого `rck` не читает."""
    cp = C.read_cp(ps.ckpt)
    reg = registered(cp)
    UR.require(ps)
    D = UR.load(ps)
    inp = E.load("DR", C.Paths(ps.root, wave=E.WAVE))
    same = lambda a, b: np.array_equal(np.asarray(a, float).view(np.int64), np.asarray(b, float).view(np.int64))
    if not (same(inp["rv"], D["rv"]) and (pd.DatetimeIndex(inp["tp"]) == pd.DatetimeIndex(D["tp"])).all() and same(inp["F"][T.W9], D["W9"]) and same(inp["F"][T.DRE], D["DRe"])):
        raise SystemExit("rck / W9 / DRe из w15_eval ≠ чтению due_rule побитно — оценка отказана")
    miss = [str(ps.series[i]) for i in IDS if not ps.series[i].exists()]
    if miss:
        raise SystemExit("нет рядов UE: %s — оценка отказана" % miss)
    rg = pd.read_parquet(ps.inp["RGe"])
    od = pd.read_csv(_ref(ps, "or"), comment="#")
    od = pd.DatetimeIndex(od.loc[od["border"] == "OR-c", "t_plus"])
    if len(od) != N_OR:
        raise SystemExit("OR_DAYS.csv: %d дат OR-c ≠ %d — оценка отказана" % (len(od), N_OR))
    return dict(D, K={k: np.asarray(inp["F"][k], float) for k in ("K1", "K2", "K3")}, fr={i: pd.read_parquet(ps.series[i]) for i in IDS}, shas={i: C.sha(ps.series[i]) for i in IDS},
                inputs=dict(inp["inputs"], **D["shas"]), z1=_z1(ps, D["d"]), lab=rg["label"].to_numpy(object), or_days=od, N=reg["n"], reg=reg, cp=cp, real=True)


def _key_bad(ps, L: dict) -> None:
    ek = L["cp"].get(KEY_EVAL)
    if not isinstance(ek, dict):
        raise SystemExit("нет ключа %s — таблицы с p без ключа (№ 123) — оценка отказана" % KEY_EVAL)
    if ek.get("series_sha256") != L["shas"]:
        raise SystemExit("sha рядов UE ≠ ключу %s — оценка отказана" % KEY_EVAL)
    code = _sha_code()
    bad = [n for n, s in (ek.get("code_sha256") or {}).items() if code.get(n) != s]
    if bad:
        raise SystemExit("sha кода %s ≠ ключу %s — оценка отказана" % (bad, KEY_EVAL))
    if ps.passport.exists() and json.loads(ps.passport.read_text(encoding="utf-8")).get("sha256", {}).get("series") != L["shas"]:
        raise SystemExit("sha рядов ≠ паспорту UE_SERIES.json — оценка отказана")


def _ref_bad(ps, ls: dict, tp) -> list:
    """STAT_PLAN разд. 9: Q W9, DRe, K1–K3 = DRE_HIST_T1.csv, Q RG-e и строка RG-e против W9 = RG_MAIN.csv (12 значащих цифр)."""
    g = lambda v: "%.12g" % v
    t1 = pd.read_csv(_ref(ps, "t1"), comment="#").set_index("base")
    rg = pd.read_csv(_ref(ps, "rg"), comment="#")
    for k in (T.W9, "K1", "K2", "K3"):
        if g(ls[k].mean()) != g(t1.loc[k, "qlike_base"]):
            raise SystemExit("Q %s ≠ DRE_HIST_T1.csv — оценка отказана" % k)
    if g(ls[T.DRE].mean()) != g(t1.loc[T.W9, "qlike_dre"]) or g(ls[T.RGE].mean()) != g(T._one(rg, hypothesis="H-RG:DRe")["qlike_h"]):
        raise SystemExit("Q DRe / RG-e ≠ DRE_HIST_T1.csv / RG_MAIN.csv — оценка отказана")
    r, ref = E.row("UE", "6б", "сверка", "сверка", T.RGE, T.W9, ls, tp, 1), T._one(rg, hypothesis="RG-e:W9")
    for c in ("delta_pct", "p_dm", "lo90_pct", "hi90_pct"):
        if g(r[c]) != g(ref[c]):
            raise SystemExit("RG-e против W9: %s ≠ RG_MAIN.csv — оценка отказана" % c)
    return ["Q W9, DRe, K1, K2, K3 = DRE_HIST_T1.csv; Q RG-e и строка RG-e против W9 (Δ, p DM, 90 %) = RG_MAIN.csv (12 знач. цифр)"]


def compute(ps: UR.Paths | None = None, L: dict | None = None) -> dict:
    ps = ps or UR.Paths()
    L = L if L is not None else load(ps)
    _key_bad(ps, L)
    fr, tp = L["fr"], pd.DatetimeIndex(L["tp"])
    bad = UR.series_bad(fr, L) + (UR.real_bad(fr) if L.get("real") else [])
    if bad or (L.get("real") and len(tp) != N_D) or int((tp == E.DAY).sum()) != 1:
        raise SystemExit("ряды UE: %s — оценка отказана" % ("; ".join(bad) or "не 2198 дат или 24.02.2022 не одна"))
    F = {T.UX: fr[T.UX]["F"].to_numpy(float), T.UC: fr[T.UC]["F"].to_numpy(float), T.UK: fr[T.UK]["F"].to_numpy(float), T.RGE: np.asarray(L["RG"], float), T.DRE: np.asarray(L["DRe"], float),
         T.W9: np.asarray(L["W9"], float), **L["K"]}
    ls, N = WT.losses(L["rv"], F), L["N"]
    chk = ["ряды UE-x, UE-c, UE-k: d, t⁺, rv, RG, W9, DRe, x, k_d, den = входам / пересчёту побитно; UE-x = RG-e на строках src = RG; UE-k = min(UE-x, max(W9, DRe)); UE-c = RG-e без повышения; sha рядов = ключу %s" % KEY_EVAL]
    chk += _ref_bad(ps, ls, tp) if L.get("real") else []
    main, bound, years = T.main_rows(ls, tp, N), T.bound_rows(ls, F, tp, N), T.years(ls, F, tp)
    src = {i: fr[i]["src"].to_numpy(object) for i in IDS}
    src["x"] = fr[T.UX]["x"].to_numpy(float)
    act = pd.concat([T.act(ls, F, src, L["lab"], tp, L["or_days"]), T.z1_link(src["x"], L["z1"])], ignore_index=True)
    cf = T.coef(dict(fx=fr[T.UX].reset_index(drop=True), fc=fr[T.UC].reset_index(drop=True)))
    chk.append("тождества: G⁺ − L⁻ = Q_RG − Q (1e-12) у UE-x, UE-c, UE-k; Σ выходов выше обоих = Q_UE-x − Q_UE-k (1e-12); Σ c_p = Δ (1e-10); пул месяцев пересчитан = n_train")
    if not ps.admit.exists():
        raise SystemExit("нет ADMIT.json — допуск обязателен — оценка отказана")
    return dict(main=main, bound=bound, years=years, act=act, coef=cf, answers=T.answers(main, bound, act, cf), N=N, reg=L["reg"], sha=L["shas"], inputs=L["inputs"], checks=chk, key=L["cp"][KEY_EVAL],
                admit=json.loads(ps.admit.read_text(encoding="utf-8")), verify=DOC.verified(ps.doc))


def head(name: str, v: str, res: dict) -> str:
    code = "; ".join("%s=%s" % kv for kv in _sha_code().items())
    ins = "; ".join("%s=%s" % kv for kv in sorted(res["inputs"].items()))
    ser = "; ".join("%s=%s" % kv for kv in res["sha"].items())
    return ("# %s · %s · статус: %s\n# код sha256: %s\n# входы sha256: %s; ряды UE: %s\n# N программы %d из ключа %s; ключ %s записан %s; Холм внутри 10 строк; B = %d, блок %d, seed %d\n"
            % (v, name, STATUS, code, ins, ser, res["N"], KEY_REG, KEY_EVAL, res["key"].get("written_at", "—"), S.B, S.MEAN_BLOCK, S.SEED))


def texts(res: dict) -> dict:
    tx = {n: head(n, v, res) + res[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for n, (k, v) in OUT.items()}
    tx[REPORT] = DOC.report(res, head(REPORT, DOC.V, res))
    return tx


def _hashes(ps: UR.Paths) -> dict:
    return {p.name: (C.sha(p) if p.exists() else "") for p in (ps.ckpt, ps.trials)}


def _snap(ps: UR.Paths) -> dict:
    d = {str(p): C.sha(p) for p in ps.doc.glob("*") if p.is_file()} if ps.doc.is_dir() else {}
    return dict(d, **{str(p): C.sha(p) for p in [*ps.series.values(), ps.passport] if p.exists()}, **_hashes(ps))


def _put(p: Path, s: str) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(s, encoding="utf-8")
    tmp.replace(p)


def write(ps: UR.Paths | None = None, L: dict | None = None) -> dict:
    ps = ps or UR.Paths()
    h0 = _hashes(ps)
    res = compute(ps, L)
    tx, d = texts(res), ps.doc
    stale = [n for n, s in tx.items() if (d / n).exists() and (d / n).read_text(encoding="utf-8") != s]
    if stale or not d.is_dir():
        raise SystemExit("файл уже есть с иным содержимым: %s (или нет каталога) — запись отказана до записи" % ", ".join(stale))
    if _hashes(ps) != h0:
        raise SystemExit("CHECKPOINT/ALL_TRIALS изменились во время расчёта — отказ до записи")
    for n, s in tx.items():
        if not (d / n).exists():
            _put(d / n, s)
    if _hashes(ps) != h0:
        raise SystemExit("CHECKPOINT/ALL_TRIALS изменились во время записи")
    return res


def check(ps: UR.Paths | None = None, L: dict | None = None) -> list:
    ps = ps or UR.Paths()
    before, bad = _snap(ps), []
    res = compute(ps, L)
    tx = texts(res)
    for n, s in tx.items():
        p = ps.doc / n
        if not p.exists() or p.read_text(encoding="utf-8") != s:
            bad.append("%s: файл ≠ пересчёту из рядов и ключей" % n)
    osha = res["key"].get("outputs_sha256") or {}
    bad += ["%s: sha ≠ ключу %s" % (n, KEY_EVAL) for n, s in osha.items() if (ps.doc / n).exists() and C.sha(ps.doc / n) != s]
    if (ps.doc / REPORT).exists():
        bad += DOC.check((ps.doc / REPORT).read_text(encoding="utf-8"), res)
    return bad + ([] if _snap(ps) == before else ["CHECKPOINT/ALL_TRIALS/выходы изменились — проверка не только читает"])


def main(a: list) -> int:
    if a == ["--write"]:
        write()
        return 0
    if a == ["--check"]:
        bad = check()
        print("\n".join(bad) or "OK: UE_*.csv и UE_REPORT.md = пересчёту; ключ S.UE.eval = рядам; CHECKPOINT/ALL_TRIALS не тронуты")
        return 1 if bad else 0
    print("использование: --write | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
