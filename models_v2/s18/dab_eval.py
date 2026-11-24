"""AB (Ж-308; `docs/otchety/harj_struct/DRE/AB/STAT_PLAN.md` разд. 4, 9, 10): оценка пилота AB по сохранённым рядам `data/regen/harj_struct/DRE/AB/AB-{j,a,b,c}.parquet` и ключам CHECKPOINT.
Статус: разведочный пилот на изученной истории; гипотеза возникла после результата UE (Ж-307), RG выбран после просмотра Ж-304; не подтверждение. N программы — только из `S.AB.registered`
(не число строк, не максимум по ключам, не N ключей UE, RG и DR). Ключ `S.AB.eval` пишет координатор ДО этого модуля (№ 123): `{"series_sha256": {"AB-j": …, "AB-a": …, "AB-b": …, "AB-c": …},
"code_sha256": {имя файла: sha}, "written_at": "…"}` (по желанию `"outputs_sha256": {имя CSV/MD: sha}` — сверяется в `--check`); модуль CHECKPOINT и ALL_TRIALS не пишет, без ключа или при sha рядов ≠ ключу —
отказ до записи; имена кода в ключе (`dab_rule.py`, `dab_eval.py`, `dab_eval_t.py`, `dab_doc.py`) сверяются с файлами.
Публичное API: `registered(cp)`; `load(ps) -> dict` (боевое чтение); `compute(ps=None, L=None) -> dict` (L — подмена загрузки для проверок на синтетическом корне: d, tp, rv, W9, DRe, RG, K{K1,K2,K3}, fr{id: DataFrame},
shas, inputs, S (маска строк выпуска), N, reg, cp, real); `texts(res)`; `write(ps=None, L=None)`; `check(ps=None, L=None) -> list` (только читает).
`write`: все сверки и таблицы — в памяти до первой записи; существующий файл с иным содержимым — отказ; CHECKPOINT и ALL_TRIALS до и после равны.
CLI: `python3 -W ignore -m models_v2.s18.dab_eval --write | --check`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import dab_doc as DOC
from models_v2.s18 import dab_eval_t as T
from models_v2.s18 import dab_rule as DR
from models_v2.s18 import due_eval as UE
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w1_eval_tab as WT
from models_v2.s18 import w15_eval as E

V, KEY_REG, KEY_EVAL, IDS = "dab-eval-1", DR.KEY, "S.AB.eval", DR.IDS
OUT = {"AB_MAIN.csv": ("main", "ab-main-1"), "AB_BOUND.csv": ("bound", "ab-bound-1"), "AB_ACT.csv": ("act", "ab-act-1"), "AB_COEF.csv": ("coef", "ab-coef-1"), "AB_YEARS.csv": ("years", "ab-years-1"),
       "AB_ANSWERS.csv": ("answers", "ab-answers-1")}
REPORT, CODE = "AB_REPORT.md", ("dab_eval.py", "dab_eval_t.py", "dab_doc.py", "dab_rule.py")
STATUS = "разведочный пилот на изученной истории (2018-01-04…2026-11-10, 2198 дат t⁺, 24.02.2022 входит); гипотеза после результата UE (Ж-307), RG выбран после просмотра Ж-304; независимой проверки гипотезы нет"
N_D = 2198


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


def load(ps: DR.Paths) -> dict:
    """Боевое чтение: ключи и допуск (`require`), входы и ряды AB; K1–K3 — `w15_eval.load("DR")` (N оттуда не берётся); S — строки выпуска AB (активные месяцы вне маски). Реальную RV кроме сохранённого `rck` не читает."""
    cp = C.read_cp(ps.ckpt)
    reg = registered(cp)
    DR.require(ps)
    D = DR.load(ps)
    inp = E.load("DR", C.Paths(ps.root, wave=E.WAVE))
    same = lambda a, b: np.array_equal(np.asarray(a, float).view(np.int64), np.asarray(b, float).view(np.int64))                  # noqa: E731
    if not (same(inp["rv"], D["rv"]) and (pd.DatetimeIndex(inp["tp"]) == pd.DatetimeIndex(D["tp"])).all() and same(inp["F"][T.W9], D["W9"]) and same(inp["F"][T.DRE], D["DRe"])):
        raise SystemExit("rck / W9 / DRe из w15_eval ≠ чтению dab_rule побитно — оценка отказана")
    miss = [str(ps.series[i]) for i in IDS if not ps.series[i].exists()]
    if miss:
        raise SystemExit("нет рядов AB: %s — оценка отказана" % miss)
    fr, Ms = {i: pd.read_parquet(ps.series[i]) for i in IDS}, DR.setup()
    return dict(D, K={k: np.asarray(inp["F"][k], float) for k in ("K1", "K2", "K3")}, fr=fr, shas={i: C.sha(ps.series[i]) for i in IDS}, inputs=dict(inp["inputs"], **D["shas"]),
                S=fr[T.XJ]["active"].to_numpy(bool) & Ms[0]["ctx"]["inf"], Ms=Ms, N=reg["n"], reg=reg, cp=cp, real=True)


def _key_bad(ps, L: dict) -> None:
    ek = L["cp"].get(KEY_EVAL)
    if not isinstance(ek, dict):
        raise SystemExit("нет ключа %s — таблицы с p без ключа (№ 123) — оценка отказана" % KEY_EVAL)
    if ek.get("series_sha256") != L["shas"]:
        raise SystemExit("sha рядов AB ≠ ключу %s — оценка отказана" % KEY_EVAL)
    code = _sha_code()
    bad = [n for n, s in (ek.get("code_sha256") or {}).items() if code.get(n) != s]
    if bad:
        raise SystemExit("sha кода %s ≠ ключу %s — оценка отказана" % (bad, KEY_EVAL))
    if ps.passport.exists() and json.loads(ps.passport.read_text(encoding="utf-8")).get("sha256", {}).get("series") != L["shas"]:
        raise SystemExit("sha рядов ≠ паспорту AB_SERIES.json — оценка отказана")


def compute(ps: DR.Paths | None = None, L: dict | None = None) -> dict:
    ps = ps or DR.Paths()
    L = L if L is not None else load(ps)
    _key_bad(ps, L)
    fr, tp = L["fr"], pd.DatetimeIndex(L["tp"])
    bad = DR.series_bad(fr, L) + (DR.real_bad(fr, L["Ms"]) if L.get("real") else [])
    if bad or (L.get("real") and len(tp) != N_D) or int((tp == E.DAY).sum()) != 1:
        raise SystemExit("ряды AB: %s — оценка отказана" % ("; ".join(bad) or "не 2198 дат или 24.02.2022 не одна"))
    F = {i: fr[i]["F"].to_numpy(float) for i in IDS}
    F.update({T.RGE: np.asarray(L["RG"], float), T.DRE: np.asarray(L["DRe"], float), T.W9: np.asarray(L["W9"], float), **L["K"]})
    ls, N, top, Sm = WT.losses(L["rv"], F), L["N"], fr[T.XJ]["top"].to_numpy(bool), np.asarray(L["S"], bool)
    chk = ["ряды AB-j, AB-a, AB-b, AB-c: d, t⁺, rv, RG, W9, DRe = входам побитно; src = RG → F = RG-e копией; AB-a: b̂ ≡ 0, AB-b: â ≡ 0, AB-c: ĉ-ряд; оценки постоянны в месяце; метка = drg_rule.labels; sha рядов = ключу %s" % KEY_EVAL]
    chk += UE._ref_bad(ps, ls, tp) if L.get("real") else []
    main, bound, years = T.main_rows(ls, tp, N), T.bound_rows(ls, F, tp, N), T.years(ls, F, tp)
    act = pd.concat([T.act(ls, F, top, Sm, tp), T.mult(F, top, Sm)], ignore_index=True)
    cf = T.coef({i: fr[i].reset_index(drop=True) for i in IDS})
    chk.append("тождества: G⁺ − L⁻ = Q_RG − Q (1e-12) у AB-j, AB-a, AB-b, AB-c; разложение AB-j; ряд = RG-e вне S; Σ c_p = Δ (1e-10); N = n ключа %s" % KEY_REG)
    if not ps.admit.exists():
        raise SystemExit("нет ADMIT.json — допуск обязателен — оценка отказана")
    return dict(main=main, bound=bound, years=years, act=act, coef=cf, answers=T.answers(main, cf), N=N, reg=L["reg"], sha=L["shas"], inputs=L["inputs"], checks=chk, key=L["cp"][KEY_EVAL],
                admit=json.loads(ps.admit.read_text(encoding="utf-8")), verify=DOC.verified(ps.doc))


def head(name: str, v: str, res: dict) -> str:
    code = "; ".join("%s=%s" % kv for kv in _sha_code().items())
    ins = "; ".join("%s=%s" % kv for kv in sorted(res["inputs"].items()))
    ser = "; ".join("%s=%s" % kv for kv in res["sha"].items())
    return ("# %s · %s · статус: %s\n# код sha256: %s\n# входы sha256: %s; ряды AB: %s\n# N программы %d из ключа %s; ключ %s записан %s; Холм внутри 12 строк; B = %d, блок %d, seed %d\n"
            % (v, name, STATUS, code, ins, ser, res["N"], KEY_REG, KEY_EVAL, res["key"].get("written_at", "—"), S.B, S.MEAN_BLOCK, S.SEED))


def texts(res: dict) -> dict:
    tx = {n: head(n, v, res) + res[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for n, (k, v) in OUT.items()}
    tx[REPORT] = DOC.report(res, head(REPORT, DOC.V, res))
    return tx


def _hashes(ps: DR.Paths) -> dict:
    return {p.name: (C.sha(p) if p.exists() else "") for p in (ps.ckpt, ps.trials)}


def _snap(ps: DR.Paths) -> dict:
    d = {str(p): C.sha(p) for p in ps.doc.glob("*") if p.is_file()} if ps.doc.is_dir() else {}
    return dict(d, **{str(p): C.sha(p) for p in [*ps.series.values(), ps.passport] if p.exists()}, **_hashes(ps))


def _put(p: Path, s: str) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(s, encoding="utf-8")
    tmp.replace(p)


def write(ps: DR.Paths | None = None, L: dict | None = None) -> dict:
    ps = ps or DR.Paths()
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


def check(ps: DR.Paths | None = None, L: dict | None = None) -> list:
    ps = ps or DR.Paths()
    before, bad = _snap(ps), []
    res = compute(ps, L)
    for n, s in texts(res).items():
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
        print("\n".join(bad) or "OK: AB_*.csv и AB_REPORT.md = пересчёту; ключ S.AB.eval = рядам; CHECKPOINT/ALL_TRIALS не тронуты")
        return 1 if bad else 0
    print("использование: --write | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
