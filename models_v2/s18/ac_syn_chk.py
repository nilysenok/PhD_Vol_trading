"""Проверки листа AC-SYN (Y.G2 и общие: `run`, `synth`, `check_derive`, `check_verdict`). ТОЛЬКО ЧТЕНИЕ: sha256 `S_AC_SYN.csv`, `CHECKPOINT.json`, `ALL_TRIALS.csv` и каталога `AC/` до и после (AC-M12).
Пересчёт боевым путём `ac_syn.one` → `al_rule.walk2` над `ac_world.ctx` (№ 182 в): быстрый режим — r = 0, `AC_SLOW=1` — все R повторов (только после записи `S.AC.SYN`).
Остальные проверки (Y.G1, Y.G3, Y.G4, A.G2) — `ac_syn_chk_b.py`. Запуск: `python3 -W ignore -m models_v2.s18.ac_syn --check-pre | --check | --check-freeze | --check-iso | --check-weak`."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import ast
import hashlib
import inspect
import math
import os

import numpy as np
import pandas as pd

from models_v2.s18 import ac_syn as S
from models_v2.s18 import ac_syn_der as D
from models_v2.s18 import ac_tune as AT
from models_v2.s18 import ac_world as AC
from models_v2.s18 import al_syn as AS

ROOT = S.ROOT
WATCH = [S.CSV, S.CKPT, ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"]
AC_DIR = ROOT / "data/regen/harj_struct/AC"
GD = {(s, lv): 0.01 * (i + 1) * (1 + (lv == "A")) for i, s in enumerate(("mem", "int", "rob", "weak")) for lv in ("A", "B")}


def _hashes() -> dict:
    h = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in WATCH if p.exists()}
    h.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(AC_DIR.rglob("*")) if p.is_file()} if AC_DIR.exists() else {})
    return h


def run(fn, name: str) -> int:
    before = _hashes()
    bad = fn()
    ok = _hashes() == before
    print("CSV, CHECKPOINT, ALL_TRIALS и AC/ до и после равны: %s" % ok)
    bad = bad + ([] if ok else ["выходы изменились (sha256 до ≠ после)"])
    for b in bad:
        print("ОШИБКА:", b)
    print("%s: %s" % (name, "ok" if not bad else "FAIL"))
    return 1 if bad else 0


def synth(R: int, b_mem: float = 0.3, b_int: float = 0.2, a_share: float = 0.0, q: float = 1.0) -> dict:
    """Построенные числа повторов: e(AM) = 0, e(AMT, new) = ḡ·(b + малая вариация), на А — ḡ_A·a_share; AMP на Б S-mem′ — половина AMT; S-weak′ 0,5, S-rob′ 0,2."""
    F = {}
    for s in S.SCENS:
        for r in range(R):
            f = {"tf.B.AM": 0.5, "chg.B.AM": 0.5, "gam_c.B.AM": 0.5, "gam_p.B.AM": 0.5, "lam_0.1.B.AM": 0.5}
            for lv, kinds in S.LV[s].items():
                for k in kinds:
                    for p in S.PROCS:
                        f.update({"%s.%s.%s.%s" % (m, lv, k, p): (q if m.startswith("q") else 0.0) for m in ("e", "efr", "q", "qfr")})
                b = {"mem": b_mem, "int": b_int, "rob": 0.2, "weak": 0.5}.get(s, 0.0) * (1 + 0.1 * (r % 3 - 1))
                if (s, lv) in GD:
                    for m in ("e", "efr"):
                        f["%s.%s.AMT.new" % (m, lv)] = GD[(s, lv)] * (b if lv == "B" else a_share)
                if s == "mem" and lv == "B":
                    f["e.B.AMP.new"] = 0.5 * f["e.B.AMT.new"]
            F[(s, r)] = f
    return F


def _adm(rows: list) -> dict:
    return {k: v for k, v, _ in rows if k.startswith(("Y.pass_", "Y.admitted"))}


def weak_status_bad(rows: list) -> list:
    return ["%s: статус %r вместо «диагностика (Ж-272)»" % (k, s) for k, _, s in rows if k.startswith("Y.weak.") and s != D.WEAK]


def check_derive() -> list:
    bad, R = [], 9
    rows = S.derive(synth(R), R, GD)
    der = {k: v for k, v, _ in rows}
    if abs(der["Y.mem.B.new.share_e.mean"] - 0.3) > 1e-9 or abs(der["Y.int.B.new.share_e.mean"] - 0.2) > 1e-9 or abs(der["Y.mem.B.old.share_e.mean"]) > 1e-12 or not der["Y.mem.B.new.share_e.sd"] > 0:
        bad.append("derive на построенных долях: share mem/int/old или sd (знаменатель по повтору, AC-M24)")
    if abs(der["Y.mem.B.new.d_AM_AMP_e.mean"] - (-0.5 * 0.3 * GD[("mem", "B")])) > 1e-9 or not der["Y.admitted"]:
        bad.append("derive: Δe(AM − AMP) или admitted на построенных долях")
    scr = synth(R)                                              # диагностики не влияют на admitted: S-weak′, S-rob′, уровень А подменены целиком (AC-M26, AC-M4)
    for (s, r), f in scr.items():
        for k in f:
            if (s in ("weak", "rob") and k.startswith(("e.", "efr."))) or ".A." in k:
                f[k] = 7.0 + r
    if _adm(S.derive(scr, R, GD)) != _adm(rows):
        bad.append("admitted зависит от S-weak′, S-rob′ или уровня А (AC-M26, AC-M4)")
    sw = synth(R)                                               # мутант AC-M4: уровни Б и А перепутаны ⇒ admitted обязан измениться
    for s in ("mem", "int"):
        for r in range(R):
            for k in [k for k in sw[(s, r)] if ".B." in k and ".AMP." not in k and k.split(".")[0] in ("e", "efr", "q", "qfr")]:
                sw[(s, r)][k], sw[(s, r)][k.replace(".B.", ".A.")] = sw[(s, r)][k.replace(".B.", ".A.")], sw[(s, r)][k]
    if _adm(S.derive(sw, R, GD)) == _adm(rows):
        bad.append("мутант AC-M4 (Б и А перепутаны) не меняет admitted")
    bad += weak_status_bad(rows) + (["нет строк Y.weak.*"] if not any(k.startswith("Y.weak.") for k, _, _ in rows) else [])
    bad += ["статус «допуск» у строки не уровня Б: %s" % k for k, _, s in rows if s == D.ADM and not k.startswith(("Y.pass", "Y.admitted")) and ".B." not in k]
    if not weak_status_bad([("Y.weak.B.new.share_e.mean", 0.0, D.ADM)]):
        bad.append("мутант AC-M26 (S-weak′ со статусом «допуск») не пойман")
    return bad


def check_verdict() -> list:
    v = D.AS.verdict
    cases = [((0.10, -1e-9, 0.10, -0.15, -0.15), True), ((0.0999, -1e-9, 0.10, 0.0, 0.0), False), ((0.2, 0.0, 0.2, 0.0, 0.0), False), ((0.2, -1e-3, 0.0999, 0.0, 0.0), False),
             ((0.2, -1e-3, 0.2, -0.1501, 0.0), False), ((0.2, -1e-3, 0.2, 0.0, -0.1501), False)]
    bad = ["verdict %r: %r ≠ %r" % (a, v(*a)["admitted"], w) for a, w in cases if v(*a)["admitted"] != w]
    if (S.SHARE_MIN, S.NULL_MIN) != (0.10, -0.15) or v is not AS.verdict:
        bad.append("пороги ≠ 0,10 / −0,15 % или verdict не из al_syn")
    src = inspect.getsource(D)
    seg = [ast.get_source_segment(src, n) for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "verdict"]
    if len(seg) != 1 or any(x in seg[0] for x in ("weak", "rob", ".A.")):
        bad.append("verdict получает не только строки уровня Б S-mem′, S-int′, S-null′: %s" % seg)
    meas = AC.e_of(np.full(AC.N, 2.0), np.ones(AC.N))
    if abs(meas - (1.0 - math.log(2.0))) > 1e-12 or abs(AC.e_of(np.ones(AC.N), np.ones(AC.N))) > 0 or abs(AC.e_of(np.full(AC.N, 3.0), np.full(AC.N, 2.0)) - meas) < 1e-3:
        bad.append("мера e_o: известный ответ (AC-M5)")
    return bad


def _load() -> tuple:
    df = pd.read_csv(S.CSV, dtype=str)
    return df, [(k, float(v), s) for k, v, s in df.itertuples(index=False) if k.startswith("S.")], S.load()


def _recompute(R: int, csv: dict) -> list:
    """Пересчёт повторов боевым путём (счётчик walk2 — AC-M18); проверочный Z — только после записи `S.AC.SYN`, на чтение."""
    bad, saved = [], list(AC.CALLS)
    AC.set_valid_flag(True)
    try:
        for r in (range(R) if os.environ.get("AC_SLOW") == "1" else (0,)):
            for s in S.SCENS:
                cnt, orig = [0], S.AR.walk2
                S.AR.walk2 = lambda *a, _o=orig, **k: (cnt.__setitem__(0, cnt[0] + 1), _o(*a, **k))[1]
                try:
                    o = S.one((s, r))
                finally:
                    S.AR.walk2 = orig
                want = sum(len(v) for v in S.LV[s].values())
                bad += o["bad"] + (["AC-M18: %s r=%d — walk2 вызван %d раз вместо %d" % (s, r, cnt[0], want)] if cnt[0] != want else [])
                bad += ["%s: CSV %s ≠ пересчёт %r" % (k, csv.get(k), v) for k, v, _ in S.rep_rows(o) if csv.get(k) != repr(float(v))]
                print("пересчёт %s r=%d: %.0f с" % (s, r, o["wall"]), flush=True)
    finally:
        AC.set_valid_flag(False)
        AC.CALLS[:] = saved
    return bad


def check_all() -> list:
    df, rows, cp = _load()
    key, bad = cp[S.KEY], []
    R, csv = int(key["R"]), dict(zip(df["key"], df["value"]))
    if hashlib.sha256(S.CSV.read_bytes()).hexdigest() != key["csv_sha256"] or hashlib.sha256(S.SPEC.read_bytes()).hexdigest() != key["spec_sha256"] or list(key["seeds"]) != list(S.SEED) or R != cp[S.TUNE_KEY]["R"]:
        bad.append("sha CSV или спецификации, сиды или R ≠ ключу / S.AC.TUNE.R")
    F, gd = AT.flat_of(rows), S.gd_of(cp)
    if len(F) != len(S.SCENS) * R:
        return bad + ["повторов в CSV %d ≠ %d" % (len(F), len(S.SCENS) * R)]
    der = S.derive(F, R, gd)
    bad += ["%s: CSV %s ≠ пересчёт %r" % (k, csv.get(k), v) for k, v, _ in der if csv.get(k) != repr(float(v))] + weak_status_bad(der)
    d = {k: v for k, v, _ in der}
    vd = AS.verdict(d["Y.mem.B.new.share_e.lo"], d["Y.mem.B.new.d_AM_AMP_e.hi"], d["Y.int.B.new.share_e.lo"], d["Y.null.B.dq_new_AM_AMT_pct"], d["Y.null.B.dq_new_AMP_AMT_pct"])
    if (key["a"]["passed"], key["a1"]["passed"], key["v"]["passed"], key["admitted"]) != (vd["a"], vd["ap"], vd["v"], vd["admitted"]) or bool(d["Y.admitted"]) != vd["admitted"]:
        bad.append("ключ: части допуска или admitted ≠ выведенному кодом из строк уровня Б")
    if key["g_full"] != {s: gd[(s, "B")] for s in key["g_full"]} or key["g_A"] != {s: gd[(s, "A")] for s in key["g_A"]}:
        bad.append("ключ: ḡ_full / ḡ_A ≠ S.AC.OR (AC-M14, AC-M24)")
    bad += check_derive() + check_verdict() + _recompute(R, csv)
    if "pick_R" in inspect.getsource(S) or "TUNE_KEY" not in inspect.getsource(S.write) + inspect.getsource(S.pre_in):
        bad.append("AC-M7: R выбирается в ac_syn или не берётся из S.AC.TUNE")
    return bad
