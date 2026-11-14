"""Проверки листа AC-TUNE (N.G1). ТОЛЬКО ЧТЕНИЕ: sha256 `S_AC_TUNE.csv`, `CHECKPOINT.json`, `ALL_TRIALS.csv` и каталога `AC/` до и после (AC-M12).
Пересчёт боевым путём `ac_tune.one` → `al_rule.walk2` (№ 182 в): быстрый режим — r = 0, `AC_SLOW=1` — все 16 повторов.
Запуск: `python3 -W ignore -m models_v2.s18.ac_tune --check`."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import hashlib
import inspect
import json
import math
import os

import numpy as np
import pandas as pd

from models_v2.s18 import ac_tune as T

ROOT = T.ROOT
CKPT = ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
WATCH = [T.CSV, CKPT, ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"]
AC_DIR = ROOT / "data/regen/harj_struct/AC"


def _hashes() -> dict:
    h = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in WATCH if p.exists()}
    h.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(AC_DIR.rglob("*")) if p.is_file()})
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


def _mut_rules() -> dict:
    return {"z=1,96": lambda sd: T.pick_R(sd, z=1.96), "порог 0,1": lambda sd: T.pick_R(sd, thr=0.1), "порог 0,05": lambda sd: T.pick_R(sd, thr=0.05),
            "R по прохождению (всегда 16)": lambda sd: (16, False), "R всегда 96": lambda sd: (96, False), "√R без корня": lambda sd: T.pick_R(sd * 1.0 / math.sqrt(2.0))}


def check_rules(F: dict, gd: dict, key: dict, csv: dict) -> list:
    bad = []
    for k, v, _ in T.derive(F, gd):
        if csv[k] != v:
            bad.append("%s: CSV %r ≠ пересчёт %r" % (k, csv[k], v))
    if (key["sd_hat"], key["R"], key["flag_high_spread"]) != (csv["N3.sd_hat"], int(csv["N3.R"]), bool(csv["N3.flag_high_spread"])) or key["rule"] != dict(z=1.645, thr=0.075, grid=[16, 32, 64, 96], ddof=1):
        bad.append("ключ: ŝd, R, флаг или правило ≠ CSV / объявленному (Н.3)")
    if key["sd_hat"] != max(csv["N3.sd_mem"], csv["N3.sd_int"]) or T.pick_R(key["sd_hat"])[0] != key["R"]:
        bad.append("ŝd ≠ max по S-mem′, S-int′ или R ≠ pick_R(ŝd)")
    sds = (0.18, 0.19, 0.26, 0.37, 0.5)
    if [T.pick_R(s) for s in sds] != [(16, False), (32, False), (64, False), (96, False), (96, True)]:
        bad.append("pick_R: известный ответ")
    bad += ["мутант Н.3 «%s» не пойман (AC-M7, AC-M19)" % n for n, f in _mut_rules().items() if all(f(s) == T.pick_R(s) for s in sds)]
    if '"valid"' in inspect.getsource(T) or "'valid'" in inspect.getsource(T):
        bad.append("ac_tune ссылается на проверочный набор (AC-M7)")
    base = np.arange(T.NREP) - 7.5
    G = {k: dict(v) for k, v in F.items()}
    for (s, r), f in G.items():
        b = {"mem": 0.2, "int": 0.1}.get(s, 0.0) * base[r] / float(np.std(base, ddof=1))
        for lv in T.LEVELS:
            for p in T.PROCS:
                f["e.%s.AM.%s" % (lv, p)] = 0.0
                f["e.%s.AMT.%s" % (lv, p)] = gd.get((s, lv), 0.0) * (0.3 + b if p == "new" else 0.0)
    d = dict((k, x) for k, x, _ in T.derive(G, gd))
    if abs(d["N3.sd_hat"] - 0.2) > 1e-9 or int(d["N3.R"]) != 32:
        bad.append("derive на построенных долях: ŝd %r, R %r (ждали 0,2; 32)" % (d["N3.sd_hat"], d["N3.R"]))
    return bad


def check_all() -> list:
    df = pd.read_csv(T.CSV, dtype=str)
    rows = [(k, float(v), s) for k, v, s in df.itertuples(index=False)]
    cp = json.loads(CKPT.read_text(encoding="utf-8"))
    key, bad, csv = cp[T.KEY], [], {k: v for k, v, _ in rows}
    gd = T.denoms(cp)
    if hashlib.sha256(T.CSV.read_bytes()).hexdigest() != key["csv_sha256"] or hashlib.sha256(T.SPEC.read_bytes()).hexdigest() != key["spec_sha256"]:
        bad.append("sha CSV или спецификации ≠ ключу")
    if not key["n1_ok"] or key["seeds"] != T.SEEDS or key["reps"] != T.NREP or key["g_full"] != {s: gd[(s, "B")] for s in ("mem", "int")}:
        bad.append("ключ: Н.1, сиды, число повторов или ḡ_full ≠ S.AC.OR")
    F = T.flat_of(rows)
    if len(F) != 3 * T.NREP:
        return bad + ["повторов в CSV %d ≠ %d" % (len(F), 3 * T.NREP)]
    bad += check_rules(F, gd, key, csv)
    old = {k: v for k, v in csv.items()}
    for s in T.SCENS:
        for r in (range(T.NREP) if os.environ.get("AC_SLOW") == "1" else (0,)):
            o = T.one((s, r))
            bad += o["bad"] + (["%s r=%d: проверочный набор или реальная RV" % (s, r)] if o["bad_calls"] or o["leaked"] else [])
            bad += ["%s: CSV %s ≠ пересчёт %r" % (k, df.set_index("key")["value"].get(k), v) for k, v, _ in T.rep_rows(o) if df.set_index("key")["value"].get(k) != repr(float(v))]
            print("пересчёт %s r=%d: %.0f с" % (s, r, o["wall"]), flush=True)
    return bad + ([] if old == csv else ["CSV изменён при проверке"])
