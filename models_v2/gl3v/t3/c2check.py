"""T3, цикл 2: проверки-гейты G1, G3, G4, G5, G7 (только чтение; `manifest` — единственная запись, отказ перезаписи).

Запуск: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.t3.c2check card | mix | target | dart | registry | manifest
"""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, reestr
from models_v2.gl3v.t3 import c2core, c2dart, core, eng, keys

DOC = c2dart.DOC
MAN = DOC / "C1_FILES_SHA.json"
CARDS = {"T3.C2.CARD": "C2_CARD.md", "T3.C2.CARD.ADD1": "C2_CARD_ADD1.md"}


def card() -> int:
    rows = reestr.read()
    first = min((r["time"] for r in rows if r["id"].startswith("T3c2.") and r["kind"] == "res"), default="9999")
    for i, f in CARDS.items():
        sha = hashlib.sha256((DOC.parent / f).read_bytes()).hexdigest()
        reg = [r for r in rows if r["kind"] == "reg" and r["id"] == i and r["h"] == "22"]
        assert len(reg) == 1 and reg[0]["params_sha"] == sha, f"{i}: sha в реестре ≠ sha файла"
        assert reg[0]["time"] <= first, f"{i}: регистрация позже первого результата"
    regs = [r["time"] for r in rows if r["id"].startswith("T3c2.") and r["kind"] == "reg"]
    assert all(min(r["time"] for r in rows if r["id"] in CARDS) <= t for t in regs), "карточка позже регистрации конфигурации"
    print("card: OK")
    return 0


def mix() -> int:
    d, m = data.load("dev", "diss"), data.load("dev", "mix")
    assert len(d) == len(m) and (d["date"].to_numpy() == m["date"].to_numpy()).all() and (d["ticker"].to_numpy() == m["ticker"].to_numpy()).all()
    for c in ["rv"] + [f"y{h}" for h in data.HORIZONS] + [f"tp{h}" for h in data.HORIZONS]:
        a, b = d[c].to_numpy(), m[c].to_numpy()
        assert ((a == b) | (pd.isna(a) & pd.isna(b))).all(), f"{c}: mix ≠ diss"
    cols = data.feature_names("diss")
    core.assert_no_harj(cols)
    ext = [c for c in cols if c not in data.OWN_FEATURES]
    assert len(cols) == 234 and len(ext) == 211 and all(c in m.columns for c in cols)
    for c in data.OWN_FEATURES:  # собственные признаки — из features_all (совпадают с diss до NaN)
        a, b = d[c].to_numpy(float), m[c].to_numpy(float)
        assert ((a == b) | (np.isnan(a) & np.isnan(b))).all(), f"{c}: собственный признак mix ≠ diss"
    print("mix: OK")
    return 0


class _Fake:
    def __init__(self, v):
        self.v = v

    def predict(self, X, **kw):
        return self.v


def target() -> int:
    y = np.array([0.5, 2.0, 1.0])
    off = np.log(np.array([1.0, 4.0, 0.25]) + core.EPS)
    f = c2core.pred(_Fake(np.log(y + core.EPS) - off), np.zeros((3, 1)), off, np.arange(3))
    assert np.allclose(f, y + core.EPS, rtol=1e-12), "известный ответ: ŷ = ln(y/b) → f = y"
    pr, X, yy, o, valid, _ = c2core.matrix2(22, "mix_med", "rel")
    bad = ~valid
    assert bad.sum() == 17 and set(pr.loc[bad, "date"].dt.year) == {2014}, "нефинитный rv_m: ожидаются 17 строк 2014"
    assert np.allclose(yy[valid] + o[valid], np.log(pr.loc[valid, "y"].to_numpy(float) + core.EPS)) and np.allclose(o[valid], np.log(pr.loc[valid, "rvm_raw"] + core.EPS))
    _, _, _, _, v2, _ = c2core.matrix2(22, "mix_med", "ln")
    assert v2.all()
    print("target: OK")
    return 0


def dart() -> int:
    ns = [10, 20, 30]
    rows = []
    for st in range(2017, 2022):
        for n, bias in zip(ns, (1.6, 1.0, 1.3)):  # n = 20 лучший во всех шагах
            tp = pd.date_range(f"{st}-01-03", periods=6, freq="W") + pd.Timedelta(days=(0 if st < 2021 else 400))
            rows.append(pd.DataFrame({"date": tp, "ticker": "A", "tp": tp, "rv": 1.0, "f": bias, "step": st, "n": n, "cpu_s": 0.0}))
    g = pd.concat(rows, ignore_index=True)
    assert c2dart.select_n(g, 2017, ns) == 30 and c2dart.select_n(g, 2019, ns) == 20
    fut = g.copy()
    fut.loc[(fut["step"] >= 2019) | (fut["tp"] > pd.Timestamp(2018, 12, 31)), "f"] = 7.0  # будущее портим
    assert c2dart.select_n(fut, 2019, ns) == 20, "PIT: будущие пары меняют выбор"
    tie = g.assign(f=1.2)
    assert c2dart.select_n(tie, 2019, ns) == 10, "tie → меньшее n"
    pr, X, y, off, valid, _ = c2core.matrix2(22, "mix_med", "ln")
    for Y in range(2017, 2022):
        _, _, test, ref = eng.make_split(pr, Y, {**eng.mk(feat="mix_med", boost="dart", split="P", esy=1), "split": "P"})
        assert pr.loc[ref, "tp"].max() <= pd.Timestamp(Y - 1, 12, 31) and set(test).isdisjoint(ref)
    assert c2dart.grid_n(22) == [368, 736, 1471]
    print("dart: OK")
    return 0


def manifest() -> int:
    keys.refuse_overwrite(MAN)
    files = sorted(p for p in eng.OUT.glob("T3*") if not p.name.startswith("T3c2."))
    MAN.write_text(json.dumps({p.name: keys.file_sha(p) for p in files}, indent=0))
    print("manifest:", len(files), "файлов")
    return 0


def registry() -> int:
    rows = reestr.read()
    mine = [r for r in rows if r["id"].startswith("T3c2.")]
    for r in (x for x in mine if x["kind"] == "res"):
        reg = [x for x in mine if x["kind"] == "reg" and x["id"] == r["id"] and x["h"] == r["h"]]
        assert len(reg) == 1 and reg[0]["time"] <= r["time"], f"{r['id']} h={r['h']}: нет более раннего reg"
    done = {(r["id"], r["h"]) for r in mine if r["kind"] == "res"}
    orphans = [(r["id"], r["h"]) for r in mine if r["kind"] == "reg" and (r["id"], r["h"]) not in done]
    old = json.loads(MAN.read_text())
    changed = [n for n, s in old.items() if keys.file_sha(eng.OUT / n) != s]
    assert not changed, f"ряды цикла 1 изменены: {changed[:3]}"
    print(f"registry: OK; orphans {len(orphans)} {orphans}; c1 files unchanged ({len(old)})")
    return 0


def report() -> int:
    """G12: C2_DEV.md == пересборка из рядов и реестра (c2report); ничего не пишет."""
    from models_v2.gl3v.t3 import c2report
    same = c2report.MD.exists() and c2report.MD.read_text() == c2report.build()
    print("report: OK" if same else "report: РАСХОЖДЕНИЕ")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit({"card": card, "mix": mix, "target": target, "dart": dart, "registry": registry, "manifest": manifest, "report": report}[sys.argv[1]]())
