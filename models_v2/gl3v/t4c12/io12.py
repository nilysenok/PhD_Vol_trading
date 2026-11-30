"""Р7-C12, K12-4: запись ряда единицы `T4C12H{h}.unit_h{h}_O.pkl` (новый файл, перезапись отказана) и проверка записанного (`--check`, только чтение). По образцу `t4c10/io10.py`.

Запись — `os.link` из временного файла (существующий не затирается); повтор с тем же digest — «уже записан», иным — FileExistsError. digest — sha256 по ключу, рядам, столбцам входа, именам точной и простой версий, снимкам годов, к2, флагам.
`check` (ничего не пишет): digest; F = ряд точной версии; все ряды пересчитаны из столбцов входа тем же путём (`ser12`; L-BFGS и LightGBM детерминированы на той же арифметике, допуск 1e-10 на ln F); решение (точная, простая, принятие)
пересчитано из рядов правилами карточки (`calc12`); к2 — 19 перестановок seed 1…19, p пересчитан; реестр: пара зарегистрирована, результат записан и равен D1 ряда."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c10 import walk10 as W10
from models_v2.gl3v.t4c12 import calc12 as CA, ladder12 as LD, ser12 as SE
from models_v2.gl3v.t4c9 import perm9 as P9

OUT = reestr.ROOT / "data/regen/gl3v/T4"
TOL = 1e-10


def unit_path(h: int, out: Path = OUT) -> Path:
    return Path(out) / f"T4C12H{h}.unit_h{h}_O.pkl"


def digest(u: dict) -> str:
    m = hashlib.sha256()
    m.update(u["key"].to_csv(index=False).encode())
    for grp in ("series", "col"):
        for k in sorted(u[grp]):
            m.update(f"{grp}:{k}".encode() + np.ascontiguousarray(u[grp][k], dtype=float).tobytes())
    m.update(f"F:{u['f_name']}:{u['exact']}:{u['simple']}:{u['accepted']}".encode() + json.dumps(u["flags"], sort_keys=True).encode())
    for k in sorted(u["snaps"]):
        m.update(f"snaps:{k}".encode() + u["snaps"][k].to_json().encode())
    m.update(json.dumps(u["c2"], sort_keys=True, default=float).encode())
    m.update(json.dumps({k: v for k, v in u["simp"].items()}, sort_keys=True, default=float).encode())
    return m.hexdigest()


def write_unit(path: Path, u: dict) -> str:
    dg = digest(u)
    path = Path(path)
    if path.exists():
        with open(path, "rb") as f:
            old = pickle.load(f)
        if old["digest"] == dg:
            return "уже записан, содержимое то же"
        raise FileExistsError(f"{path.name} уже есть с иным содержимым: перезапись отказана")
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump({"u": u, "digest": dg}, f)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()
    return "записан"


def record_all(u: dict, h: int, path: Path = reestr.REESTR) -> int:
    """D1 dev посчитанных пар — в реестр (`reestr.record`; результат уже есть — отказ реестра). -> число записанных."""
    n = 0
    for i, v in CA.record_values(u).items():
        reestr.record(LD.pid(h, i), float(v), path, h=h)
        n += 1
    return n


def load(h: int, out: Path = OUT) -> dict:
    with open(unit_path(h, out), "rb") as f:
        o = pickle.load(f)
    if digest(o["u"]) != o["digest"]:
        raise ValueError(f"h{h}: digest единицы не сходится с содержимым")
    return o["u"]


# ---------- check: только чтение ----------
def frame_of(u: dict) -> dict:
    """Кадр для пересчёта из столбцов входа, записанных в единице."""
    k, c, ns = u["key"], u["col"], (lambda s: s.to_numpy("datetime64[ns]"))
    fr =dict(h=u["h"], key=k, tk=pd.factorize(k["ticker"], sort=True)[0], d=ns(pd.to_datetime(k["date"])), tp=ns(pd.to_datetime(k["tp"])), y=k["y"].to_numpy(float), n_in=u["n_in"], **c)
    if u["h"] == 1:
        fr["cols"] = u["cols"]
    return fr


def decide_again(u: dict) -> tuple:
    """(точная, простая, принятие) из рядов и строк (42) единицы по правилам карточки."""
    h, ser, s, m = u["h"], u["series"], u["simp"], {k: v["m17"] for k, v in u["scores"].items()}
    if h == 1:
        acc = u["rows"]["HGT"]["pass"]
        ex, st = ("HGT", "HGTMb") if acc else ("B0", "HGMb")
        return ex, (st if s[st]["pass"] else ex), acc
    if h == 5:
        return ("F5s" if s["F5s"]["pass"] and m["F5s"] < m["B0"] else "B0"), ("F5s" if s["F5s"]["pass"] else "B0"), s["F5s"]["pass"]
    ex = "HS22s" if s["HS22s"]["pass"] and m["HS22s"] < m["B0"] else "B0"
    return ex, ("HS22ss" if (u["flags"]["f5s_pass"] and s["HS22ss"]["pass"]) else ("HS22s" if s["HS22s"]["pass"] else "B0")), s["HS22s"]["pass"]


def check_unit(u: dict, h: int) -> list:
    bad, ser = [], u["series"]
    if not np.array_equal(np.asarray(ser["F"], float).view(np.int64), np.asarray(ser[u["exact"]], float).view(np.int64)) or u["f_name"] != u["exact"]:
        bad.append(f"F ≠ ряду точной версии {u['exact']}")
    fr = frame_of(u)
    new = SE.h1_series(fr)[0] if h == 1 else (SE.h5_series(fr) if h == 5 else SE.h22_series(fr))
    for nm, v in new.items():
        if v is None or nm not in ser:
            continue
        dv = float(np.nanmax(np.abs(np.asarray(v, float) - np.asarray(ser[nm], float)))) if len(v) else 0.0
        if not dv <= TOL or np.isnan(np.asarray(v, float)).sum() != np.isnan(np.asarray(ser[nm], float)).sum():
            bad.append(f"{nm}: пересчёт из входа отличается на {dv:.2e}")
    if decide_again(u) != (u["exact"], u["simple"], u["accepted"]):
        bad.append(f"решение (точная, простая, принятие) не сходится с рядами: {decide_again(u)} против {(u['exact'], u['simple'], u['accepted'])}")
    if u["emb"] != 0.0 and h == 1:
        bad.append(f"вложение 1: |Δ| {u['emb']:.2e} ≠ 0")
    for nm, t in u["snaps"].items():
        for _, r in t.iterrows():
            if r["active"] and r["n_dates"] < W10.MIN_DATES or (not r["active"] and r["point"] != 0):
                bad.append(f"{nm}: год {r['year']}: активность не согласована с пулом")
    c2 = u["c2"]
    if (c2 is None) != (h != 1):
        bad.append("к2: нет у h1 или есть у h5, h22")
    if c2 is not None:
        n = int(sum(x <= u["scores"]["HGT"]["m17"] for x in c2["m17_perm"]))
        if len(c2["m17_perm"]) != LD.N_PERM or c2["seeds"] != list(range(1, LD.N_PERM + 1)) or c2["block"] != P9.BLOCK or abs(c2["p"] - (1 + n) / (LD.N_PERM + 1)) > 1e-15:
            bad.append(f"к2: не {LD.N_PERM} перестановок seed 1…{LD.N_PERM} блоками по {P9.BLOCK} или p не пересчитался")
    return bad


def check_registry(u: dict, h: int, path: Path = reestr.REESTR) -> list:
    rows = reestr.read(path)
    reg = {r["id"] for r in rows if r["kind"] == "reg" and r["h"] == str(h)}
    res = {r["id"]: r for r in rows if r["kind"] == "res" and r["h"] == str(h)}
    bad = []
    for i, v in CA.record_values(u).items():
        pid = LD.pid(h, i)
        if pid not in reg:
            bad.append(f"{pid}: не зарегистрирована")
        elif pid not in res:
            bad.append(f"{pid}: результат не записан")
        elif res[pid]["qlike_dev"] != repr(float(v)):
            bad.append(f"{pid}: результат реестра {res[pid]['qlike_dev']} ≠ D1 ряда {float(v)!r}")
    return bad


def check_file(h: int, out: Path = OUT, path: Path = reestr.REESTR) -> list:
    p = unit_path(h, out)
    if not p.exists():
        return [f"нет {p.name}"]
    try:
        u = load(h, out)
    except ValueError as e:
        return [str(e)]
    return check_unit(u, h) + check_registry(u, h, path)
