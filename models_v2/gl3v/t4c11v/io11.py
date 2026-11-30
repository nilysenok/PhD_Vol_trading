"""Р7-K11V, K11V1-3: запись ряда единицы `T4C11V1H22.unit_h22_O.pkl` (новый файл, перезапись отказана) и проверка записанного (`--check`, только чтение). По образцу `t4c10/io10.py`.

Запись — `os.link` из временного файла (существующий не затирается); повтор с тем же digest — «уже записан», иным — FileExistsError. digest — sha256 по ключу, рядам, столбцам входа, имени F, снимкам годов и к2.
`check_unit` (ничего не пишет): digest; F = ряд принятой ступени; все ряды пересчитаны из столбцов входа тем же путём (`form11.series`; L-BFGS-B детерминирован на той же арифметике, допуск 1e-10 на ln F);
снимки годов: год без пула — ряд ≡ HS22 на строках года; к2 — N перестановок seed 1…N, блок 22, p пересчитан; реестр: пара зарегистрирована, результат записан и равен D1 ряда."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c11v import calc11 as CA, form11 as FO, ladder11 as LD, perm11 as PM

OUT = reestr.ROOT / "data/regen/gl3v/T4"
TOL = 1e-10
UNIT = "T4C11V1H22.unit_h22_O.pkl"


def unit_path(out: Path = OUT) -> Path:
    return Path(out) / UNIT


def digest(u: dict) -> str:
    m = hashlib.sha256()
    m.update(u["key"].to_csv(index=False).encode())
    for grp in ("series", "col"):
        for k in sorted(u[grp]):
            m.update(f"{grp}:{k}".encode() + np.ascontiguousarray(u[grp][k], dtype=float).tobytes())
    m.update(f"F:{u['f_name']}".encode())
    for k in sorted(u["snaps"]):
        m.update(f"snaps:{k}".encode() + u["snaps"][k].to_json().encode())
    m.update(json.dumps(u["c2"], sort_keys=True, default=float).encode())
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


def record_all(u: dict, path: Path = reestr.REESTR) -> int:
    """D1 dev посчитанных пар — в реестр (`reestr.record`; результат уже есть — отказ реестра). -> число записанных."""
    n = 0
    for i, v in CA.record_values(u).items():
        reestr.record(LD.pid(i), float(v), path, h=LD.H)
        n += 1
    return n


# ---------- check: только чтение ----------
def frame_of(u: dict) -> dict:
    k, c = u["key"], u["col"]
    ns = lambda s: s.to_numpy("datetime64[ns]")  # noqa: E731
    fr = dict(h=22, scope="dev", key=k, tk=pd.factorize(k["ticker"], sort=True)[0], d=ns(pd.to_datetime(k["date"])), tp=ns(pd.to_datetime(k["tp"])), y=k["y"].to_numpy(float), n_in=u["n_in"],
              b0=c["b0"], m22=c["m22"], p5=c["p5"], yb=c["yb"], close=CA.days_to_dt(c["close"]))
    fr["l5"] = fr["p5"] - fr["m22"]
    return fr


def check_unit(u: dict) -> list:
    bad, ser = [], u["series"]
    if not np.array_equal(np.asarray(ser["F"], float).view(np.int64), np.asarray(ser[u["f_name"]], float).view(np.int64)):
        bad.append(f"F ≠ ряду {u['f_name']}")
    fr = frame_of(u)
    new, snaps = FO.series(fr)
    for nm, v in new.items():
        dv = float(np.nanmax(np.abs(np.asarray(v, float) - np.asarray(ser[nm], float)))) if len(v) else 0.0
        if not dv <= TOL or np.isnan(np.asarray(v, float)).sum() != np.isnan(np.asarray(ser[nm], float)).sum():
            bad.append(f"{nm}: пересчёт из входа отличается на {dv:.2e}")
    for nm, t in snaps.items():
        old = u["snaps"][nm]
        if not (np.array_equal(t["n_pool"], old["n_pool"]) and np.allclose(t["kappa"], old["kappa"], rtol=0, atol=TOL, equal_nan=True)):
            bad.append(f"{nm}: снимки годов не совпали с пересчётом")
        for _, r in old.iterrows():
            rows = (fr["d"] >= np.datetime64(f"{int(r['year'])}-01-01")) & (fr["d"] < np.datetime64(f"{int(r['year']) + 1}-01-01"))
            if r["n_pool"] == 0 and not np.array_equal(np.asarray(ser[nm], float)[rows], fr["b0"][rows]) and nm == "DN":
                bad.append(f"{nm}: год {int(r['year'])} без пула, но ряд ≠ HS22")
    c2 = u["c2"]
    if (c2 is None) != (u["c2_of"] is None):
        bad.append("к2: признак и имя цепочки не согласованы")
    if c2 is not None:
        n_exp = PM.n_perm(u["c2_of"])
        n = int(sum(x <= u["scores"][u["c2_of"]]["m17"] for x in c2["m17_perm"]))
        if len(c2["m17_perm"]) != n_exp or c2["seeds"] != list(range(1, n_exp + 1)) or c2["block"] != PM.BLOCK or abs(c2["p"] - (1 + n) / (n_exp + 1)) > 1e-15:
            bad.append(f"к2: не {n_exp} перестановок seed 1…{n_exp} блоками по {PM.BLOCK} или p не пересчитался")
    return bad


def check_registry(u: dict, path: Path = reestr.REESTR) -> list:
    rows = reestr.read(path)
    reg = {r["id"] for r in rows if r["kind"] == "reg" and r["h"] == str(LD.H)}
    res = {r["id"]: r for r in rows if r["kind"] == "res" and r["h"] == str(LD.H)}
    bad = []
    for i, v in CA.record_values(u).items():
        pid = LD.pid(i)
        if pid not in reg:
            bad.append(f"{pid}: не зарегистрирована")
        elif pid not in res:
            bad.append(f"{pid}: результат не записан")
        elif res[pid]["qlike_dev"] != repr(float(v)):
            bad.append(f"{pid}: результат реестра {res[pid]['qlike_dev']} ≠ D1 ряда {float(v)!r}")
    return bad


def check_file(out: Path = OUT, path: Path = reestr.REESTR) -> list:
    p = unit_path(out)
    if not p.exists():
        return [f"нет {p.name}"]
    with open(p, "rb") as f:
        obj = pickle.load(f)
    u = obj["u"]
    if digest(u) != obj["digest"]:
        return ["digest файла не сходится с содержимым"]
    return check_unit(u) + check_registry(u, path)
