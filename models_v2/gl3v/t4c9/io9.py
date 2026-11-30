"""Р7-K9, K9-4: запись ряда единицы `T4C9H{h}.unit_h{h}_O.pkl` (новый файл, перезапись отказана) и проверка записанного (`--check`, только чтение).

Запись — `os.link` из временного файла (существующий файл не затирается); повтор с тем же digest — «уже записан», иным — FileExistsError. digest — sha256 по ключу, рядам, столбцам входа, имени F, снимкам месяцев F5cs и к2.
`check` (ничего не пишет): digest; F = ряд принятой ступени; ступени без параметров (HG1, HG1p, F5c, F5cp, F5cL, A1, A2, HS22, HS22p, HS22L) пересчитаны из столбцов входа и совпали побитно;
F5cs, F5csp пересчитаны процедурой R заново (L-BFGS-B детерминирован на той же арифметике; допуск 1e-10 на ln F) и по снимкам месяцев: активный месяц — δ в [−0,2; 0,3]; к2 — 99 или 19 перестановок seed 1…N, блок 22,
p пересчитан; реестр: пара зарегистрирована, результат записан и равен D1 ряда."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c9 import calc9 as CA, ladder9 as LD, perm9 as PM, procr9 as PR, stupeni as ST

OUT = reestr.ROOT / "data/regen/gl3v/T4"
TOL_R = 1e-10


def unit_path(h: int, out: Path = OUT) -> Path:
    return Path(out) / f"T4C9H{h}.unit_h{h}_O.pkl"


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


def record_all(u: dict, h: int, path: Path = reestr.REESTR) -> int:
    """D1 dev посчитанных пар — в реестр (`reestr.record`; результат уже есть — отказ реестра). -> число записанных."""
    n = 0
    for i, v in CA.record_values(u).items():
        if i in LD.IDS[h]:
            reestr.record(LD.pid(h, i), float(v), path, h=h)
            n += 1
    return n


# ---------- check: только чтение ----------
def frame_of(u: dict) -> dict:
    k, c = u["key"], u["col"]
    ns = lambda s: s.to_numpy("datetime64[ns]")  # noqa: E731
    fr = dict(h=u["h"], key=k, tk=pd.factorize(k["ticker"], sort=True)[0], d=ns(pd.to_datetime(k["date"])), tp=ns(pd.to_datetime(k["tp"])), y=k["y"].to_numpy(float), n_in=u["n_in"],
              b0=c["b0"], c1k=u["series"]["C1k"])
    for x in ("hh", "p1", "p5"):
        if x in c:
            fr[x] = c[x]
    if "cls" in c:
        fr["cls"] = c["cls"].astype(int)
    return fr


def _bits(a) -> np.ndarray:
    return np.asarray(a, float).view(np.int64)


def check_unit(u: dict, h: int) -> list:
    bad, ser = [], u["series"]
    if not np.array_equal(_bits(ser["F"]), _bits(ser[u["f_name"]])):
        bad.append(f"F ≠ ряду {u['f_name']}")
    fr = frame_of(u)
    for nm, v in ST.ladder_series(fr).items():
        if not np.array_equal(_bits(v), _bits(ser[nm])):
            bad.append(f"{nm}: пересчёт из входа не совпал с записанным побитно")
    if "F5cs" in ser:
        fr = CA.with_state(fr)
        for nm, fn in (("F5cs", PR.f5cs), ("F5csp", PR.f5csp)):
            lnf, _ = fn(fr)
            dv = float(np.abs(lnf - ser[nm]).max())
            if not dv <= TOL_R:
                bad.append(f"{nm}: пересчёт процедурой R отличается на {dv:.2e}")
            for _, r in u["snaps"][nm].iterrows():
                if r["active"] and not all(PR.BOX[0] - 1e-12 <= r[c] <= PR.BOX[1] + 1e-12 for c in ("d0", "d1", "d2")):
                    bad.append(f"{nm}: месяц {r['D']}: δ вне [−0,2; 0,3]")
                if not r["active"] and (r["d0"] != 0 or r["d1"] != 0 or r["d2"] != 0):
                    bad.append(f"{nm}: месяц {r['D']}: неактивный, но δ ≠ 0")
    c2 = u["c2"]
    if (c2 is None) != (u["f_name"] == "B0"):
        bad.append("к2: есть при F ≡ B0 или нет при F ≠ B0")
    if c2 is not None:
        n_exp = PM.N_PERM["R"] if u["f_name"] == "F5cs" else PM.N_PERM["plain"]
        n = int(sum(x <= u["f_score"]["m17"] for x in c2["m17_perm"]))
        if len(c2["m17_perm"]) != n_exp or c2["seeds"] != list(range(1, n_exp + 1)) or c2["block"] != PM.BLOCK or abs(c2["p"] - (1 + n) / (n_exp + 1)) > 1e-15:
            bad.append(f"к2: не {n_exp} перестановок seed 1…{n_exp} блоками по {PM.BLOCK} или p не пересчитался")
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
    with open(p, "rb") as f:
        obj = pickle.load(f)
    u = obj["u"]
    if digest(u) != obj["digest"]:
        return ["digest файла не сходится с содержимым"]
    return check_unit(u, h) + check_registry(u, h, path)
