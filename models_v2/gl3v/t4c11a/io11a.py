"""Р7-K11A, K11A-3: запись ряда единицы `T4C11AH1.unit_h1_O.pkl` и файлов к2 `T4C11AH1.C2k.<цепь>_h1.json` (новые файлы, перезапись отказана) и проверка записанного (`--check`, только чтение).

Запись — `os.link` из временного файла (существующий не затирается); повтор с тем же digest — «уже записан», иным — FileExistsError. digest — sha256 по ключу, рядам, столбцам входа, имени F, снимкам годов.
`check` (ничего не пишет): digest; F = ряд принятой ступени; все ряды пересчитаны из столбцов входа тем же путём (`ser11a`; L-BFGS-B и LightGBM детерминированы на той же арифметике, допуск 1e-10 на ln F);
снимки годов: активный год — число дат пула ≥ `walk10.MIN_DATES`, не активный — точка 0; файлы к2: seed 1…19, блок 22, p пересчитан по М17 ступени; реестр: пара зарегистрирована, результат записан и равен D1 ряда."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c10 import perm10 as PM, walk10 as WK
from models_v2.gl3v.t4c11a import calc11a as CA, ladder11a as LD, ser11a as SE

OUT = reestr.ROOT / "data/regen/gl3v/T4"
TOL = 1e-10


def unit_path(out: Path = OUT) -> Path:
    return Path(out) / "T4C11AH1.unit_h1_O.pkl"


def c2_path(chain: str, out: Path = OUT) -> Path:
    return Path(out) / f"T4C11AH1.C2k.{chain}_h1.json"


def digest(u: dict) -> str:
    m = hashlib.sha256()
    m.update(u["key"].to_csv(index=False).encode())
    for grp in ("series", "col"):
        for k in sorted(u[grp]):
            m.update(f"{grp}:{k}".encode() + np.ascontiguousarray(u[grp][k], dtype=float).tobytes())
    m.update(f"F:{u['f_name']}".encode())
    for k in sorted(u["snaps"]):
        m.update(f"snaps:{k}".encode() + u["snaps"][k].to_json().encode())
    return m.hexdigest()


def _link(tmp: Path, path: Path) -> str:
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()
    return "записан"


def write_unit(path: Path, u: dict) -> str:
    dg, path = digest(u), Path(path)
    if path.exists():
        with open(path, "rb") as f:
            old = pickle.load(f)
        if old["digest"] == dg:
            return "уже записан, содержимое то же"
        raise FileExistsError(f"{path.name} уже есть с иным содержимым: перезапись отказана")
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump({"u": u, "digest": dg}, f)
    return _link(tmp, path)


def write_c2(path: Path, c2: dict) -> str:
    s, path = json.dumps(c2, sort_keys=True, default=float, ensure_ascii=False), Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") == s:
            return "уже записан, содержимое то же"
        raise FileExistsError(f"{path.name} уже есть с иным содержимым: перезапись отказана")
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(s, encoding="utf-8")
    return _link(tmp, path)


def load_unit(out: Path = OUT) -> dict:
    with open(unit_path(out), "rb") as f:
        o = pickle.load(f)
    if digest(o["u"]) != o["digest"]:
        raise ValueError("digest единицы не сходится с содержимым")
    return o["u"]


def read_c2(chain: str, out: Path = OUT) -> dict:
    return json.loads(c2_path(chain, out).read_text(encoding="utf-8"))


def record_all(u: dict, path: Path = reestr.REESTR) -> int:
    """D1 dev посчитанных пар — в реестр (`reestr.record`; результат уже есть — отказ реестра). -> число записанных."""
    n = 0
    for i, v in CA.record_values(u).items():
        reestr.record(LD.pid(i), float(v), path, h=1)
        n += 1
    return n


# ---------- check: только чтение ----------
def frame_of(u: dict) -> dict:
    k, c = u["key"], u["col"]
    ns = lambda s: s.to_numpy("datetime64[ns]")  # noqa: E731
    return dict(h=1, key=k, tk=pd.factorize(k["ticker"], sort=True)[0], d=ns(pd.to_datetime(k["date"])), tp=ns(pd.to_datetime(k["tp"])), y=k["y"].to_numpy(float), n_in=u["n_in"], hh=c["hh"], b0c8=c["b0c8"],
                lin=c["lin"], hg=c["hg"], lk=c["lk"], X=c["X"], cols=u["cols"], c1k=u["series"]["C1k"])


def check_unit(u: dict) -> list:
    bad, ser = [], u["series"]
    if not np.array_equal(np.asarray(ser["F"], float).view(np.int64), np.asarray(ser[u["f_name"]], float).view(np.int64)):
        bad.append(f"F ≠ ряду {u['f_name']}")
    new = SE.h1_series(frame_of(u))[0]
    for nm, v in new.items():
        a, b = np.asarray(v, float), np.asarray(ser[nm], float)
        dv = float(np.nanmax(np.abs(a - b))) if len(a) else 0.0
        if not dv <= TOL or np.isnan(a).sum() != np.isnan(b).sum():
            bad.append(f"{nm}: пересчёт из входа отличается на {dv:.2e}")
    for nm, t in u["snaps"].items():
        for _, r in t.iterrows():
            if r["active"] and r["n_dates"] < WK.MIN_DATES or (not r["active"] and r["point"] != 0):
                bad.append(f"{nm}: год {r['year']}: активность не согласована с пулом")
    return bad


def check_c2(u: dict, out: Path = OUT) -> list:
    bad = []
    for ch in LD.CHAINS:
        if not c2_path(ch, out).exists():
            continue
        c2 = read_c2(ch, out)
        f = u["scores"][ch]["m17"]
        n = int(sum(x <= f for x in c2["m17_perm"]))
        if len(c2["m17_perm"]) != LD.N_PERM or c2["seeds"] != list(range(1, LD.N_PERM + 1)) or c2["block"] != PM.BLOCK or c2["chain"] != ch or abs(c2["p"] - (1 + n) / (LD.N_PERM + 1)) > 1e-15:
            bad.append(f"к2 {ch}: не {LD.N_PERM} перестановок seed 1…{LD.N_PERM} блоками по {PM.BLOCK} или p не пересчитался по М17 ступени")
    return bad


def check_registry(u: dict, path: Path = reestr.REESTR) -> list:
    rows = reestr.read(path)
    reg = {r["id"] for r in rows if r["kind"] == "reg" and r["h"] == "1"}
    res = {r["id"]: r for r in rows if r["kind"] == "res" and r["h"] == "1"}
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
    return check_unit(u) + check_c2(u, out) + check_registry(u, path)
