"""Р8-ABL, лист ABL-5: запись единицы dev `T4ABLH{h}.unit_h{h}_O.pkl` (новый файл, перезапись отказана) и проверка записанного (`--check`, только чтение). По образцу `t4c12/io12.py`.

Запись — `os.link` из временного файла; повтор с тем же digest — «уже записан», иным — FileExistsError. digest — sha256 по ключу, рядам, строкам решений, дублям, составу JOINT, снимкам годов (времена счёта в digest не входят: недетерминированы).
`check` (ничего не пишет): digest; ряды пересчитаны из кадра тем же путём (`vars`) с допуском 1e-10 на ln F; вложения (BASE, T0, L0); класс по dev пересчитан из записанных показателей (`judge.decide`);
состав JOINT пересчитан из классов F_*; реестр: пара зарегистрирована, результат записан и равен D1 ряда."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4abl import calc as CA, judge as J, ladder as LD, vars as V
from models_v2.gl3v.t4c12 import io12 as IO12

OUT = reestr.ROOT / "data/regen/gl3v/T4"
TOL = 1e-10


def unit_path(h: int, out: Path = OUT) -> Path:
    return Path(out) / f"T4ABLH{h}.unit_h{h}_O.pkl"


def digest(u: dict) -> str:
    m = hashlib.sha256()
    m.update(u["key"].to_csv(index=False).encode())
    for k in sorted(u["series"]):
        m.update(f"series:{k}".encode() + np.ascontiguousarray(u["series"][k], dtype=float).tobytes())
    m.update(json.dumps({"rows": u["rows"], "dups": u["dups"], "xcorr": u["xcorr"], "joint": u["joint"], "scores": u["scores"], "emb": u["emb"]}, sort_keys=True, default=float).encode())
    for k in sorted(u["snaps"]):
        m.update(f"snaps:{k}".encode() + u["snaps"][k].to_json().encode())
    return m.hexdigest()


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
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()
    return "записан"


def load(h: int, out: Path = OUT) -> dict:
    with open(unit_path(h, out), "rb") as f:
        o = pickle.load(f)
    if digest(o["u"]) != o["digest"]:
        raise ValueError(f"h{h}: digest единицы не сходится с содержимым")
    return o["u"]


def record_all(u: dict, h: int, path: Path = reestr.REESTR) -> int:
    n = 0
    for i, v in CA.record_values(u).items():
        reestr.record(LD.pid(h, i), float(v), path, h=h)
        n += 1
    return n


def check_unit(u: dict, h: int, fr: dict | None = None, out: Path = IO12.OUT) -> list:
    from models_v2.gl3v.t4abl import frames as FR  # noqa: PLC0415

    bad, fr = [], (FR.frame(h, "dev") if fr is None else fr)
    ser = u["series"]
    for vid in [i for i in LD.ids(h)]:
        if vid not in ser:
            bad.append(f"{vid}: нет ряда")
            continue
        new, _ = V.variant(fr, h, vid, tuple(u["joint"]) if vid == "JOINT" else ())
        dv = float(np.max(np.abs(np.asarray(new, float) - np.asarray(ser[vid], float))))
        if not dv <= TOL:
            bad.append(f"{vid}: пересчёт из кадра отличается на {dv:.2e}")
    try:
        CA.check_embedding(h, ser, out)
    except CA.SpecMismatch as e:
        bad.append(str(e))
    for vid, r in u["rows"].items():
        again = J.decide(bool(r["simp"]["pass"]), bool(r["rob"]["ok"]), bool(r["fewer"]))
        if again != r["dev_class"]:
            bad.append(f"{vid}: класс {r['dev_class']} ≠ пересчитанному {again}")
    if h == 1:
        want = [c for c in LD.HG_COLS if u["rows"]["F_" + c]["dev_class"] == J.CAND]
        if want != u["joint"]:
            bad.append(f"JOINT: состав {u['joint']} ≠ признакам класса «кандидат» {want}")
    return bad


def check_registry(u: dict, h: int, path: Path = reestr.REESTR) -> list:
    rows = reestr.read(path)
    reg = {r["id"] for r in rows if r["kind"] == "reg" and r["h"] == str(h)}
    res = {r["id"]: r for r in rows if r["kind"] == "res" and r["h"] == str(h)}
    bad = []
    for i, v in CA.record_values(u).items():
        p = LD.pid(h, i)
        if p not in reg:
            bad.append(f"{p}: не зарегистрирована")
        elif p not in res:
            bad.append(f"{p}: результат не записан")
        elif res[p]["qlike_dev"] != repr(float(v)):
            bad.append(f"{p}: результат реестра {res[p]['qlike_dev']} ≠ D1 ряда {float(v)!r}")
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
