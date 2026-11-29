"""Р6-K8D, K8-4: запись ряда единицы `T4C8H{h}.unit_h{h}_O.pkl` (новый файл, перезапись отказана) и проверка записанного (`--check`, только чтение).

Запись — `os.link` из временного файла: существующий файл не затирается. Повторная запись: то же содержимое (digest) — «уже записан»; иное — FileExistsError.
digest — sha256 по ключу, рядам, ядрам, столбцам входа, имени F, снимкам RFit и к2. Единица хранит `col` (ln-ряды входа) — по ним `check` пересчитывает ступени без параметров.
`check` (ничего не пишет и не создаёт): digest; F = ряд принятой ступени; пулы без параметров (HH½, M22, P5½ и их контроли) пересчитаны из входа побитно; по снимкам `RFit` — в месяце
без точки (θ = 0 или пул < 252 дат) ряд равен ядру побитно, в активном — w ∈ [0, 1] и level_dev ≤ 1e-12 (полный пересчёт применения из снимков невозможен: a_i и границы S в снимке не хранятся, ↺);
к2: 19 перестановок, p пересчитан; реестр: пара зарегистрирована, sha совпали, результат записан и равен D1 ряда."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c8 import ladder as LD, run_calc as RC, run_steps as ST

OUT = reestr.ROOT / "data/regen/gl3v/T4"
POOLS = ("HH½", "HHk½", "HH½p", "P5½", "P5½p", "M22", "M22p")
LEVEL_TOL = 1e-12


def unit_path(h: int, out: Path = OUT) -> Path:
    return Path(out) / f"T4C8H{h}.unit_h{h}_O.pkl"


def digest(u: dict) -> str:
    m = hashlib.sha256()
    m.update(u["key"].to_csv(index=False).encode())
    for grp in ("series", "cores", "col"):
        for k in sorted(u[grp]):
            m.update(f"{grp}:{k}".encode() + np.ascontiguousarray(u[grp][k], dtype=float).tobytes())
    m.update(f"F:{u['f_name']}".encode())
    for k in sorted(u["rfit"]):
        m.update(f"rfit:{k}".encode() + u["rfit"][k].to_json().encode())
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
    for i, v in RC.record_values(u).items():
        if i in LD.IDS[h]:
            reestr.record(LD.pid(h, i), float(v), path, h=h)
            n += 1
    return n


# ---------- check: только чтение ----------
def _ctx_of(u: dict, h: int) -> dict:
    k = u["key"]
    return dict(h=h, tk=pd.factorize(k["ticker"], sort=True)[0], d=k["date"].to_numpy("datetime64[ns]"), tp=k["tp"].to_numpy("datetime64[ns]"), y=k["y"].to_numpy(float))


def _bits(a) -> np.ndarray:
    return np.asarray(a, float).view(np.int64)


def check_snapshots(u: dict, name: str, d: np.ndarray) -> list:
    """Снимки RFit (в ряд) против ряда: месяц без точки — ряд = ядру побитно; активный — w ∈ [0, 1], level_dev ≤ 1e-12."""
    bad, rf, ser, core = [], u["rfit"][name], u["series"][name], u["cores"][name]
    D = pd.to_datetime(rf["D"]).to_numpy("datetime64[ns]")
    ends = list(D[1:]) + [d.max() + np.timedelta64(1, "D")]
    first = d < D[0]
    if first.any() and not np.array_equal(_bits(ser[first]), _bits(core[first])):
        bad.append(f"{name}: строки до первой переоценки не равны ядру")
    for (_, r), a, e in zip(rf.iterrows(), D, ends):
        days = (d >= a) & (d < e)
        point = json.loads(r["point"]) if isinstance(r["point"], str) else r["point"]
        if not r["active"] or point is None:
            if not np.array_equal(_bits(ser[days]), _bits(core[days])):
                bad.append(f"{name}: месяц {str(a)[:10]} без точки, но ряд ≠ ядру")
            continue
        w = json.loads(r["params"]).get("w")
        if w is None or not 0 <= w <= 1 or not r["level_dev"] <= LEVEL_TOL:
            bad.append(f"{name}: месяц {str(a)[:10]}: w = {w}, level_dev = {r['level_dev']}")
    return bad


def check_unit(u: dict, h: int) -> list:
    bad = []
    if u["series"]["F"].shape != u["series"]["B0"].shape or not np.array_equal(_bits(u["series"]["F"]), _bits(u["series"][u["f_name"]])):
        bad.append(f"F ≠ ряду {u['f_name']}")
    c, col = _ctx_of(u, h), u["col"]
    for name, fn in {**ST.S1[h](c, col)}.items():
        if name in POOLS and name in u["series"] and not np.array_equal(_bits(fn()[0]), _bits(u["series"][name])):
            bad.append(f"{name}: пул без параметров пересчитан из входа и не совпал")
    for name in u["rfit"]:
        bad += check_snapshots(u, name, c["d"])
    c2 = u["c2"]
    if (c2 is None) != (u["f_name"] == "B0"):
        bad.append("к2: есть при F ≡ B0 или нет при F ≠ B0")
    if c2 is not None:
        n = int(sum(x <= u["f_score"]["m17"] for x in c2["m17_perm"]))
        if len(c2["m17_perm"]) != 19 or c2["seeds"] != list(range(1, 20)) or c2["block"] != 22 or abs(c2["p"] - (1 + n) / 20) > 1e-15:
            bad.append("к2: не 19 перестановок seed 1…19 блоками по 22 или p не пересчитался")
    return bad


def check_registry(u: dict, h: int, path: Path = reestr.REESTR) -> list:
    rows = reestr.read(path)
    reg = {r["id"] for r in rows if r["kind"] == "reg" and r["h"] == str(h)}
    res = {r["id"]: r for r in rows if r["kind"] == "res" and r["h"] == str(h)}
    bad = []
    for i, v in RC.record_values(u).items():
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
