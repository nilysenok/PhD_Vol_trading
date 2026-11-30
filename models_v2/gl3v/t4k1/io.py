"""Р8-K1: запись и чтение рядов ступени S-K1 (`data/regen/gl3v/T4/T4K1H{h}.<id>.{dev,full}_h{h}.parquet`; перестановки — `.json`) и проверка записанного (`check_dev`, только чтение).

Столбцы ряда: date, ticker, tp, y, lnf (ln F слоя), lb0 (ln F⁰ базы), g2; у справочных `X.<модель>` — g2 и по зёрнам `lb_s<j>` (ln модели), `lnf_s<j>` (ln модели + K1). Запись — `os.link` из временного файла:
существующий файл не затирается; повтор с тем же содержимым — «уже записан», иным — `FileExistsError` (перезапись иным содержимым — отказ). В шапке файла: id, sha кода и входов, окно.
`check_dev`: ряды пересчитаны из входов тем же кодом (`calc.compute`) и сверены с файлами (допуск 1e-12 на ln F), перестановки — точно, реестр: пара зарегистрирована, результат записан и равен D1 ряда."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k1 import calc as CA, inp, ladder as LD, reg as RG

OUT = inp.T4
TOL = 1e-12
KEY = ["date", "ticker", "tp", "y"]


def path_of(h: int, i: str, scope: str = "dev", out: Path = OUT) -> Path:
    ext = "json" if i in LD.PERM else "parquet"
    return Path(out) / f"T4K1H{h}.{i}.{scope}_h{h}.{ext}"


def meta_now(h: int, i: str, scope: str) -> dict:
    return dict(id=f"T4K1H{h}.{i}" + (".full" if scope == "full" else ""), code_sha=RG.code_sha(), params_sha=RG.params_sha(), window=("dev: t⁺ <= 2021-12-31" if scope == "dev" else "full 2017-2025"),
                status=f"S-K1 h{h}, {i}, {scope}; исследовательская, после просмотра dev-диагностики Р8-K1")


def _link(tmp: Path, path: Path) -> str:
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()
    return "записан"


def write_series(path: Path, df: pd.DataFrame, meta: dict) -> str:
    t = pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False)
    t = t.replace_schema_metadata({**(t.schema.metadata or {}), **{k.encode(): str(v).encode() for k, v in meta.items()}})
    if path.exists():
        old = pq.read_table(path)
        same = old.schema.metadata and all((old.schema.metadata.get(k.encode()) or b"").decode() == str(v) for k, v in meta.items())
        if same and old.equals(t.replace_schema_metadata(old.schema.metadata)):
            return "уже записан, содержимое то же"
        raise FileExistsError(f"{path.name} уже есть с иным содержимым: перезапись отказана")
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    pq.write_table(t, tmp)
    return _link(tmp, path)


def write_json(path: Path, obj: dict) -> str:
    s = json.dumps(obj, sort_keys=True, default=float, ensure_ascii=False)
    if path.exists():
        if path.read_text(encoding="utf-8") == s:
            return "уже записан, содержимое то же"
        raise FileExistsError(f"{path.name} уже есть с иным содержимым: перезапись отказана")
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(s, encoding="utf-8")
    return _link(tmp, path)


def frame_main(key: pd.DataFrame, lnf, lb0, g2) -> pd.DataFrame:
    return key[KEY].reset_index(drop=True).assign(lnf=np.asarray(lnf, float), lb0=np.asarray(lb0, float), g2=np.asarray(g2, float))


def frame_ref(key: pd.DataFrame, r: dict, g2) -> pd.DataFrame:
    d = key[KEY].reset_index(drop=True).assign(g2=np.asarray(g2, float))
    for j, (a, b) in enumerate(zip(r["lnf0"], r["lnf"])):
        d[f"lb_s{j}"], d[f"lnf_s{j}"] = a, b
    return d


def dev_files(u: dict) -> dict:
    """{id: DataFrame | dict} посчитанного dev."""
    key, lb0, out = u["key"], u["key"]["lb0"].to_numpy(float), {}
    for k in CA.VARIANTS:
        out[k] = frame_main(key, u["ser"][k], lb0, u["g2"][k])
    for k, v in u["perm"].items():
        out[k] = v | dict(n_events=u["n_events"]["strict"])
    if u["simple"]:
        out["K1s"] = frame_main(key, u["simple"]["lnf"], u["simple"]["lb0"], u["g2"]["K1"])
    for n, r in u["refs"].items():
        out[f"X.{n}"] = frame_ref(key, r, u["g2"]["K1"])
    return out


def write_dev(u: dict, out: Path = OUT, log=print) -> int:
    h, n = u["h"], 0
    for i, v in dev_files(u).items():
        p = path_of(h, i, "dev", out)
        log(f"h{h} {i}: " + (write_json(p, v) if i in LD.PERM else write_series(p, v, meta_now(h, i, "dev"))))
        n += 1
    return n


def record_all(u: dict, path: Path = reestr.REESTR) -> int:
    n = 0
    for i, v in CA.record_values(u).items():
        reestr.record(LD.pid(u["h"], i), float(v), path, h=u["h"])
        n += 1
    return n


def read_series(h: int, i: str, scope: str = "dev", out: Path = OUT) -> tuple:
    t = pq.read_table(path_of(h, i, scope, out))
    return t.to_pandas(), {k.decode(): v.decode() for k, v in (t.schema.metadata or {}).items() if k != b"pandas"}


def read_json(h: int, i: str, out: Path = OUT) -> dict:
    return json.loads(path_of(h, i, "dev", out).read_text(encoding="utf-8"))


def load_dev(h: int, out: Path = OUT) -> dict:
    """Dev-ряды h из файлов: key, ser (B0 + варианты), g2, simple, refs, perm — как в `calc.compute` (без пересчёта)."""
    ser, g2, key, lb0 = {}, {}, None, None
    for k in CA.VARIANTS:
        d, meta = read_series(h, k, "dev", out)
        if meta.get("id") != f"T4K1H{h}.{k}":
            raise ValueError(f"h{h}: чужая шапка файла {k}")
        key = d[KEY].reset_index(drop=True) if key is None else key
        lb0 = d["lb0"].to_numpy(float) if lb0 is None else lb0
        ser[k], g2[k] = d["lnf"].to_numpy(float), d["g2"].to_numpy(float)
    ser["B0"] = lb0
    u = dict(h=h, scope="dev", key=key.assign(lb0=lb0), ser=ser, g2=g2, simple=None, refs={}, perm={})
    if path_of(h, "K1s", "dev", out).exists():
        d, _ = read_series(h, "K1s", "dev", out)
        u["simple"] = dict(base=inp.base_ids(h, "simple")[0], lb0=d["lb0"].to_numpy(float), lnf=d["lnf"].to_numpy(float))
    for n in inp.MODELS_OF[h]:
        d, _ = read_series(h, f"X.{n}", "dev", out)
        j = sorted(int(c[4:]) for c in d.columns if c.startswith("lb_s"))
        u["refs"][n] = dict(name=n, lnf0=[d[f"lb_s{x}"].to_numpy(float) for x in j], lnf=[d[f"lnf_s{x}"].to_numpy(float) for x in j])
    for k in LD.PERM:
        u["perm"][k] = read_json(h, k, out)
    return u


def check_dev(h: int, out: Path = OUT, path: Path = reestr.REESTR) -> list:
    """Только чтение: ряды пересчитаны из входов и сверены с файлами; реестр — пары и результаты."""
    bad = []
    try:
        old = load_dev(h, out)
    except (FileNotFoundError, ValueError) as e:
        return [f"h{h}: нет рядов или чужая шапка ({e})"]
    new = CA.compute(h, "dev", True, True, True, lambda *_: None)
    for k in CA.VARIANTS + ("B0",):
        dv = float(np.abs(old["ser"][k] - new["ser"][k]).max())
        if not dv <= TOL:
            bad.append(f"h{h} {k}: пересчёт из входа отличается на {dv:.2e}")
    for k in CA.VARIANTS:
        if not np.array_equal(old["g2"][k], new["g2"][k]):
            bad.append(f"h{h} {k}: g² не совпал с пересчётом")
    for k in LD.PERM:
        a, b = old["perm"][k], new["perm"][k]
        if a["seeds"] != b["seeds"] or any(abs(x - y) > 1e-15 for x, y in zip(a["m17_perm"], b["m17_perm"])) or abs(a["p"] - b["p"]) > 1e-15:
            bad.append(f"h{h} {k}: перестановки не совпали с пересчётом")
    for n, r in new["refs"].items():
        if any(float(np.abs(x - y).max()) > TOL for x, y in zip(old["refs"][n]["lnf"], r["lnf"])):
            bad.append(f"h{h} X.{n}: ряд не совпал с пересчётом")
    if new["simple"] and float(np.abs(old["simple"]["lnf"] - new["simple"]["lnf"]).max()) > TOL:
        bad.append(f"h{h} K1s: ряд не совпал с пересчётом")
    return bad + check_registry(new, h, path)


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
