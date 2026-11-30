"""Р8-ABL, лист ABL-9: full 2017–2025 и значимость вариантов абляции (шкала О, ключи FIX = снимок C8). CLI (процессов 1, потоки 2):

  python3 -W ignore -m models_v2.gl3v.t4abl.full --dry-run <h>   ряды full, вложения, сверка dev-части без записи (значимость не считается)
  python3 -W ignore -m models_v2.gl3v.t4abl.full reg             регистрация пар full (`T4ABLH<h>.<id>.full`, scope full) ДО счёта; единицы dev обязаны быть записаны
  python3 -W ignore -m models_v2.gl3v.t4abl.full calc <h>        счёт -> `T4ABLH<h>.full_h<h>.parquet` и `T4ABLH<h>.sig_h<h>.json` (новые файлы) -> результаты full в реестр

Ничего не подбирается (Ж-315, (70)): full считается тем же кодом для всех вариантов, состав JOINT (h1) берётся из единицы dev. Вложения full: BASE ≡ ряд релиза R11 (файл цикла 12), h1: T0 ≡ HH½ (full-ряд C8), L0 ≡ HG (full-ряд C10) — побитно;
dev-часть ln F каждого варианта на full обязана равняться ряду единицы dev побитно (иначе отказ). Значимость — `sig` (три базы, Холм m = 9, сильнейшая — по R10_ZNACH.csv); результат лежит в json-снимке вместе с sha входов, `rep --check` читает снимок.
Файлы — только новые (`os.link`); повтор тем же содержимым — «уже записан», иным — отказ."""
from __future__ import annotations

import os

NUM_THREADS = 2
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(NUM_THREADS)

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4abl import frames as FR, ioabl as IOA, judge as J, ladder as LD, reg as RG, sig as SG, vars as V
from models_v2.gl3v.t4c4 import tabs

T4 = IOA.OUT
STORED = {1: (("T4C12H1.F.full_h1.parquet", "BASE"), ("T4C8H1.F.full_h1.parquet", "T0"), ("T4C10H1.F.full_h1.parquet", "L0")), 5: (("T4C12H5.F5s.full_h5.parquet", "BASE"),), 22: (("T4C12H22.HS22ss.full_h22.parquet", "BASE"),)}


class NotRegistered(Exception):
    """Сторож: full-пара не зарегистрирована до счёта, sha не сошлись или результат уже записан."""


class SpecMismatch(Exception):
    """Вложение full или dev-часть не сошлись."""


def full_path(h: int, out: Path = T4) -> Path:
    return Path(out) / f"T4ABLH{h}.full_h{h}.parquet"


def sig_path(h: int, out: Path = T4) -> Path:
    return Path(out) / f"T4ABLH{h}.sig_h{h}.json"


def _bits(x) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, float)).view(np.int64)


def series(h: int, fr: dict, joint: tuple) -> dict:
    return {vid: np.asarray(V.variant(fr, h, vid, joint if vid == "JOINT" else ())[0], float) for vid in LD.ids(h)}


def check_stored(h: int, fr: dict, ser: dict, out: Path = T4) -> list:
    bad = []
    for fn, vid in STORED[h]:
        d = pd.read_parquet(Path(out) / fn, columns=["date", "ticker", "lnf"])
        d["date"] = pd.to_datetime(d["date"])
        m = fr["key"][["date", "ticker"]].merge(d, on=["date", "ticker"], how="left", validate="one_to_one")["lnf"].to_numpy(float)
        if np.isnan(m).any() or not np.array_equal(_bits(m), _bits(ser[vid])):
            bad.append(f"{vid}: full ≠ ряд {fn} (не побитно)")
    return bad


def check_dev_part(h: int, fr: dict, ser: dict, u: dict) -> list:
    """Dev-часть ln F full каждого варианта равна ряду единицы dev побитно (по (date, ticker))."""
    bad = []
    k = u["key"][["date", "ticker"]].reset_index(drop=True)
    pos = fr["key"][["date", "ticker"]].reset_index(drop=True).reset_index().merge(k, on=["date", "ticker"], how="right")["index"]
    if pos.isna().any():
        return [f"строк dev нет в full: {int(pos.isna().sum())}"]
    ix = pos.to_numpy(int)
    for vid in LD.ids(h):
        if not np.array_equal(_bits(ser[vid][ix]), _bits(u["series"][vid])):
            bad.append(f"{vid}: dev-часть full ≠ ряду единицы dev")
    return bad


def build(fr: dict, ser: dict) -> pd.DataFrame:
    df = fr["key"][["date", "ticker", "tp", "y"]].reset_index(drop=True).copy()
    for vid, v in ser.items():
        df["lnf_" + vid] = v
    return df


def inputs_sha() -> str:
    parts = sorted(RG.all_pins().items()) + [(r, hashlib.sha256((RG.ROOT / r).read_bytes()).hexdigest()) for r in RG.SIG_INPUTS]
    return hashlib.sha256("".join(f"{k}:{v}" for k, v in parts).encode()).hexdigest()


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


def meta_now(h: int) -> dict:
    return dict(code_sha=RG.code_sha(), inputs_sha=inputs_sha(), window="full 2017-2025, шкала О, ключи full цикла 8", status=f"абляция R11 h{h}, все варианты, не выбор (70)")


def guard(h: int, path: Path = reestr.REESTR, out: Path = T4) -> None:
    rows = reestr.read(path)
    sc, sp = RG.code_sha(), RG.params_sha("full")
    for i in LD.registered(h, "full"):
        mine = [r for r in rows if r["id"] == i and r["h"] == str(h)]
        reg = [r for r in mine if r["kind"] == "reg"]
        if not reg:
            raise NotRegistered(f"{i}: не зарегистрировано до расчёта")
        if reg[0]["code_sha"] != sc or reg[0]["params_sha"] != sp:
            raise NotRegistered(f"{i}: code_sha или params_sha не совпали с регистрацией")
        if any(r["kind"] == "res" for r in mine):
            raise NotRegistered(f"{i}: результат уже записан, повторный счёт отказан")


def prepare(h: int, out: Path = T4) -> tuple:
    u = IOA.load(h, out)
    fr = FR.frame(h, "full")
    ser = series(h, fr, tuple(u["joint"]))
    bad = check_stored(h, fr, ser, out) + check_dev_part(h, fr, ser, u)
    if bad:
        raise SpecMismatch(f"h{h}: " + "; ".join(bad))
    return u, fr, ser


def significance(h: int, fr: dict, ser: dict) -> dict:
    """{вариант: показатели трёх баз, статусы, ворота против BASE} по сохранённым рядам full."""
    out = {}
    with SG.Ctx() as ctx:
        for vid, ln in ser.items():
            out[vid] = ctx.variant(h, fr["key"], ln)
    base = out["BASE"]
    for vid, r in out.items():
        r["gate"] = SG.gate(base, r)
        rb = J.robust(fr, ser["BASE"], ser[vid], "full")
        r["rob_full"] = dict(years=rb["years"], crisis=rb["crisis"])       # справочно: full, годы 2017–2025 и кризис 2022 (вне окна выбора)
    return dict(h=h, strongest=SG.strongest(ctx.fam, h), inputs_sha=inputs_sha(), rows=out)


def calc(h: int, path=reestr.REESTR, out: Path = T4, log=print) -> dict:
    guard(h, path, out)
    u, fr, ser = prepare(h, out)
    log(f"h{h} full: {write_series(full_path(h, out), build(fr, ser), meta_now(h))}")
    sg = significance(h, fr, ser)
    log(f"h{h} sig: {write_json(sig_path(h, out), sg)}")
    for vid, ln in ser.items():
        t = tabs.tables(fr["key"], {"F": ln}, "full")
        reestr.record(LD.pid(h, vid, True), float(t["d1"]["F"]), path, h=h)
    return sg


def dry_run(h: int, out: Path = T4) -> tuple:
    u, fr, ser = prepare(h, out)
    return fr, ser


def main(a: list) -> None:
    if a == ["reg"]:
        print("зарегистрировано:", len(RG.register(dry=False, scope="full")))
    elif len(a) == 2 and a[0] in ("calc", "--dry-run") and a[1].isdigit() and int(a[1]) in LD.HS:
        h = int(a[1])
        if a[0] == "calc":
            print("full", h, "вариантов", len(calc(h)["rows"]))
        else:
            fr, ser = dry_run(h)
            print("dry-run ок, вариантов", len(ser), "строк", len(fr["key"]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
