"""Р7-C12, K12-6: full цикла 12 (шкала О, 2017–2025, ключи FIX = снимок C8) — только принятое на dev; ничего не подбирается (Ж-315, (70)). По образцу `t4c10/full10.py`.

  python3 -W ignore -m models_v2.gl3v.t4c12.full12 --dry-run <h>   входы full, sha, сверка dev-части без записи
  python3 -W ignore -m models_v2.gl3v.t4c12.full12 reg <h>         регистрация пар full (`T4C12H<h>.<имя>.full`, scope full) ДО счёта; не принято на dev — отказ
  python3 -W ignore -m models_v2.gl3v.t4c12.full12 calc <h>        счёт -> `T4C12H<h>.<имя>.full_h<h>.parquet` (и `C2k` json у h1) (новые файлы) -> результаты в реестр

Принятые на dev (по записи единицы dev): h1 — HGT (`F`) и контроль к1 (`C1k`), к2 full (`C2k`, 19 перестановок); h5 — простая F5s (точная F5c — ряд цикла 9, считается не здесь); h22 — точная HS22s и (если простая) HS22ss.
Ряды пересчитываются ТЕМ ЖЕ кодом (`ser12`; годовой проход R по годам 2017–2025, переоценка 1 января по закрытым парам). Входы — те же PIN (`kadr12`), даты ≤ 2025-12-31, ≥ 2026-03-02 не читаются.
Dev-часть ln F full обязана равняться ряду единицы dev побитно (иначе отказ). ↺ Строки full без входа: h1 — 4 строки без P5½ (ℓ5 = NaN, деревья читают как пропуск); h5 — 4 строки без HH½ (F5s ≡ F5c там, как у `kadr9.frame_full`);
h22 — 4 строки без P5½s (HS22ss ≡ HS22s там). Файлы — только новые (`os.link`); повтор тем же содержимым — «уже записан», иным — отказ."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c12 import io12 as IO, kadr12 as K, ladder12 as LD, r9in, reg12 as RG, ser12 as SE
from models_v2.gl3v.t4c4 import tabs
from models_v2.gl3v.t4c9 import perm9 as P9, stupeni as ST

T4 = IO.OUT
CYCLE = "C12"
B0_FILE = {1: "T4C10H1.F.full_h1.parquet", 5: "T4C9H5.F.full_h5.parquet", 22: "T4C9H22.F.full_h22.parquet"}
DEV_NAME = {"F": "HGT", "C1k": "C1k", "F5s": "F5s", "HS22s": "HS22s", "HS22ss": "HS22ss"}


class NotAccepted(Exception):
    """На dev ничего не принято для full."""


class NotRegistered(Exception):
    """Сторож: full-пара не зарегистрирована до счёта, sha не сошлись или результат уже записан."""


def accepted(h: int, out: Path = T4) -> tuple:
    """Имена рядов full принятого на dev: h1 — (F, C1k) при принятом HGT; h5 — (F5s) при простой F5s; h22 — (HS22s[, HS22ss])."""
    u = IO.load(h, out)
    if h == 1 and u["exact"] == "HGT":
        return ("F", "C1k")
    if h == 5 and u["simple"] == "F5s":
        return ("F5s",)
    if h == 22 and u["exact"] == "HS22s":
        return ("HS22s", "HS22ss") if u["simple"] == "HS22ss" else ("HS22s",)
    raise NotAccepted(f"h{h}: на dev нет принятого для full (точная {u['exact']}, простая {u['simple']})")


def pair_ids(h: int, out: Path = T4) -> tuple:
    names = accepted(h, out) + (("C2k",) if h == 1 else ())
    return tuple(f"T4C12H{h}.{n}.full" for n in names)


def full_path(h: int, name: str, out: Path = T4) -> Path:
    return Path(out) / f"T4C12H{h}.{name}.full_h{h}.parquet"


def c2_path(out: Path = T4) -> Path:
    return Path(out) / "T4C12H1.C2k.full_h1.json"


def frame_full(h: int) -> dict:
    """Кадр full; h22 — как `kadr12.frame22`, но 4 строки без P5½s получают P5½ (HS22ss ≡ HS22s там)."""
    if h != 22:
        return K.frame(h, "full")
    try:
        return K.frame(22, "full")
    except K.K10.SpecMismatch:
        base, c = K.K9.frame_full(22), K.c7(22, "full")
        key = base["key"]
        pt = K.p5s_table("full")
        al = lambda t, col: key[["date", "ticker"]].merge(t[["date", "ticker", col]], on=["date", "ticker"], how="left", validate="one_to_one")[col].to_numpy(float)  # noqa: E731
        fr = dict(h=22, scope="full", key=key, tk=base["tk"], d=base["d"], tp=base["tp"], y=base["y"], n_in=base["n_in"], m22=base["b0"], p5=base["p5"])
        fr["xk3"], fr["lf3"] = al(c, "lx"), al(c, "ll")
        fr["xkc"] = al(r9in.series(r9in.X22KC, 22, "full"), "lf")
        fr["p5s"] = al(pt, "v")
        fr["n_p5s_missing"] = int(np.isnan(fr["p5s"]).sum())
        fr["p5s"] = np.where(np.isnan(fr["p5s"]), fr["p5"], fr["p5s"])
        if any(np.isnan(fr[k]).any() for k in ("xk3", "lf3", "xkc")):
            raise K.SpecMismatch("h22 full: нет X[K3], L[F3] или X[Kc] у части строк ключа")
        fr["b0"] = ST.hs22({"b0": fr["m22"], "p5": fr["p5"]})
        return fr


def b0_full(h: int, fr: dict, out: Path = T4) -> np.ndarray:
    """ln B0 full (HG C10, F5c C9, HS22 C9) по (date, ticker) из файла этого цикла; dev-часть — побитно ряду B0 единицы dev."""
    d = pq.read_table(Path(out) / B0_FILE[h], columns=["date", "ticker", "lnf"]).to_pandas()
    d["date"] = pd.to_datetime(d["date"])
    m = fr["key"][["date", "ticker"]].merge(d, on=["date", "ticker"], how="left", validate="one_to_one")
    if m["lnf"].isna().any():
        raise K.SpecMismatch(f"h{h}: B0 full ({B0_FILE[h]}) есть не у всех строк ключа")
    return m["lnf"].to_numpy(float)


def series(h: int, fr: dict) -> dict:
    """{имя файла: ln ряд} принятого full (тот же код, что на dev)."""
    if h == 1:
        if np.isnan(fr["l5"]).sum() != 4:
            raise K.SpecMismatch(f"h1 full: ожидалось 4 строки без P5½, есть {int(np.isnan(fr['l5']).sum())}")
        return {"F": SE.hgt(fr)[0], "C1k": SE.hgt(fr, np.zeros(len(fr["l5"])))[0]}
    return {n: v for n, v in (SE.h5_series(fr) if h == 5 else SE.h22_series(fr)).items() if n in ("F5s", "HS22s", "HS22ss")}


def build(h: int, name: str, ser: dict, fr: dict, lb0: np.ndarray) -> pd.DataFrame:
    return fr["key"][["date", "ticker", "tp", "y"]].reset_index(drop=True).assign(lnf=ser[name], lb0=lb0)


def check_dev_part(h: int, name: str, df: pd.DataFrame, out: Path = T4) -> list:
    """Dev-часть full обязана равняться ряду единицы dev (того же имени) побитно на строках единицы; B0 — ряду B0 единицы."""
    u = IO.load(h, out)
    bad = []
    for col, ser in (("lnf", u["series"][DEV_NAME[name]]), ("lb0", u["series"]["B0"])):
        a = u["key"][["date", "ticker"]].reset_index(drop=True).assign(v=np.asarray(ser, float))
        m = a.merge(df[["date", "ticker", col]], on=["date", "ticker"], how="left")
        if m[col].isna().any():
            bad.append(f"{col}: строк dev нет в full: {int(m[col].isna().sum())}")
        elif not np.array_equal(m["v"].to_numpy(float).view(np.int64), m[col].to_numpy(float).view(np.int64)):
            bad.append(f"{col} full ≠ ряду единицы dev на {int((m['v'].to_numpy() != m[col].to_numpy()).sum())} из {len(m)} строк dev")
    return bad


def inputs_sha(h: int, out: Path = T4) -> str:
    parts = sorted({**K.PIN, **{"c8:" + k: v for k, v in K.K9.PIN.items()}, **{"c10:" + k: v for k, v in K.K10.PIN.items()}, **{"r9:" + k: v for k, v in r9in.PIN.items()}}.items())
    parts.append((B0_FILE[h], hashlib.sha256((Path(out) / B0_FILE[h]).read_bytes()).hexdigest()))
    return hashlib.sha256("".join(f"{k}:{v}" for k, v in parts).encode()).hexdigest()


def params_sha(h: int, out: Path = T4) -> str:
    unit = hashlib.sha256(IO.unit_path(h, out).read_bytes()).hexdigest()
    return hashlib.sha256(f"{RG.params_sha()}:{inputs_sha(h, out)}:{unit}".encode()).hexdigest()


def note_of(h: int, name: str) -> str:
    base = f"гибрид цикл 12 h{h}, full 2017–2025 (шкала О), принятый на dev ряд {name} (код цикла, годовая переоценка 1 января по закрытым парам); не выбор (70)"
    return base + ("; контроль к2: 19 перестановок блоками по 22" if name == "C2k" else "")


def register(h: int, path: Path = reestr.REESTR, out: Path = T4, dry: bool = False) -> list:
    ids = pair_ids(h, out)                                                      # непринятый — отказ до записи
    RG.pin_check()
    sc, sp = RG.code_sha(), params_sha(h, out)
    have = {(r["id"], r["h"]) for r in reestr.read(path)}
    if any((i, str(h)) in have for i in ids):
        raise reestr.RegistryError(f"{ids}: пара уже зарегистрирована")
    if not dry:
        for i in ids:
            reestr.register(i, "T4", CYCLE, "full", sc, sp, note_of(h, i.split(".")[1]), path, h=h)
    return list(ids)


def guard(h: int, path: Path = reestr.REESTR, out: Path = T4) -> None:
    """Перед счётом: все пары h в реестре с текущими sha, результатов нет."""
    rows = reestr.read(path)
    for i in pair_ids(h, out):
        mine = [r for r in rows if r["id"] == i and r["h"] == str(h)]
        reg = [r for r in mine if r["kind"] == "reg"]
        if not reg:
            raise NotRegistered(f"{i}: не зарегистрировано до расчёта")
        if reg[0]["code_sha"] != RG.code_sha() or reg[0]["params_sha"] != params_sha(h, out):
            raise NotRegistered(f"{i}: code_sha или params_sha не совпали с регистрацией")
        if any(r["kind"] == "res" for r in mine):
            raise NotRegistered(f"{i}: результат уже записан, повторный счёт отказан")


def c2_full(fr: dict, f_lnf: np.ndarray) -> dict:
    """к2 full: 19 перестановок (блок 22, seed 1…19), цепочка пересчитывается целиком; p по М17 full (решение) и D1 full."""
    t = tabs.tables(fr["key"], {"F": f_lnf}, "full")
    f_sc = {"m17": float(t["m17"]["F"]), "d1": float(t["d1"]["F"])}

    def score(sd: int) -> dict:
        tt = tabs.tables(fr["key"], {"F": SE.hgt(fr, SE.perm_l5(fr, sd))[0]}, "full")
        return {"m17": float(tt["m17"]["F"]), "d1": float(tt["d1"]["F"])}

    return P9.c2k(score, f_sc, LD.N_PERM) | {"m17_f": f_sc["m17"], "d1_f": f_sc["d1"]}


def _link(tmp: Path, path: Path) -> str:
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()
    return "записан"


def meta_now(h: int, name: str, out: Path = T4) -> dict:
    return dict(id=f"T4C12H{h}.{name}.full", code_sha=RG.code_sha(), inputs_sha=inputs_sha(h, out), window="full 2017-2025, шкала О, ключи full цикла 8", status=f"цикл 12 h{h}, ряд {name}, принято на dev, не выбор (70)")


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


def read_series(h: int, name: str, out: Path = T4) -> tuple:
    t = pq.read_table(full_path(h, name, out))
    return t.to_pandas(), {k.decode(): v.decode() for k, v in (t.schema.metadata or {}).items() if k != b"pandas"}


def read_c2(out: Path = T4) -> dict:
    return json.loads(c2_path(out).read_text(encoding="utf-8"))


def dry_run(h: int, out: Path = T4) -> tuple:
    names = accepted(h, out)
    fr = frame_full(h)
    ser, lb0 = series(h, fr), b0_full(h, fr, out)
    dfs = {n: build(h, n, ser, fr, lb0) for n in names}
    for n, df in dfs.items():
        if bad := check_dev_part(h, n, df, out):
            raise K.SpecMismatch(f"h{h} {n}: " + "; ".join(bad))
    return fr, dfs


def calc(h: int, path=reestr.REESTR, out: Path = T4, log=print) -> dict:
    accepted(h, out)
    guard(h, path, out)                                                         # зарегистрировано до расчёта, sha сходятся, результатов нет
    fr, dfs = dry_run(h, out)
    for n, df in dfs.items():
        log(f"h{h} {n}: {write_series(full_path(h, n, out), df, meta_now(h, n, out))}")
        t = tabs.tables(fr["key"], {"F": df["lnf"].to_numpy()}, "full")
        reestr.record(f"T4C12H{h}.{n}.full", float(t['d1']['F']), path, h=h)
    if h == 1:
        c2 = c2_full(fr, dfs["F"]["lnf"].to_numpy(float))
        log(f"h1 C2k: {write_json(c2_path(out), c2 | dict(n_in=int(fr['n_in']), n_rows=len(fr['key'])))}")
        reestr.record("T4C12H1.C2k.full", float(np.mean(c2["d1_perm"])), path, h=1)
    return dfs


def main(a: list) -> None:
    if len(a) == 2 and a[0] in ("reg", "calc", "--dry-run") and a[1].isdigit() and int(a[1]) in LD.HS:
        h = int(a[1])
        if a[0] == "reg":
            print("зарегистрировано:", register(h))
        elif a[0] == "calc":
            print("full", h, "рядов", len(calc(h)))
        else:
            fr, dfs = dry_run(h)
            print("dry-run ок, ряды", list(dfs), "строк", len(fr["key"]), "вход другого горизонта", fr["n_in"])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
