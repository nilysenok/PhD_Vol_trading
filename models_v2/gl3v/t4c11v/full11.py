"""Р7-K11V, K11V1-6: full угла В1 h22 цикла C11 (шкала О, 2017–2025, ключи FIX = снимок C8) — только для принятого на dev; ничего не подбирается (Ж-315, (70)). По образцу `t4c10/full10.py`.

  python3 -W ignore -m models_v2.gl3v.t4c11v.full11 --dry-run   входы full, sha, сверка dev-части без записи (принято на dev — иначе отказ)
  python3 -W ignore -m models_v2.gl3v.t4c11v.full11 reg         регистрация пар `T4C11V1H22.F.full` и `T4C11V1H22.C2k.full` (scope full) ДО счёта; не принято на dev — отказ без записи
  python3 -W ignore -m models_v2.gl3v.t4c11v.full11 calc        счёт -> `T4C11V1H22.F.full_h22.parquet` и `T4C11V1H22.C2k.full_h22.json` (новые файлы) -> результаты в реестр

Принятая на dev ступень (ASY или DN) пересчитывается ТЕМ ЖЕ кодом (`form11`, годовая переоценка DN 1 января каждого года по закрытым парам 2017–2025; параметров из dev нет). Входы — те же замороженные (`kadr11.PIN`) и кадр full
(`kadr11.frame("full")`: даты ≤ 2025-12-31, ≥ 2026-03-02 не читаются; строки без P5½ — ln F ≡ HS22, число печатается). Dev-часть ln F обязана равняться ряду F единицы dev побитно (иначе отказ).
к2 full — N перестановок как на dev (`perm11`, блок 22, seed 1…N). C1k full не считается (❓). Файлы — только новые (`os.link`); повтор тем же содержимым — «уже записан», иным — отказ."""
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
from models_v2.gl3v.t4c11v import form11 as FO, io11 as IO, kadr11 as K, perm11 as PM, reg11 as RG
from models_v2.gl3v.t4c4 import tabs

T4 = IO.OUT
CYCLE = "C11"
CHAINS = ("ASY", "DN")


class NotAccepted(Exception):
    """На dev ничего не принято: full-пар нет, F ≡ B0."""


class NotRegistered(Exception):
    """Сторож: full-пара не зарегистрирована до счёта, sha не сошлись или результат уже записан."""


def pair_ids() -> tuple:
    return "T4C11V1H22.F.full", "T4C11V1H22.C2k.full"


def full_path(out: Path = T4) -> Path:
    return Path(out) / "T4C11V1H22.F.full_h22.parquet"


def c2_path(out: Path = T4) -> Path:
    return Path(out) / "T4C11V1H22.C2k.full_h22.json"


def accepted(out: Path = T4) -> str:
    from models_v2.gl3v.t4c11v import rep11
    f = rep11.load_unit(out)["f_name"]
    if f == "B0":
        raise NotAccepted("на dev ничего не принято: full не считается, F ≡ B0 (HS22)")
    if f not in CHAINS:
        raise NotAccepted(f"full для ступени {f} не реализован")
    return f


def inputs_sha() -> str:
    return K.inputs_sha()


def params_sha(out: Path = T4) -> str:
    unit = hashlib.sha256(IO.unit_path(out).read_bytes()).hexdigest()
    return hashlib.sha256(f"{RG.params_sha('V1')}:{inputs_sha()}:{unit}".encode()).hexdigest()


def note_of(f: str, kind: str) -> str:
    base = f"гибрид цикл 11 В1 h22, full 2017–2025 (шкала О), принятая ступень {f} (код цикла, годовая переоценка 1 января по закрытым парам); не выбор (70)"
    return base if kind == "F" else f"{base}; контроль к2: {PM.n_perm(f)} перестановок ℓ5 блоками по 22"


def register(path: Path = reestr.REESTR, out: Path = T4, dry: bool = False) -> list:
    f = accepted(out)                                                          # непринятый — отказ до записи
    RG.pin_check()
    sc, sp = RG.code_sha(), params_sha(out)
    ids = pair_ids()
    have = {(r["id"], r["h"]) for r in reestr.read(path)}
    if any((i, "22") in have for i in ids):
        raise reestr.RegistryError(f"{ids}: пара уже зарегистрирована")
    if not dry:
        for i, kind in zip(ids, ("F", "C2k")):
            reestr.register(i, "T4", CYCLE, "full", sc, sp, note_of(f, kind), path, h=22)
    return list(ids)


def guard(path: Path = reestr.REESTR, out: Path = T4) -> None:
    """Перед счётом: обе пары в реестре с текущими sha, результатов нет."""
    rows = reestr.read(path)
    for i in pair_ids():
        mine = [r for r in rows if r["id"] == i and r["h"] == "22"]
        reg = [r for r in mine if r["kind"] == "reg"]
        if not reg:
            raise NotRegistered(f"{i}: не зарегистрировано до расчёта")
        if reg[0]["code_sha"] != RG.code_sha() or reg[0]["params_sha"] != params_sha(out):
            raise NotRegistered(f"{i}: code_sha или params_sha не совпали с регистрацией")
        if any(r["kind"] == "res" for r in mine):
            raise NotRegistered(f"{i}: результат уже записан, повторный счёт отказан")


def chain_lnf(fr: dict, f: str, l5=None) -> np.ndarray:
    return FO.chain(fr, f, fr["l5"] if l5 is None else l5)


def build(f: str, fr: dict) -> pd.DataFrame:
    return fr["key"][["date", "ticker", "tp", "y"]].reset_index(drop=True).assign(lnf=chain_lnf(fr, f), lb0=fr["b0"])


def check_dev_part(df: pd.DataFrame, out: Path = T4) -> list:
    """Dev-часть full обязана равняться ряду F единицы dev побитно (на строках единицы)."""
    from models_v2.gl3v.t4c11v import rep11
    u = rep11.load_unit(out)
    a = u["key"][["date", "ticker"]].reset_index(drop=True).assign(lnf=np.asarray(u["series"]["F"], float))
    m = a.merge(df[["date", "ticker", "lnf"]], on=["date", "ticker"], how="left", suffixes=("_a", "_n"))
    if m["lnf_n"].isna().any():
        return [f"строк dev нет в full: {int(m['lnf_n'].isna().sum())}"]
    if not np.array_equal(m["lnf_a"].to_numpy(float).view(np.int64), m["lnf_n"].to_numpy(float).view(np.int64)):
        return [f"ln F full ≠ ряду F единицы dev на {int((m['lnf_a'].to_numpy() != m['lnf_n'].to_numpy()).sum())} из {len(m)} строк dev"]
    return []


def c2_full(f: str, fr: dict, f_lnf: np.ndarray) -> dict:
    """к2 full: N перестановок (блок 22, seed 1…N), цепочка пересчитывается целиком; p по М17 full (решение) и D1 full."""
    t = tabs.tables(fr["key"], {"F": f_lnf}, "full")
    f_sc = {"m17": float(t["m17"]["F"]), "d1": float(t["d1"]["F"])}

    def score(sd: int) -> dict:
        tt = tabs.tables(fr["key"], {"F": chain_lnf(fr, f, PM.perm_l5(fr["l5"], fr["tk"], sd))}, "full")
        return {"m17": float(tt["m17"]["F"]), "d1": float(tt["d1"]["F"])}

    return PM.c2k(score, f_sc, PM.n_perm(f)) | {"m17_f": f_sc["m17"], "d1_f": f_sc["d1"]}


def meta_now(f: str) -> dict:
    return dict(id=pair_ids()[0], code_sha=RG.code_sha(), inputs_sha=inputs_sha(), window="full 2017-2025, шкала О, ключи full цикла 8", status=f"цикл 11 В1 h22, принятая ступень {f}, не выбор (70)", chain=f)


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


def read_series(out: Path = T4) -> tuple:
    t = pq.read_table(full_path(out))
    return t.to_pandas(), {k.decode(): v.decode() for k, v in (t.schema.metadata or {}).items() if k != b"pandas"}


def read_c2(out: Path = T4) -> dict:
    return json.loads(c2_path(out).read_text(encoding="utf-8"))


def dry_run(out: Path = T4, fr: dict | None = None) -> tuple:
    f = accepted(out)
    fr = K.frame("full") if fr is None else fr
    df = build(f, fr)
    if bad := check_dev_part(df, out):
        raise K.SpecMismatch("h22: " + "; ".join(bad))
    return fr, df, f


def calc(path=reestr.REESTR, out: Path = T4, fr: dict | None = None, log=print) -> pd.DataFrame:
    accepted(out)
    guard(path, out)                                                            # зарегистрировано до расчёта, sha сходятся, результатов нет
    fr, df, f = dry_run(out, fr)
    c2 = c2_full(f, fr, df["lnf"].to_numpy(float))
    log(f"h22: {write_series(full_path(out), df, meta_now(f))}; {write_json(c2_path(out), c2 | dict(n_in=int(fr['n_in']), n_rows=len(df), chain=f))}")
    t = tabs.tables(fr["key"], {"F": df["lnf"].to_numpy()}, "full")
    fid, cid = pair_ids()
    reestr.record(fid, float(t["d1"]["F"]), path, h=22)
    reestr.record(cid, float(np.mean(c2["d1_perm"])), path, h=22)
    return df


def main(a: list) -> None:
    if len(a) == 1 and a[0] in ("reg", "calc", "--dry-run"):
        if a[0] == "reg":
            print("зарегистрировано:", register())
        elif a[0] == "calc":
            print("full h22 строк", len(calc()))
        else:
            fr, df, f = dry_run()
            print("dry-run ок, ступень", f, "строк", len(df), "вход P5½", fr["n_in"])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except NotAccepted as e:
        sys.exit(f"ОТКАЗ: {e}")
