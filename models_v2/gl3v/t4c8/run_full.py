"""Р6-K8E, K8-6: full цикла 8 (шкала О, 2017–2025, ключи FIX = снимок цикла 5) — только для принятого на dev; ничего не подбирается (Ж-315, (70)). По образцу `t4c7/run_full.py`.

  python3 -W ignore -m models_v2.gl3v.t4c8.run_full --dry-run [h]  входы full, sha и сверка dev-части без записи
  python3 -W ignore -m models_v2.gl3v.t4c8.run_full reg <h>         регистрация пары `T4C8H<h>.F.full` до счёта (`reg_full`); не принято на dev — отказ
  python3 -W ignore -m models_v2.gl3v.t4c8.run_full calc <h>        счёт -> `T4C8H<h>.F.full_h<h>.parquet` (новый файл) -> результат в реестр

Принятые ступени цикла — пулы без параметров: h1 HH½ = ½ ln B0 + ½ ln LIN, h5 P5½ = ½ ln F⁰ + ½ ln L, h22 M22 = ½ ln X + ½ ln L (`anc2.pool`, как на dev). Иная принятая ступень — отказ (код full для неё не пишется).
Компоненты — из архивов с проверкой sha256 (PIN_FULL): B0 h1 и h22, ключ — снимок `T4C5H<h>.full_in_h<h>.pkl`; LIN h1 — `T4C8H1.LIN.full_h1.parquet` (K8-2, побитная сверка с архивом C7 — `lin_full.check_file`);
ANC h5 — `T4C7H5.ANC.full_h5.parquet`; F⁰, L, X — каналы FIX с PIN (`t4c7.inputs`, кадр full собран без живого FIX, как `t4c8.inputs.c7_frame`). Dev-часть ln F обязана равняться ряду F единицы dev побитно.
Файл — только новый (`os.link`); повтор тем же содержимым — «уже записан», иным — отказ. Архивы и FIX не пишутся."""
from __future__ import annotations

import hashlib
import io
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c7 import inputs as I, run_in as RI
from models_v2.gl3v.t4c8 import anc2 as A2, run_io as IO

T4 = IO.OUT
PIN_FULL = {  # sha256 файлов full (рабочая копия — ссылки на основную; перезаписывать нельзя)
    "T4C5H1.full_in_h1.pkl": "8ae2dc36f77be0e694368bc2120659cee63c341aa1f52080e6b7c6e337fff5a9",
    "T4C5H5.full_in_h5.pkl": "5f031537b32a1ee2afaef1d028867ce52eed5cf3f8373e8e521df2dfbcfa2900",
    "T4C5H22.full_in_h22.pkl": "d6229354f4d7b8f4566e9aacb3c7e5ff485e4efa365fb9e65f9eacd3e1200225",
    "T4C8H1.LIN.full_h1.parquet": "ce7a5506f494749e1d8d45678f594693af495f7397bd57edc09bd8be490783e4",
    "T4C7H5.ANC.full_h5.parquet": "7fce80242a25fe0bce6cf6efd4318057c939281ba55c7ddafe39a0420be23013",
}
RECIPE = {1: "HH½", 5: "P5½", 22: "M22"}                                    # принятые ступени с формулой «пул без параметров»
COMP = {1: ("lb0", "llin"), 5: ("lf0", "ll"), 22: ("lx", "ll")}              # пулуемые ln-ряды
EXTRA = {1: (), 5: ("lanc",), 22: ("lb0",)}                                  # справочные ln-ряды: база full (h5 — ANC, h22 — B0 = L)
LAST_TP = pd.Timestamp("2026-02-27")


class NotAccepted(Exception):
    """На dev ничего не принято или принята ступень, для которой full не реализован: full-пар нет, F ≡ B0 (толкование (47))."""


def pair_id(h: int) -> str:
    return f"T4C8H{h}.F.full"


def full_path(h: int, out: Path = T4) -> Path:
    return Path(out) / f"T4C8H{h}.F.full_h{h}.parquet"


def accepted(h: int, out: Path = T4) -> str:
    """Принятая на dev ступень (F единицы dev) или NotAccepted. Единица — файл `T4C8H<h>.unit_h<h>_O.pkl`, digest сверяется."""
    from models_v2.gl3v.t4c8 import rep_tab as T
    f = T.load_unit(h, out)["f_name"]
    if f == "B0":
        raise NotAccepted(f"h{h}: на dev ничего не принято: full не считается, F ≡ B0 (резерв, толкование (47))")
    if f != RECIPE[h]:
        raise NotAccepted(f"h{h}: full для ступени {f} не реализован (принятая на dev — {RECIPE[h]})")
    return f


def pinned(name: str, base: Path = T4) -> bytes:
    """Байты файла с проверкой sha256 по PIN_FULL (те же байты затем распаковываются)."""
    raw = (Path(base) / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN_FULL[name]:
        raise I.NotFrozen(f"{name}: sha256 не совпал с PIN_FULL — файл подменён или пересчитан; счёт отказан")
    return raw


def snap(h: int, base: Path = T4) -> tuple:
    key, s = pickle.loads(pinned(f"T4C5H{h}.full_in_h{h}.pkl", base))
    return key[["date", "ticker", "y", "tp"]].reset_index(drop=True), s


def frame_full(h: int) -> pd.DataFrame:
    """Кадр C7 full без живого FIX (как `inputs.c7_frame`): ядро, X, L с PIN sha; date, ticker, tp, y, lf0, lx, ll."""
    K = I.keys(I.FULL_END, (h,))
    core, X, L = I.CORE[h], I.CHAN[h]["X"], I.CHAN[h]["L"]
    I.check_core(core)
    for s in (core, X, L):
        I.verify(s)
    rd = {n: I.read_series(s, h, "full", K) for n, s in (("K", core), ("X", X), ("L", L))}
    b = rd["K"]
    for r in ("X", "L"):
        d = rd[r]
        if len(d) != len(b) or not ((d["date"].values == b["date"].values).all() and (d["ticker"].values == b["ticker"].values).all() and (d["tp"].values == b["tp"].values).all()
                                    and np.allclose(d["rv"], b["rv"], rtol=1e-9, atol=0)):
            raise I.SpecMismatch(f"h={h} канал {r}: ключи, t⁺ или факт не совпали с ядром")
    out = b[["date", "ticker", "tp"]].assign(y=b["rv"].to_numpy(float), lf0=b["lf"].to_numpy(float), lx=rd["X"]["lf"].to_numpy(float), ll=rd["L"]["lf"].to_numpy(float))
    return out[out["y"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True)


def on_key(key: pd.DataFrame, d: pd.DataFrame, cols: list, who: str) -> dict:
    """Столбцы `cols` таблицы `d` (date, ticker + ...) в порядке ключа; ключ обязан покрываться без дублей."""
    m = key[["date", "ticker"]].merge(d[["date", "ticker", *cols]], on=["date", "ticker"], how="left")
    if len(m) != len(key) or m[cols].isna().any().any() or d.duplicated(["date", "ticker"]).any():
        raise I.SpecMismatch(f"{who}: ключ full цикла 5 не покрыт или дубли (date, ticker)")
    return {c: m[c].to_numpy(float) for c in cols}


def components(h: int, base: Path = T4) -> tuple:
    """-> (ключ full цикла 5, {имя ln-ряда: массив}) — компоненты ступени и справочные ряды; все сверки — отказ."""
    key, s = snap(h, base)
    if h == 1:
        lin = pq.read_table(io.BytesIO(pinned("T4C8H1.LIN.full_h1.parquet", base))).to_pandas()
        lin["date"] = pd.to_datetime(lin["date"])
        c = {"lb0": np.asarray(s["B0"], float), **on_key(key, lin, ["lnf"], "LIN full")}
        c["llin"] = c.pop("lnf")
        return key, c
    fr = frame_full(h)
    RI.check_key(fr, key)
    c = {"lf0": fr["lf0"].to_numpy(float), "lx": fr["lx"].to_numpy(float), "ll": fr["ll"].to_numpy(float)}
    if h == 5:
        anc = pq.read_table(io.BytesIO(pinned("T4C7H5.ANC.full_h5.parquet", base))).to_pandas()
        anc["date"] = pd.to_datetime(anc["date"])
        c["lanc"] = np.log(on_key(key, anc, ["f"], "ANC full")["f"])
        if not np.array_equal(c["lf0"], np.asarray(s["B0"], float)):
            raise I.SpecMismatch("h5: F⁰ full ≠ B0 снимка цикла 5 (HAR-C + КЛ1)")
    else:
        c["lb0"] = np.asarray(s["B0"], float)
        if not np.allclose(c["lb0"], c["ll"], rtol=0, atol=1e-12):
            raise I.SpecMismatch("h22: B0 снимка цикла 5 ≠ каналу L full")
    return key, c


def build(h: int, base: Path = T4) -> pd.DataFrame:
    """Ряд full принятой ступени: date, ticker, tp, y, lnf + компоненты (ln). Только вычисление."""
    key, c = components(h, base)
    a, b = COMP[h]
    return key[["date", "ticker", "tp", "y"]].assign(lnf=A2.pool(c[a], c[b]), **{k: c[k] for k in (*COMP[h], *EXTRA[h]) if k in c}).reset_index(drop=True)


def check_dev_part(h: int, df: pd.DataFrame, out: Path = T4) -> list:
    """Dev-часть full обязана равняться ряду F единицы dev побитно (на строках единицы)."""
    from models_v2.gl3v.t4c8 import rep_tab as T
    u = T.load_unit(h, out)
    a = u["key"][["date", "ticker"]].reset_index(drop=True).assign(lnf=np.asarray(u["series"]["F"], float))
    m = a.merge(df[["date", "ticker", "lnf"]], on=["date", "ticker"], how="left", suffixes=("_a", "_n"))
    bad = []
    if m["lnf_n"].isna().any():
        bad.append(f"строк dev нет в full: {int(m['lnf_n'].isna().sum())}")
    elif not np.array_equal(m["lnf_a"].to_numpy(float).view(np.int64), m["lnf_n"].to_numpy(float).view(np.int64)):
        bad.append(f"ln F full ≠ ряду F единицы dev на {int((m['lnf_a'].to_numpy() != m['lnf_n'].to_numpy()).sum())} из {len(m)} строк dev")
    return bad


def inputs_sha(h: int) -> str:
    return hashlib.sha256("".join(f"{k}:{v}" for k, v in sorted(PIN_FULL.items())).encode()).hexdigest()


def meta_now(h: int) -> dict:
    from models_v2.gl3v.t4c8 import reg
    return dict(id=pair_id(h), code_sha=reg.code_sha(), inputs_sha=inputs_sha(h), window="full 2017-2025, шкала О, ключи full цикла 5", status=f"цикл 8 h{h}, принятая ступень {RECIPE[h]}, не выбор (70)")


def write_series(path: Path, df: pd.DataFrame, meta: dict) -> str:
    """Новый файл (`os.link`); существует — то же содержимое «уже записан», иное — FileExistsError."""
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
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()
    return "записан"


def read_series(h: int, out: Path = T4) -> tuple:
    t = pq.read_table(full_path(h, out))
    return t.to_pandas(), {k.decode(): v.decode() for k, v in (t.schema.metadata or {}).items() if k != b"pandas"}


def lin_guard() -> list:
    """K8-2: файл LIN full против архива C7 (побитно на dev) — только чтение."""
    from models_v2.gl3v.t4c8 import lin_full as LF
    arch, arch_rf, _ = LF.archive()
    key, _ = snap(1)
    return LF.check_file(LF._paths()[1], arch, arch_rf, LF.meta_now(), key)


def dry_run(h: int, out: Path = T4) -> pd.DataFrame:
    accepted(h, out)
    if h == 1 and (bad := lin_guard()):
        raise I.SpecMismatch("LIN full: " + "; ".join(bad))
    df = build(h)
    if bad := check_dev_part(h, df, out):
        raise I.SpecMismatch(f"h{h}: " + "; ".join(bad))
    return df


def calc(h: int, path=reestr.REESTR, out: Path = T4) -> pd.DataFrame:
    from models_v2.gl3v.t4c8 import reg_full as RF
    accepted(h, out)
    RF.guard(h, path, out)                                                      # зарегистрировано до расчёта, sha сходятся, результата нет
    df = dry_run(h, out)
    print(f"h{h}: {write_series(full_path(h, out), df, meta_now(h))}")
    from models_v2.gl3v.t4c4 import tabs
    key, _ = snap(h)
    reestr.record(pair_id(h), float(tabs.tables(key, {"F": df["lnf"].to_numpy()}, "full")["d1"]["F"]), path, h=h)
    return df


def main(a: list) -> None:
    from models_v2.gl3v.t4c8 import reg_full as RF
    if len(a) == 2 and a[0] in ("reg", "calc", "--dry-run") and a[1].isdigit() and int(a[1]) in RECIPE:
        h = int(a[1])
        if a[0] == "reg":
            print("зарегистрировано:", RF.register(h))
        elif a[0] == "calc":
            df = calc(h)
            print("full", h, "строк", len(df))
        else:
            print("dry-run ок, строк", len(dry_run(h)))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
