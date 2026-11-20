"""E2 / К1 (`SPEC_E2_E4.md` разд. 3, `"v": "dre2-src-1"`): источник «архив + r2 + fwd2» с обрезкой по d 18:40 и замком r3.

`Src2(fwd_src.Src)`: те же методы и смысл. Дни <= 2026-11-10 — как `fwd_src.Src` (архив + r2, свой замок r2). Дни > 2026-11-10 — из
`data/fwd2/<SECID>/<SECID>_<день>_main.parquet` по манифесту E1: без `OPENED_DRE_r3.json` — только столбец begin (`bars` — `SealedError`).
Каждый файл сверяется с sha манифеста и с цепочкой `prev` манифеста; расхождение или нет файла — отказ (`Refusal`) до любого счёта.
Зашитой последней сессии нет: `last_session()` читает манифест. Запуск: `python3 -m models_v2.s19.dre2_src --check-arx`.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from models_v2 import daily as D
from models_v2.s17 import fwd_src as FS
from models_v2.s19.dre2_io import EMPTY_SHA, Refusal, rel, sha_bytes, sha_file

ROOT = FS.ROOT
R2_END = pd.Timestamp("2026-11-10")  # граница сохранённого архива r2 (Ж-248); не граница среза
POOL = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "TATN", "VTBR")
INSTRUMENTS = ("SBER",) + POOL + ("IMOEX",)
SCHEMA = {"begin": "datetime64[ms]", "open": "float64", "high": "float64", "low": "float64", "close": "float64", "volume": "int64", "value": "float64"}


@dataclass(frozen=True)
class Paths2:
    arch: FS.Paths = field(default_factory=FS.Paths)
    fwd2: Path = ROOT / "data/fwd2"
    manifest: Path = ROOT / "data/fwd2/manifest.jsonl"
    lock: Path = ROOT / "data/dre_fwd/OPENED_DRE_r3.json"


def main_path(fwd2: Path, inst: str, day) -> Path:
    return Path(fwd2) / inst / f"{inst}_{pd.Timestamp(day).date().isoformat()}_main.parquet"


class Src2(FS.Src):
    def __init__(self, paths: Paths2 = None):
        self.p2 = paths or Paths2()
        super().__init__(self.p2.arch)
        self._mf = None

    # --- замок r3 и манифест ---------------------------------------------------------------------------------------------------
    def is_open_r3(self) -> bool:
        return self.p2.lock.exists()

    def manifest(self) -> dict:
        """{(secid, день, 'main'): sha256} из манифеста; цепочка prev проверена; нет файла манифеста — пусто. Кэшируется по (размер, mtime)."""
        p = self.p2.manifest
        if not p.exists():
            return {}
        st = (p.stat().st_size, p.stat().st_mtime_ns)
        if self._mf and self._mf[0] == st:
            return self._mf[1]
        raw = p.read_bytes()
        if raw and not raw.endswith(b"\n"):
            raise Refusal("манифест fwd2: последняя строка без перевода строки")
        out, pos = {}, 0
        for ln in raw.split(b"\n")[:-1]:
            r = json.loads(ln.decode("utf-8"))
            if r["prev"] != (sha_bytes(raw[:pos]) if pos else EMPTY_SHA):
                raise Refusal(f"манифест fwd2: цепочка prev нарушена на байте {pos} (правка прежней строки?)")
            pos += len(ln) + 1
            if r["kind"] != "main":
                continue
            k = (r["secid"], pd.Timestamp(r["day"]), "main")
            if out.get(k, r["sha256"]) != r["sha256"]:
                raise Refusal(f"манифест fwd2: {k[0]} {r['day']} main записан с двумя разными sha")
            out[k] = r["sha256"]
        self._mf = (st, out)
        return out

    def _days(self, inst: str, cut) -> list:
        """Дни fwd2 > R2_END и <= cut для инструмента по манифесту; будний день, где есть не все 18 инструментов, — отказ (дыра, Д4).
        Сб/вс полнотой не проверяются: у IMOEX сессии выходного дня бывают не каждый раз; отдаются бары тех инструментов, что есть
        (как архив), цепочка выходные отбрасывает по дню недели (`weekend_2025`, SPEC разд. 8)."""
        mf, last = self.manifest(), pd.Timestamp(cut).normalize()
        days = sorted({k[1] for k in mf if k[0] == inst and R2_END < k[1] <= last})
        for d in days:
            if d.dayofweek >= 5:
                continue
            miss = [i for i in INSTRUMENTS if (i, d, "main") not in mf]
            if miss:
                raise Refusal(f"fwd2 {d.date()}: в манифесте нет main у {miss} — день неполный, ничего не подставляется")
        return days

    def _verified(self, inst: str, day) -> Path:
        p = main_path(self.p2.fwd2, inst, day)
        want = self.manifest()[(inst, pd.Timestamp(day), "main")]
        if not p.is_file():
            raise Refusal(f"fwd2: файл из манифеста отсутствует: {rel(p)}")
        if sha_file(p) != want:
            raise Refusal(f"fwd2: sha файла {rel(p)} не совпал с манифестом")
        return p

    # --- К1 ---------------------------------------------------------------------------------------------------------------------
    def _new2(self, inst: str, cut, columns) -> pd.DataFrame:
        lim, parts = FS.limit_of(cut), []
        for d in self._days(inst, cut):
            p = self._verified(inst, d)
            df = pd.read_parquet(p, columns=columns)
            if columns is None and {c: str(t) for c, t in df.dtypes.items()} != SCHEMA:
                raise Refusal(f"fwd2: схема {rel(p)} не как у r2: {dict(df.dtypes.astype(str))}")
            parts.append(df[df["begin"] <= lim])
        if not parts:
            return pd.DataFrame({"begin": pd.Series([], dtype="datetime64[ms]")}) if columns else pd.DataFrame({c: pd.Series([], dtype=t) for c, t in SCHEMA.items()})
        return pd.concat(parts, ignore_index=True)

    def begins(self, inst: str, cut) -> pd.DataFrame:
        a = super().begins(inst, cut)
        n = self._new2(inst, cut, ["begin"])
        if len(n) and len(a) and not n["begin"].min() > a["begin"].max():
            raise ValueError(f"{inst}: бары fwd2 пересекаются с архивом/r2 (begin {n['begin'].min()} <= {a['begin'].max()})")
        return pd.concat([a, n], ignore_index=True)

    def bars(self, inst: str, cut) -> pd.DataFrame:
        a = super().bars(inst, cut)
        if not self._days(inst, cut):
            return a
        if not self.is_open_r3():
            raise FS.SealedError(f"{inst}: цены fwd2 до замка r3 не читаются (cut={pd.Timestamp(cut).date()})")
        n = self._new2(inst, cut, None)
        if len(n) and len(a) and not n["begin"].min() > a["begin"].max():
            raise ValueError(f"{inst}: бары fwd2 пересекаются с архивом/r2")
        return pd.concat([a, n], ignore_index=True)

    def last_session(self) -> pd.Timestamp:
        """Максимальный день, у которого в манифесте есть main SBER и IMOEX; манифеста нет — граница r2."""
        mf = self.manifest()
        both = {k[1] for k in mf if k[0] == "SBER"} & {k[1] for k in mf if k[0] == "IMOEX"}
        return max(both | {R2_END})

    def files_used(self, cut) -> dict:
        """{путь: sha256} файлов, вошедших в данные дня cut: архив и r2 (только если есть строки <= cut), fwd2 main дней <= cut.
        sha fwd2 — из манифеста, сверен с байтами (№ 178: дописанный день > cut набор не меняет)."""
        out, lim = {}, FS.limit_of(cut)
        for inst in INSTRUMENTS:
            for p in (self.archive_path(inst), self.new_path(inst)):
                if p.exists() and (len(self._read(p, lim, ["begin"])) > 0):
                    out[rel(p)] = _sha_cached(p)
            for d in self._days(inst, cut):
                p = self._verified(inst, d)
                out[rel(p)] = self.manifest()[(inst, d, "main")]
        return out


_SHA = {}


def _sha_cached(p: Path) -> str:
    st = (p.stat().st_size, p.stat().st_mtime_ns)
    k = p.resolve().as_posix()
    if _SHA.get(k, (None,))[0] != st:
        _SHA[k] = (st, sha_file(p))
    return _SHA[k][1]


class MainOnly(Src2):
    """Для E2-ARX3: источник, из которого удалены все бары вне основной сессии 10:00…18:40 (`daily.main_session`)."""

    def begins(self, inst, cut):
        return D.main_session(super().begins(inst, cut)).reset_index(drop=True)

    def bars(self, inst, cut):
        return D.main_session(super().bars(inst, cut)).reset_index(drop=True)


def check_arx(cuts=("2026-02-27", "2026-06-30", "2026-11-10")) -> list:
    """E2-ARX1: Src2 = fwd_src.Src побитно (begins, bars, index_days) для 18 инструментов. Возврат — список расхождений."""
    a, b, bad = FS.Src(), Src2(), []
    for cut in cuts:
        for inst in INSTRUMENTS:
            for fn in ("begins", "bars"):
                x, y = getattr(a, fn)(inst, cut), getattr(b, fn)(inst, cut)
                try:
                    pd.testing.assert_frame_equal(x, y, check_exact=True)
                except AssertionError as e:
                    bad.append(f"{fn} {inst} {cut}: {str(e)[:80]}")
        if a.index_days(cut) != b.index_days(cut):
            bad.append(f"index_days {cut}")
    return bad


def main(argv: list) -> int:
    from models_v2.s19.dre2_io import diff_snapshots, snapshot
    snap_paths = [ROOT / "data/fwd2", ROOT / "data/dre_fwd", ROOT / "docs/otchety/harj_struct/DRE"]
    if "--check-arx" not in argv:
        print("usage: python3 -m models_v2.s19.dre2_src --check-arx")
        return 2
    before = snapshot(snap_paths)
    bad = check_arx()
    d = diff_snapshots(before, snapshot(snap_paths))
    for s in bad + ["снимок: " + x for x in d]:
        print("FAIL", s)
    if not bad and not d:
        print("ok: Src2 = fwd_src.Src побитно (3 cut × 18 инструментов), снимок data/fwd2, data/dre_fwd, DRE/ не изменился")
    return 1 if bad or d else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
