"""E3: `--check-arx` узлов Z1–Z7 на архивном срезе (`SPEC_E2_E4.md` разд. 7, гейты E3-ARX1, ARX2, PIT4, CHK). Только чтение; промежуточные строки `nodes/*` — во временном каталоге.

1. Последовательно (cut = d, `arch_end_d` = 2026-11-04) строки d = 11-05, 11-06, 11-09: k23 и cfg8 (блок месяца) = сохранённым строкам полного хода ≤ 1e-12 (compare Ж-248);
   строки дописываются во временный `nodes/` так же, как их дописывает бегун (шаг 16: `tail(1)` без rv).
2. Срез 2026-11-10 (строки 11-05…11-09 читаются из временного `nodes/`): k1 побитно; cfg8, x1 ≤ 1e-12; склад, X_w5, state_es и z 2026 на днях архива ≤ 2026-02-27 побитно;
   правило rv строк `nodes/*` (rv цели из пары k1) = rv сохранённых строк побитно.
3. Снимок sha `data/dre_fwd`, `data/fwd`, `data/fwd2`, `DRE/` до и после равен (№ 204 г)."""
from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s17 import fwd_store as FS
from models_v2.s19 import dre2_cal as CAL
from models_v2.s19 import dre2_io as IO
from models_v2.s19 import dre2_nodes as ND
from models_v2.s19.dre2_src import Src2

ROOT, M = ND.ROOT, ND.M
SEQ, SEQ_END, CUT = ("2026-11-05", "2026-11-06", "2026-11-09"), "2026-11-04", "2026-11-10"
WATCH = [ROOT / "data/dre_fwd", ROOT / "data/fwd", ROOT / "data/fwd2", ROOT / "docs/otchety/harj_struct/DRE"]


class Rep:
    """Строки отчёта: `ok` — подробности сверок, `bad` — расхождения."""

    def __init__(self, OR):
        self.OR, self.ok, self.bad = OR, [], []

    def cmp(self, name, got, ref, tol=None) -> None:
        try:
            self.ok.append("%s: %s" % (name, self.OR.compare(name, got, ref, self.OR.TOL if tol is None else tol)["detail"]))
        except self.OR.ArchiveMismatch as e:
            self.bad.append(str(e))

    def check(self, cond: bool, msg: str) -> None:
        (self.ok if cond else self.bad).append(msg)


def load_otkrytie():
    """Бегун Ж-248 грузится по пути файла (`scripts/fwd/` не пакет); sys.path не правится."""
    spec = importlib.util.spec_from_file_location("otkrytie_raschet_dre", ROOT / "scripts/fwd/otkrytie_raschet.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cat(*paths) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def seq_rows(R: Rep, src, pit, nd: Path, secs: dict) -> None:
    """Пункт 1: последовательный путь (cut = d), строки дописываются во временный `nodes/` как у бегуна."""
    for c in SEQ:
        sec = ND.Sec()
        n = ND.nodes_at(c, src, pit, nodes_dir=nd, arch_end_d=SEQ_END, sec=sec)
        secs[c] = dict(sec.t)
        for name, df in (("k23", n.k23), ("cfg8", n.cfg8)):
            key, ref = ND.KEY[name], _cat(*ND.SAVED[name])
            row = df.tail(1).drop(columns="rv")
            R.cmp("%s d=%s (cut = d)" % (name, c), row, ref[ref[key] == pd.Timestamp(c)].drop(columns="rv"))
            IO.append_rows(nd / f"{name}.parquet", row, key=key)


def cmp_prefix(R: Rep, name: str, got: dict, ref) -> None:
    """Массивы склада: первая ось — дни; на днях сохранённого файла — побитно, остальные ключи целиком."""
    k = len(ref["days"])
    R.check(FS.same(got["days"][:k], ref["days"]), "%s: дни архива (%d) совпали" % (name, k))
    for key in ref.keys():
        a, b = np.asarray(got[key]), np.asarray(ref[key])
        a = a[:k] if a.ndim and a.shape[0] == len(got["days"]) else a
        R.check(FS.same(a, b), "%s.%s побитно" % (name, key))


def cmp_states_z(R: Rep, n) -> None:
    cmp_prefix(R, "store.npz", FS.store_arrays(n.store), np.load(M / "store.npz"))
    cmp_prefix(R, "X_w5.npz", n.xw, np.load(M / "X_w5.npz"))
    ref = pd.read_parquet(M / "state_es.parquet")
    got = n.states.iloc[:len(ref)].reset_index(drop=True)
    for c in ref.columns:
        a, b = got[c].to_numpy(), ref[c].to_numpy()
        a, b = (a[:-1], b[:-1]) if c in ("t_plus", "delta") else (a, b)  # t⁺ (и delta = дней до t⁺) последнего дня сохранённого архива: NaT / NaN (дальше архива календаря нет)
        R.check(FS.same(a, b), "state_es.%s побитно (%d дней)" % (c, len(ref)))
    for s in n.zmap:
        z = np.load(M / f"z_tcn2026_s{s}.npz")
        pos = n.tab.index.get_indexer(pd.DatetimeIndex(z["days"]))
        use = pos >= 0
        R.check(bool(use.sum() > 2000) and FS.same(n.zmap[s][2026][pos[use]], z["z"][use]), "z_tcn2026_s%d побитно (%d дней)" % (s, int(use.sum())))


def run() -> int:
    OR = load_otkrytie()
    R, before, secs = Rep(OR), IO.snapshot(WATCH), {}
    src, pit = Src2(), CAL.load_pit_r3()
    with tempfile.TemporaryDirectory() as td:
        nd = Path(td) / "nodes"
        seq_rows(R, src, pit, nd, secs)
        sec = ND.Sec()
        n = ND.nodes_at(CUT, src, pit, nodes_dir=nd, arch_end_d=SEQ_END, sec=sec)
    secs[CUT], ae = dict(sec.t), pd.Timestamp(CUT)
    R.cmp("k1", n.k1[n.k1["target_date"] <= ae], _cat(M / "k1.parquet", M / "new/k1.parquet"), 0.0)
    R.cmp("cfg8 (t⁺ ≤ 2026-11-10; 3 строки — из последовательного пути)", n.cfg8[n.cfg8["t_plus"] <= ae], _cat(*ND.SAVED["cfg8"]))
    R.cmp("x1", n.x1[n.x1["t_plus"] <= ae], _cat(ROOT / "data/regen/harj_deep/E1/x1.parquet", M / "new/x1.parquet"))
    for name, pairs in (("k23", n.k1), ("cfg8", ND._k1_of(n.tab))):
        ref = _cat(*ND.SAVED[name])
        got = ND.rv_of_pairs(ref.drop(columns="rv"), pairs, ND.KEY[name])
        R.check(FS.same(got["rv"].to_numpy(), ref["rv"].to_numpy()) and bool((got["t_plus"].to_numpy() == ref["t_plus"].to_numpy()).all()), "правило rv и t⁺ строк nodes/* (%s, %d строк) = сохранённым побитно" % (name, len(ref)))
    cmp_states_z(R, n)
    R.bad += ["снимок: " + x for x in IO.diff_snapshots(before, IO.snapshot(WATCH))]
    print("\n".join(R.ok))
    print("секунды nodes_at(%s): %s" % (CUT, secs[CUT]))
    print("секунды последовательных cut: %s" % {c: secs[c] for c in SEQ})
    print("\n".join("FAIL " + s for s in R.bad))
    print("ok" if not R.bad else "FAIL")
    return 1 if R.bad else 0
