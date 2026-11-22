"""RG (Ж-305; `docs/otchety/harj_struct/DRE/RG/CARD.md` разд. 2, 3, 9): W15-DRe только в верхней трети RV сессии d выпуска, иначе W9-U1n — метки, ряды RG-e, RG-r, RG-s, регистрация-сторож, запись.
Статус: разведочный пилот на изученной истории (2018-01-04…2026-11-10, 2198 дат t⁺, 24.02.2022 входит); правило выбрано после просмотра Ж-304; не подтверждение. Ничего не обучает.
Путь выпуска не импортирует `dre_dx*`, `drg_syn*`, `drg_eval*` (сверка с признаком f Ж-304 — в проверках, не здесь). Метка и сборка — чистые функции на массивах: синтетический путь зовёт те же `labels` и `build`.
Публичное API:
- `labels(d, tp, rv) -> dict(top, lab, rv_d, q, n_hist, k)`: RV_d — rv пары с t⁺ = d (k < i); история — rv[: searchsorted(t⁺, d, "left")] (строго до d); < 60 → «мало истории»; q = np.quantile(hist, 2/3) (linear);
  «верх» ⇔ RV_d > q строго; равенство, нет пары, NaN / ±inf в RV_d → не «верх» (W9); NaN в истории или t⁺ не возрастает — SystemExit.
- `switch(top, F_on, F_off, on, off) -> (F, src)` — np.where без арифметики (побитная копия); `shift(top, k=252) -> (top_s, i_src)` — без переноса, первые k → False, i_src = −1.
- `build(d, tp, rv, W9, DRe, DRr) -> {"RG-e", "RG-r", "RG-s": DataFrame}`; `series_bad(fr, ref) -> list` — побитная сверка каждой строки с источником; `store_bad`, `dx_bad` — сверки реальных рядов до записи.
- `Paths(root)`, `load(ps)`, `require(ps)`, `run(root, data, store)`, `check(root, data)`; CLI: python3 -W ignore -m models_v2.s18.drg_rule --run | --check."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V, KEY = "drg-series-1", "S.RG.registered"
MINH, QP, SHIFT, N_D = 60, 2 / 3, 252, 2198
TOP, NOTOP, FEW, NORV, NOLAB = "верх", "не верх", "мало истории", "нет RV_d", "нет метки (i<252)"
IDS = ("RG-e", "RG-r", "RG-s")
COLS = ("d", "t_plus", "rv", "F", "src", "label", "rv_d", "q", "n_hist")
SRC_OK = {"RG-e": {"DRe", "W9"}, "RG-r": {"DRr", "W9"}, "RG-s": {"DRe", "W9"}}
ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "rck": ("data/regen/harj_struct/R/rck.parquet", "97d6fff21834f09ef49a1fb92a396f2abc4a588979ca5e474d9daed65a51eb81"),
    "W9": ("data/regen/harj_struct/W9/X/W9-U1n.parquet", "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313"),
    "DRe": ("data/regen/harj_struct/W15/DR/W15-DRe.parquet", "dcc859704b29308d52bb50a19c1118947a5de47d3357dcdb2a12486a139c4b48"),
    "DRr": ("data/regen/harj_struct/W15/DR/W15-DRr.parquet", "6d2120c062b6f051ad27f7d5327d4de71e88de290766cae39b9c211c3d0b9f00"),
}
DX = ("docs/otchety/harj_struct/DRE/DX/DX_T4.csv", "a101c90cb8f7d0eb6a1f93129993057ce13614e6698e489dd5a42b97f85c0912")


class Paths:
    def __init__(self, root=None):
        r = self.root = Path(root or os.environ.get("W1_ROOT") or ROOT)
        self.ckpt, self.trials = r / "docs/otchety/harj_x1/CHECKPOINT.json", r / "docs/otchety/harj_x1/ALL_TRIALS.csv"
        self.doc, self.out = r / "docs/otchety/harj_struct/DRE/RG", r / "data/regen/harj_struct/DRE/RG"
        self.reg, self.admit, self.passport = self.doc / "REG.json", self.doc / "ADMIT.json", self.doc / "RG_SERIES.json"
        self.inp = {k: r / v[0] for k, v in INPUTS.items()}
        self.series = {i: self.out / (i + ".parquet") for i in IDS}
        self.dx = r / DX[0]


def sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def _ns(x) -> np.ndarray:
    return pd.DatetimeIndex(x).to_numpy("datetime64[ns]")


def _beq(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        return bool(np.array_equal(np.ascontiguousarray(a, np.float64).view(np.int64), np.ascontiguousarray(b, np.float64).view(np.int64)))
    if a.dtype.kind == "M" or b.dtype.kind == "M":
        return bool(np.array_equal(a.astype("datetime64[ns]").view(np.int64), b.astype("datetime64[ns]").view(np.int64)))
    return bool(np.array_equal(a, b))


def labels(d, tp, rv) -> dict:
    d, tp, rv = _ns(d), _ns(tp), np.asarray(rv, np.float64)
    n = len(d)
    if not (len(tp) == len(rv) == n) or np.isnat(d).any() or np.isnat(tp).any():
        raise SystemExit("labels: длины d, t⁺, rv не равны или есть NaT — отказ")
    if n > 1 and not (np.diff(tp.view(np.int64)) > 0).all():
        raise SystemExit("labels: t⁺ не возрастает строго — отказ")
    if n == 0:
        raise SystemExit("labels: пустой ряд — отказ")
    kk, idx = np.searchsorted(tp, d, side="left"), np.arange(n)
    kc = np.minimum(kk, n - 1)
    has = (kk < idx) & (tp[kc] == d)       # пара k < i с t⁺_k = d_i (RV сессии d)
    rv_d = np.where(has & np.isfinite(rv[kc]), rv[kc], np.nan)
    bad_pref = np.cumsum(~np.isfinite(rv))
    lab, q = np.empty(n, object), np.full(n, np.nan)
    for i in range(n):
        if not np.isfinite(rv_d[i]):
            lab[i] = NORV
        elif kk[i] < MINH:
            lab[i] = FEW
        elif bad_pref[kk[i] - 1] > 0:
            raise SystemExit("labels: в истории строки %d есть NaN/inf — отказ до расчёта" % i)
        else:
            q[i] = np.quantile(rv[: kk[i]], QP)
            lab[i] = TOP if rv_d[i] > q[i] else NOTOP
    return dict(top=lab == TOP, lab=lab, rv_d=rv_d, q=q, n_hist=kk.astype(np.int64), k=np.where(has, kk, -1).astype(np.int64))


def switch(top, F_on, F_off, on: str = "DRe", off: str = "W9") -> tuple:
    top, a, b = np.asarray(top), np.asarray(F_on, np.float64), np.asarray(F_off, np.float64)
    if top.dtype != bool or not (top.shape == a.shape == b.shape and top.ndim == 1):
        raise SystemExit("switch: метка не bool или длины не равны — отказ")
    return np.where(top, a, b), np.where(top, on, off).astype(object)


def shift(top, k: int = SHIFT) -> tuple:
    top, n = np.asarray(top), len(top)
    if top.dtype != bool or k < 1:
        raise SystemExit("shift: метка не bool или k < 1 — отказ")
    out, src = np.zeros(n, bool), np.full(n, -1, np.int64)
    if n > k:
        out[k:], src[k:] = top[: n - k], np.arange(n - k)       # без переноса: np.roll не используется
    return out, src


def _frame(d, tp, rv, F, src, lab) -> pd.DataFrame:
    return pd.DataFrame({"d": d, "t_plus": tp, "rv": rv, "F": F, "src": src, "label": lab["lab"], "rv_d": lab["rv_d"], "q": lab["q"], "n_hist": lab["n_hist"]})


def _take(L: dict, isrc) -> dict:
    ok = isrc >= 0
    j = np.where(ok, isrc, 0)
    return dict(lab=np.where(ok, L["lab"][j], NOLAB).astype(object), rv_d=np.where(ok, L["rv_d"][j], np.nan), q=np.where(ok, L["q"][j], np.nan), n_hist=np.where(ok, L["n_hist"][j], -1))


def build(d, tp, rv, W9, DRe, DRr) -> dict:
    d, tp, rv = _ns(d), _ns(tp), np.asarray(rv, np.float64)
    F = {k: np.asarray(v, np.float64) for k, v in (("W9", W9), ("DRe", DRe), ("DRr", DRr))}
    for k, v in F.items():
        if v.shape != d.shape or not (np.isfinite(v).all() and (v > 0).all()):
            raise SystemExit("build: ряд %s не той длины, не конечен или ≤ 0 — отказ (подстановок нет)" % k)
    L = labels(d, tp, rv)
    fe, se = switch(L["top"], F["DRe"], F["W9"], "DRe")
    fr, sr = switch(L["top"], F["DRr"], F["W9"], "DRr")
    top_s, isrc = shift(L["top"])
    fs, ss = switch(top_s, F["DRe"], F["W9"], "DRe")
    Ls = _take(L, isrc)
    s = _frame(d, tp, rv, fs, ss, Ls)
    s["d_lab"] = np.where(isrc >= 0, d[np.where(isrc >= 0, isrc, 0)], np.datetime64("NaT")).astype("datetime64[ns]")
    return {"RG-e": _frame(d, tp, rv, fe, se, L), "RG-r": _frame(d, tp, rv, fr, sr, L), "RG-s": s}


def series_bad(fr: dict, ref: dict) -> list:
    """Побитная сверка каждой строки каждого ряда с источником и метками; ref: d, tp, rv, W9, DRe, DRr (массивы)."""
    out, n = [], len(ref["d"])
    srcF = {k: np.asarray(ref[k], np.float64) for k in ("W9", "DRe", "DRr")}
    for i in IDS:
        f = fr.get(i)
        if f is None or len(f) != n or list(f.columns[: len(COLS)]) != list(COLS):
            out.append("%s: нет ряда, длина ≠ %d или колонки ≠ CARD разд. 3" % (i, n))
            continue
        for c, v in (("d", ref["d"]), ("t_plus", ref["tp"]), ("rv", ref["rv"])):
            if not _beq(f[c].to_numpy(), v):
                out.append("%s: %s ≠ входу побитно" % (i, c))
        s, F = f["src"].to_numpy(object), f["F"].to_numpy(np.float64)
        if not set(s) <= SRC_OK[i]:
            out.append("%s: src вне %s" % (i, sorted(SRC_OK[i])))
            continue
        for nm in set(s):
            m = s == nm
            if not _beq(F[m], srcF[nm][m]):
                out.append("%s: F ≠ копии ряда %s на %d строках" % (i, nm, int(m.sum())))
    if not out:
        top = fr["RG-e"]["label"].to_numpy(object) == TOP
        exp = np.concatenate([np.zeros(min(SHIFT, n), bool), top[: max(n - SHIFT, 0)]])
        for i, e in (("RG-e", top), ("RG-r", top), ("RG-s", exp)):
            if not np.array_equal(fr[i]["src"].to_numpy(object) != "W9", e):
                out.append("%s: источник не соответствует метке" % i)
        if not fr["RG-r"]["label"].equals(fr["RG-e"]["label"]):
            out.append("RG-r: метка ≠ метке RG-e (одна функция, одни даты)")
    return out


def store_bad(d, tp, rv_d, st: dict) -> list:
    """rv сессии d склада `wdr-1` (st: dates, rv) = RV_d побитно на всех датах, где пара есть."""
    ok = np.isfinite(rv_d)
    pos = pd.DatetimeIndex(st["dates"]).get_indexer(pd.DatetimeIndex(_ns(d)))
    miss, m = ok & (pos < 0), ok & (pos >= 0)
    srv = np.asarray(st["rv"], np.float64)[np.where(m, pos, 0)]
    neq = m & (srv.view(np.int64) != np.ascontiguousarray(rv_d, np.float64).view(np.int64))
    return [] if not (miss.any() or neq.any()) else ["склад wdr: rv сессии d ≠ RV_d на %d датах, нет сессии на %d датах" % (int(neq.sum()), int(miss.sum()))]


def dx_bad(L: dict, DRe, W9, dx_path) -> list:
    """Счёты меток = строки f DX_T4.csv (528 «верх», 384 активных у DRe, 60 «мало истории», 2 «нет RV_d» — значения читаются из файла)."""
    t = pd.read_csv(dx_path, comment="#")
    t = t[t["feature"] == "f"].set_index("value")
    act = np.asarray(DRe, np.float64) != np.asarray(W9, np.float64)
    top, lab = L["top"], L["lab"]
    got = {"RV_d верх": (int(top.sum()), int((top & act).sum())), "мало истории": (int((lab == FEW).sum()), int(((lab == FEW) & act).sum())),
           "нет RV_d": (int((lab == NORV).sum()), int(((lab == NORV) & act).sum()))}
    out = ["DX_T4: %s: n, n_active = %s ≠ %s" % (k, v, (int(t.loc[k, "n"]), int(t.loc[k, "n_active"]))) for k, v in got.items() if v != (int(t.loc[k, "n"]), int(t.loc[k, "n_active"]))]
    low = int(t.loc["RV_d низ", "n"] + t.loc["RV_d сред", "n"])
    return out + ([] if int((lab == NOTOP).sum()) == low else ["DX_T4: низ + сред = %d ≠ «не верх» %d" % (low, int((lab == NOTOP).sum()))])


def load(ps: Paths | None = None) -> dict:
    ps = ps or Paths()
    for k, p in ps.inp.items():
        if sha(p) != INPUTS[k][1]:
            raise SystemExit("%s: sha256 ≠ CARD разд. 3 — отказ" % INPUTS[k][0])
    rk = pd.read_parquet(ps.inp["rck"], columns=["d", "t_plus", "rv"])
    d, tp, rv = _ns(rk["d"]), _ns(rk["t_plus"]), rk["rv"].to_numpy(np.float64)
    if len(d) != N_D:
        raise SystemExit("rck: %d строк ≠ %d — отказ" % (len(d), N_D))
    out = dict(d=d, tp=tp, rv=rv, shas={INPUTS[k][0]: sha(p) for k, p in ps.inp.items()})
    for k in ("W9", "DRe", "DRr"):
        a = pd.read_parquet(ps.inp[k])
        if not (_beq(_ns(a["d"]), d) and _beq(_ns(a["t_plus"]), tp) and (k == "W9" or _beq(a["rv"].to_numpy(np.float64), rv))):
            raise SystemExit("%s: d, t_plus (и rv) ≠ rck побитно — отказ" % k)
        out[k] = a["F"].to_numpy(np.float64)
    return out


def require(ps: Paths | None = None) -> dict:
    """Сторож регистрации: id в ALL_TRIALS, ключ S.RG.registered (ids, reg_sha256 = sha REG.json), ADMIT.json admitted = true — до чтения рядов."""
    ps = ps or Paths()
    ids = set(pd.read_csv(ps.trials, comment="#", dtype=str, keep_default_na=False)["id"]) if ps.trials.exists() else set()
    miss = [i for i in IDS if i not in ids]
    k = json.loads(ps.ckpt.read_text(encoding="utf-8")).get(KEY) if ps.ckpt.exists() else None
    bad = ["нет в ALL_TRIALS.csv: %s" % miss] if miss else []
    if not (isinstance(k, dict) and sorted(k.get("ids", [])) == sorted(IDS) and k.get("reg_sha256") == sha(ps.reg) and ps.reg.exists()):
        bad.append("нет ключа %s с ids RG и reg_sha256 = sha REG.json" % KEY)
    try:
        ad = json.loads(ps.admit.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        ad = {}
    if ad.get("admitted") is not True:
        bad.append("нет ADMIT.json с admitted = true")
    elif isinstance(k, dict) and k.get("admit_sha256") != sha(ps.admit):
        bad.append("admit_sha256 ключа ≠ sha ADMIT.json")
    if bad:
        raise SystemExit("RG: " + "; ".join(bad) + " — счёт отказан (регистрация до прогона)")
    return k


def _same(df: pd.DataFrame, p: Path) -> bool:
    return p.exists() and df.equals(pd.read_parquet(p))


def _now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run(root=None, data: dict | None = None, store: dict | None = None) -> dict:
    """require → load → labels → сверки (DX_T4, склад) → build → побитная сверка строк → все проверки до первой записи → tmp + replace. `data`, `store` — подмена загрузчиков (проверки)."""
    ps = Paths(root)
    require(ps)
    D = data if data is not None else load(ps)
    L = labels(D["d"], D["tp"], D["rv"])
    if sha(ps.dx) != DX[1]:
        raise SystemExit("DX_T4.csv: sha256 ≠ CARD — отказ")
    if store is None:
        from models_v2.s18 import wdr_data as WDD
        store = WDD.get()
    bad = dx_bad(L, D["DRe"], D["W9"], ps.dx) + store_bad(D["d"], D["tp"], L["rv_d"], store)
    fr = build(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["DRr"])
    bad += series_bad(fr, D) + [i + ": есть файл с иным содержимым — повторная запись отказана" for i in IDS if ps.series[i].exists() and not _same(fr[i], ps.series[i])]
    if bad:
        raise SystemExit("RG: " + "; ".join(bad) + " — запись отказана до первой записи")
    ps.out.mkdir(parents=True, exist_ok=True)
    new = [i for i in IDS if not ps.series[i].exists()]
    for i in new:
        fr[i].to_parquet(ps.series[i].with_name(ps.series[i].name + ".tmp"), index=False)
    for i in new:
        ps.series[i].with_name(ps.series[i].name + ".tmp").replace(ps.series[i])
    if new or not ps.passport.exists():
        pas = dict(v=V, time_local=_now(), sha256=dict(series={i: sha(ps.series[i]) for i in IDS}, code=sha(Path(__file__)), inputs=D.get("shas", {})))
        tmp = ps.passport.with_name(ps.passport.name + ".tmp")
        tmp.write_text(json.dumps(pas, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ps.passport)
    return dict(written=new, n_top=int(L["top"].sum()), n_active=int((L["top"] & (D["DRe"] != D["W9"])).sum()))


def _synthetic(seed: int = 42100) -> tuple:
    """Нуль W0 над W9 (`wk_syn.null`) и пересчёт DRe, DRr тем же путём `wdr_walk`; реальная RV t⁺ не используется (D['x']['rv'] не читается)."""
    from models_v2.s18 import wdr_walk as DW
    from models_v2.s18 import wk_syn as KS
    D = DW.syn_frame()
    Y = KS.null(D, seed)
    Ds = KS.with_rv(D, Y)
    F = {v: DW.assemble(Ds, v, DW.walk(Ds, v))["F"].to_numpy(np.float64) for v in ("wdre", "wdrr")}
    return dict(d=D["d"], tp=D["tp"], rv=Y, W9=D["F0"], DRe=F["wdre"], DRr=F["wdrr"])


def _snap(ps: Paths) -> dict:
    return {str(p): sha(p) for p in [ps.ckpt, ps.trials, ps.reg, ps.admit, ps.passport, *ps.inp.values(), *ps.series.values()]}


def check(root=None, data: dict | None = None) -> list:
    """Только читает: ряды есть — пересчёт и равенство файлам; нет — синтетика W0 seed 42100. Снимок файлов до и после."""
    ps = Paths(root)
    before, bad = _snap(ps), []
    have = [i for i in IDS if ps.series[i].exists()]
    if have and len(have) < len(IDS):
        bad.append("есть только ряды %s из %s" % (have, list(IDS)))
    else:
        D = data if data is not None else (load(ps) if have else _synthetic())
        fr = build(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["DRr"])
        bad += series_bad(fr, D)
        if have:
            bad += ["%s: файл ≠ пересчёту" % i for i in IDS if not _same(fr[i], ps.series[i])]
        else:
            w = build(D["d"], D["tp"], D["rv"], D["W9"], D["W9"], D["W9"])
            bad += ["вложение: DRe = DRr = W9 → %s ≠ W9" % i for i in IDS if not _beq(w[i]["F"].to_numpy(), D["W9"])]
            bad += [] if _beq(fr["RG-s"]["F"].to_numpy()[:SHIFT], D["W9"][:SHIFT]) else ["RG-s: первые %d строк ≠ W9" % SHIFT]
    return bad + (["проверка не только читает: %s изменён" % k for k, v in _snap(ps).items() if before[k] != v])


def main(a: list) -> int:
    if a == ["--run"]:
        r = run()
        print("записано: %s; «верх» %d дат, из них активных у DRe %d" % (", ".join(r["written"]) or "ничего (уже совпадает)", r["n_top"], r["n_active"]))
        return 0
    if a == ["--check"]:
        bad = check()
        print("\n".join(bad) or "OK: метки, ряды RG-e/RG-r/RG-s и вложения; файлы не тронуты")
        return 1 if bad else 0
    print("использование: --run | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
