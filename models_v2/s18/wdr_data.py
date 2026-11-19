"""W15-DR, склад геометрии дневного диапазона (карточка `docs/otchety/harj_struct/W15/DR/CARD.md`, разд. 2–3; Ж-300 п. 01).
Статус: DEVELOPMENT / HISTORICAL. Цели t⁺ не читаются: только бары SBER M10 ≤ s 18:40 (`Src().bars`), дни — `daily.build_daily` (правило дней IMOEX, как `wk_data`).
По сессии s (бары основной сессии 10:00…18:40 в порядке begin, k = 1…K):
- r_k — `daily.intraday_returns` (через `wa_data.bars_table`: Σ 1e4·r² = RV побитно); опора q_1 = ln O_1, q_k = ln C_{k−1} (k ≥ 2);
- единица бара k: (o_k, r_k, a_k, b_k) = (ln O_k − q_k, r_k, ln H_k − q_k, ln L_k − q_k), o_1 := 0 (ночной разрыв в Y не входит); внутрибарный разрыв O_k − C_{k−1} и экстремумы
  бара едут вместе с баром; пропущенный слот отдельной единицы не даёт (приращение — в r следующего бара, как в Y); слоты не переставляются и в D не участвуют;
- D_s = 1e4·[ln(max_k H_k / min_k L_k)]² — по ценам;
- перестановка: бар 1 на месте, единицы баров 2…K в порядке π (`default_rng([TAG, s.toordinal()])`, R перестановок одним вызовом `permuted`), сборка пути в логарифмах:
  C'_1 = r_1, H'_1 = a_1, L'_1 = b_1; для j ≥ 2: ref_j = C'_{j−1}, H'_j = ref_j + a_{π(j)}, L'_j = ref_j + b_{π(j)}, C'_j = ref_j + r_{π(j)}; D^π = 1e4·(max H' − min L')²;
- E_s = mean_π D^π (R = 1000), se_s = sd_π D^π / √R (шум Монте-Карло — печать); признаки u = (D − E)/RV, dr = D/RV, er = E/RV.
Склад — npz + json `{"v": "wdr-1", code_sha256, bars_sha256, tag, R, built_at}`; читатель отказывает при другой версии или sha кода; `store_sha` — sha256 массивов.
API: `VERSION`, `OUT`, `SCR`, `TAG`, `R`, `ARR`; `prepare(bars, index_days) -> dict`; `day_units(p, i)`; `perm_idx(day, K)`; `path(un, idx)`; `build(bars, index_days) -> dict`;
`build_cut(cut)`; `store_sha(st)`; `write(path)`; `load(path)`; `get()` (OUT → SCR → сборка в памяти); `selftest() -> list`; `info(st) -> list`.
Запуск: python3 -W ignore -m models_v2.s18.wdr_data --selftest | --write-scratch | --info | --write (после регистрации)"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2 import daily as D
from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import rr_data as RR
from models_v2.s18 import wa_data as WA

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/regen/harj_struct/W15/DR/store/wdr_store.npz"     # подкаталог: оценщик берёт *.parquet верхнего уровня как ряды
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/dr/wdr_store.npz")
VERSION, TAG, R = "wdr-1", 84199, 1000
TOL_RV, TOL_ID, TOL_BAR = 1e-12, 1e-10, 1e-15
ARR = ("dates", "rv", "K", "D", "E", "se", "u", "dr", "er")
CODE = ("models_v2/s18/wdr_data.py", "models_v2/s18/wa_data.py", "models_v2/daily.py")
PIT_CUT = pd.Timestamp("2022-06-30")


def code_sha() -> str:
    h = hashlib.sha256()
    for p in CODE:
        h.update((ROOT / p).read_bytes())
    return h.hexdigest()


def prepare(bars: pd.DataFrame, index_days) -> dict:
    """Дни `build_daily`, r (`wa_data.bars_table`, Σ 1e4·r² = RV побитно) и ln O, H, L, C тех же баров в том же порядке; границы сессий."""
    dd, _ = D.build_daily(bars, index_days)
    t = WA.bars_table(bars, dd)
    m = D.main_session(bars).sort_values("begin").reset_index(drop=True)
    m = m[m["begin"].dt.normalize().isin(dd.index)].reset_index(drop=True)
    if len(m) != len(t) or not np.array_equal(m["begin"].dt.normalize().to_numpy("datetime64[ns]"), t["date"].to_numpy("datetime64[ns]")):
        raise SystemExit("wdr: бары OHLC ≠ барам r (порядок или состав) — отказ")
    px = m[["open", "high", "low", "close"]].to_numpy(float)
    if not (np.isfinite(px).all() and (px > 0).all() and (px[:, 1] >= px[:, [0, 3]].max(1)).all() and (px[:, 2] <= px[:, [0, 3]].min(1)).all()):
        raise SystemExit("wdr: OHLC не конечны, ≤ 0 или H < max(O, C) / L > min(O, C) — отказ")
    days = pd.DatetimeIndex(dd.index)
    i = days.get_indexer(pd.DatetimeIndex(t["date"]))
    st = np.searchsorted(i, np.arange(len(days) + 1))
    return dict(days=days, rv=dd["rv"].to_numpy(float), K=dd["n_bars"].to_numpy(int), r=t["r"].to_numpy(float), px=px, lp=np.log(px), st=st, begin=m["begin"])


def day_units(p: dict, s: int) -> tuple:
    """-> (o, r, a, b) единиц баров сессии s (опора q_1 = ln O_1, q_k = ln C_{k−1}); o_1 := 0."""
    a0, a1 = p["st"][s], p["st"][s + 1]
    lp, r = p["lp"][a0:a1], p["r"][a0:a1]
    q = np.r_[lp[0, 0], lp[:-1, 3]]
    o, a, b = lp[:, 0] - q, lp[:, 1] - q, lp[:, 2] - q
    o[0] = 0.0
    return o, r.copy(), a, b


def perm_idx(day: pd.Timestamp, K: int, n: int = R) -> np.ndarray:
    """(n, K) индексы единиц: столбец 0 — бар 1 на месте, столбцы 1…K−1 — перестановка {1…K−1} (поток `default_rng([TAG, ordinal])`)."""
    rng = np.random.default_rng([TAG, pd.Timestamp(day).toordinal()])
    rest = rng.permuted(np.tile(np.arange(1, K), (n, 1)), axis=1) if K > 1 else np.zeros((n, 0), int)
    return np.hstack([np.zeros((n, 1), int), rest])


def path(un: tuple, idx: np.ndarray) -> tuple:
    """Сборка пути в логарифмах относительно ln O_1 по строкам idx (n, K) -> (O', H', L', C') формы (n, K)."""
    o, r, a, b = un
    C = r[idx[:, :1]] + np.hstack([np.zeros((len(idx), 1)), np.cumsum(r[idx[:, 1:]], axis=1)])
    ref = np.hstack([np.zeros((len(idx), 1)), C[:, :-1]])
    return ref + o[idx], ref + a[idx], ref + b[idx], C


def d_of(H: np.ndarray, L: np.ndarray) -> np.ndarray:
    return D.SCALE * (H.max(1) - L.min(1)) ** 2


def build_prep(p: dict, sessions=None) -> dict:
    n = len(p["days"])
    Dd, E, se = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for s in (range(n) if sessions is None else sessions):
        a0, a1 = p["st"][s], p["st"][s + 1]
        Dd[s] = D.SCALE * np.log(p["px"][a0:a1, 1].max() / p["px"][a0:a1, 2].min()) ** 2
        un = day_units(p, s)
        _, H, L, _ = path(un, perm_idx(p["days"][s], a1 - a0))
        dp = d_of(H, L)
        E[s], se[s] = float(dp.mean()), float(dp.std(ddof=1) / np.sqrt(R))
    rv = p["rv"]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = dict(dates=p["days"].to_numpy("datetime64[ns]"), rv=rv, K=p["K"], D=Dd, E=E, se=se, u=(Dd - E) / rv, dr=Dd / rv, er=E / rv)
    for k in ("u", "dr", "er"):
        out[k] = np.where(np.isfinite(out[k]), out[k], np.nan)
    return out


def build(bars: pd.DataFrame, index_days) -> dict:
    return build_prep(prepare(bars, index_days))


def build_cut(cut=LAST_SESSION) -> tuple:
    src = Src()
    b = src.bars("SBER", cut)
    return build(b, src.index_days(cut)), b


def store_sha(st: dict) -> str:
    h = hashlib.sha256()
    for k in ARR:
        h.update(np.ascontiguousarray(np.asarray(st[k])).tobytes())
    return h.hexdigest()


def write(path: Path) -> dict:
    if path.exists():
        raise SystemExit("%s существует — перезапись отказана (новая версия — новый файл)" % path)
    st, b = build_cut()
    md = dict(v=VERSION, code_sha256=code_sha(), bars_sha256=RR.bars_sha(b), tag=TAG, R=R, store_sha256=store_sha(st), built_at=datetime.datetime.now().isoformat(timespec="seconds"))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_name(path.stem + ".tmp.npz"), meta=np.array(json.dumps(md)), **{k: st[k] for k in ARR})      # временный файл рядом, затем атомарная замена
    path.with_name(path.stem + ".tmp.npz").replace(path)
    return st


def load(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    md = json.loads(str(z["meta"]))
    if md.get("v") != VERSION or md.get("code_sha256") != code_sha() or md.get("tag") != TAG or md.get("R") != R:
        raise SystemExit("wdr_store %s: версия / код / TAG / R ≠ текущим — пересобрать" % path)
    st = {k: z[k] for k in ARR}
    if store_sha(st) != md.get("store_sha256"):
        raise SystemExit("wdr_store %s: sha массивов ≠ записанному — отказ" % path)
    st["dates"] = pd.DatetimeIndex(st["dates"])
    st["meta"], st["path"] = md, str(path)
    return st


def get() -> dict:
    """OUT (после регистрации; иная версия — отказ) → SCR (разработка; устаревший — пропускается) → сборка в памяти тем же кодом. sha массивов сверяет проход (`wdr_walk.STORE_SHA`)."""
    if OUT.exists():
        return load(OUT)
    if SCR.exists():
        try:
            return load(SCR)
        except SystemExit as e:
            print("wdr_store: %s — сборка в памяти" % e)
    st, b = build_cut()
    st["dates"] = pd.DatetimeIndex(st["dates"])
    st["meta"] = dict(v=VERSION, code_sha256=code_sha(), bars_sha256=RR.bars_sha(b), tag=TAG, R=R, store_sha256=store_sha(st))
    st["path"] = "память"
    return st


def selftest(days_step: int = 13, n_perm: int = 3) -> list:
    """Тождества перестановки на рабочем пути (каждая days_step-я сессия, n_perm перестановок) и PIT склада."""
    src = Src()
    b = src.bars("SBER", LAST_SESSION)
    p = prepare(b, src.index_days(LAST_SESSION))
    bad, nd, worst_rv, worst_id, worst_bar, mut_bad, mut_d = [], 0, 0.0, 0.0, 0.0, 0, 0
    for s in range(0, len(p["days"]), days_step):
        a0, a1 = p["st"][s], p["st"][s + 1]
        un = day_units(p, s)
        o, r, a, bb = un
        idx = perm_idx(p["days"][s], a1 - a0)[:n_perm]
        ident = np.arange(a1 - a0)[None, :]
        _, Hi, Li, _ = path(un, ident)
        d_px = D.SCALE * np.log(p["px"][a0:a1, 1].max() / p["px"][a0:a1, 2].min()) ** 2
        worst_id = max(worst_id, abs(float(d_of(Hi, Li)[0]) / d_px - 1.0))
        O, H, L, C = path(un, idx)
        lo0 = p["lp"][a0, 0]
        for j in range(len(idx)):
            if np.sort(r[idx[j]]).tobytes() != np.sort(r).tobytes() or math.fsum(r[idx[j]] ** 2) != math.fsum(r ** 2):
                bad.append("%s: набор r или fsum r² ≠ после перестановки" % p["days"][s].date())
            worst_bar = max(worst_bar, float(np.max(np.maximum(O[j], C[j]) - H[j])), float(np.max(L[j] - np.minimum(O[j], C[j]))))
            bars = pd.DataFrame({"begin": p["begin"].iloc[a0:a1].to_numpy(), "open": np.exp(lo0 + O[j]), "high": np.exp(lo0 + H[j]), "low": np.exp(lo0 + L[j]),
                                 "close": np.exp(lo0 + C[j])})
            rv2 = float((D.intraday_returns(bars)["r"] ** 2).sum() * D.SCALE)
            worst_rv = max(worst_rv, abs(rv2 / p["rv"][s] - 1.0))
        mutO, mutH, mutL, mutC = path((o, r[idx[0]], a, bb), np.tile(np.arange(a1 - a0), (1, 1)))      # мутант: r переставлены, экстремумы оставлены на месте
        mut_bad += int(bool((mutH[0] < np.maximum(mutO[0], mutC[0]) - 1e-12).any() or (mutL[0] > np.minimum(mutO[0], mutC[0]) + 1e-12).any()))
        mut_d += int(abs(float(d_of(mutH, mutL)[0]) - float(d_of(H[:1], L[:1])[0])) > 1e-12 * d_px)
        nd += 1
    print("selftest: сессий %d (каждая %d-я), перестановок на сессию %d: набор r и fsum r² побитно — нарушений %d; RV рабочим кодом по собранным ценам: max отн. %.1e (допуск %.0e); "
          "согласованность баров max %.1e (допуск %.0e); тождественная перестановка: D = D по ценам, max отн. %.1e (допуск %.0e)"
          % (nd, days_step, n_perm, len(bad), worst_rv, TOL_RV, worst_bar, TOL_BAR, worst_id, TOL_ID))
    print("selftest: мутант «экстремумы не перенесены с баром» — несогласованные бары в %d из %d сессий, D иное в %d из %d (обязаны быть > 0)" % (mut_bad, nd, mut_d, nd))
    bad += [] if worst_rv <= TOL_RV else ["RV после сборки ≠ RV (%.1e)" % worst_rv]
    bad += [] if worst_bar <= TOL_BAR else ["бар после сборки несогласован (%.1e)" % worst_bar]
    bad += [] if worst_id <= TOL_ID else ["тождественная перестановка: D ≠ D по ценам (%.1e)" % worst_id]
    bad += [] if mut_bad > 0 and mut_d > 0 else ["проверка слепа к мутанту «экстремумы не перенесены»"]
    full = build_prep(p, range(0, len(p["days"]), days_step))
    bc = src.bars("SBER", PIT_CUT)
    pc = prepare(bc, src.index_days(PIT_CUT))
    sel = [s for s in range(0, len(pc["days"]), days_step)]
    cut = build_prep(pc, sel)
    same = pc["days"].equals(p["days"][: len(pc["days"])]) and all(np.asarray(cut[k])[sel].tobytes() == np.asarray(full[k])[sel].tobytes() for k in ("rv", "K", "D", "E", "se", "u", "dr", "er"))
    print("selftest: PIT склада — сборка по барам ≤ %s 18:40 даёт те же D, E, se, u, dr, er на %d сессиях ≤ cut побитно: %s" % (PIT_CUT.date(), len(sel), same))
    return bad + ([] if same else ["PIT склада: признаки сессий ≤ cut зависят от баров после cut"])


def info(st: dict) -> list:
    from models_v2.s18 import wf_data as WFD
    x = pd.read_parquet(WFD.RCK, columns=["d", "t_plus"])
    pos = st["dates"].get_indexer(pd.DatetimeIndex(x["d"]))
    bad = [] if (pos >= 0).all() else ["день d пары вне склада (%d)" % int((pos < 0).sum())]
    X = np.column_stack([st["u"], st["dr"], st["er"]])[pos]
    nf = int((~np.isfinite(X).all(1)).sum())
    bad += [] if nf == 0 else ["дни D_M без признака: %d" % nf]
    q = np.percentile(X, [1, 25, 50, 75, 99], axis=0)
    rel = st["se"][pos] / st["E"][pos]
    c = np.corrcoef(X.T)
    print("%s: сессий %d (%s…%s), v %s, код %s…, R %d, TAG %d, sha массивов %s"
          % (st["path"], len(st["K"]), st["dates"][0].date(), st["dates"][-1].date(), st["meta"]["v"], st["meta"]["code_sha256"][:12], st["meta"]["R"], st["meta"]["tag"], st["meta"]["store_sha256"]))
    print("дни d D_M: %d, без признака %d; P1/P25/P50/P75/P99 u: %s; dr = D/RV: %s; er = E/RV: %s" % (len(pos), nf, np.round(q[:, 0], 4).tolist(), np.round(q[:, 1], 4).tolist(), np.round(q[:, 2], 4).tolist()))
    print("шум Монте-Карло E: se/E медиана %.4f, max %.4f; sd u %.4f, медиана se/RV %.4f; corr(u, dr) %.3f, corr(u, er) %.3f, corr(dr, er) %.3f; доля u > 0: %.3f"
          % (np.median(rel), rel.max(), X[:, 0].std(ddof=1), np.median(st["se"][pos] / st["rv"][pos]), c[0, 1], c[0, 2], c[1, 2], float((X[:, 0] > 0).mean())))
    return bad


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        b = selftest()
        print("selftest: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    elif "--write-scratch" in sys.argv:
        print("записано %d сессий в %s" % (len(write(SCR)["K"]), SCR))
    elif "--write" in sys.argv:
        from models_v2.s18 import w1_reg
        w1_reg.require("DR", "W15-DR1")
        print("записано %d сессий в %s" % (len(write(OUT)["K"]), OUT))
    elif "--info" in sys.argv:
        b = info(get())
        print("--info: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        raise SystemExit("укажите --selftest, --write-scratch, --info или --write")
