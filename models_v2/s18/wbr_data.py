"""W15-BR, склад широты рыночного движения, сохранившегося к закрытию (карточка `docs/otchety/harj_struct/W15/BR/CARD.md`, разд. 3; Ж-300 п. 08).
Статус: DEVELOPMENT / HISTORICAL. Цели t⁺ не читаются: только бары 16 бумаг `prov4.PAPERS` (без SBER и IMOEX) с begin ≤ s 18:40 (`Src().bars`), слоты — `c_data.slot_arrays`,
сессии — канонические сессии SBER `daily.build_daily` с правилом дней IMOEX. По сессии s и бумаге i (окна концов фиксированы до счёта):
- O — open первого присутствующего бара слотов 0…2; C^E — close последнего присутствующего в 15…17 (конец первой трети); C^D — close последнего в 50…52 (закрытие);
  e_i = ln C^E − ln O, l_i = ln C^D − ln C^E, f_i = e_i + l_i; нет бара в окне любого конца — бумага отсутствует (NaN, Д4); день годен при n ≥ 8;
- f_E = mean e_i, f_D = mean f_i; S = sign f_E, S_D = sign f_D; b = mean 1[sign e_i = S ∧ sign f_i = S]; w = mean 1[sign f_i = S_D];
- α_E, α_D = min(|f| / медиана |f| 250 прошлых сессий (≥ 120), 6); b̂ — МНК b ~ [1, α_E, w], ŵ — МНК w ~ [1, α_D] по 250 прошлым сессиям (≥ 120); x_b = b − b̂, x_w = w − ŵ;
- контроль: донор s* — случайный (`default_rng([TAG, ordinal(s)])`) из прошлых s′ ∈ [s − 250, s − 1] с тем же знаком f_E и тем же терцилем α_E (границы — по 250 прошлым дня s);
  поздний вектор донора переносится целиком по 16 бумагам: f^π = e(s) + l(s*); b^π, w^π, b̂^π — тем же кодом; x_p = b^π − b̂^π.
Склад — npz + json `{"v": "wbr-1", code_sha256, bars_sha256, tag, built_at, store_sha256}`; `store_sha` — sha256 массивов.
API: `VERSION`, `OUT`, `SCR`, `TAG`, `ARR`, `PAP`; `ends(LC, LO)`; `prepare(cut)`; `breadth(E, F)`; `amp(f)`; `ols_fit(y, X)`; `donors(fE, aE, days)`; `late_perm(L, dn)`; `features(p)`;
`build_cut(cut)`; `store_sha(st)`; `write(path)`; `load(path)`; `get()`; `selftest() -> list`; `info(st) -> list`.
Запуск: python3 -W ignore -m models_v2.s18.wbr_data --selftest | --write-scratch | --info | --write (после регистрации)"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2 import daily as D
from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import c_data as CD
from models_v2.s18 import rr_data as RR

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/regen/harj_struct/W15/BR/store/wbr_store.npz"     # подкаталог: оценщик берёт *.parquet верхнего уровня как ряды
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/br/wbr_store.npz")
VERSION, TAG = "wbr-1", 84899
MIN_PAP, WIN, MIN_WIN, ACAP = 8, 250, 120, 6.0
START, EARLY, CLOSE = (0, 1, 2), (17, 16, 15), (52, 51, 50)      # окна концов: начало — первый присутствующий, концы — последний присутствующий
PAP = tuple(CD.POOL)
ARR = ("dates", "n", "fE", "fD", "b", "w", "aE", "aD", "bh", "wh", "xb", "xw", "dn", "n_p", "bp", "wp", "bph", "xp")
CODE = ("models_v2/s18/wbr_data.py", "models_v2/s18/c_data.py", "models_v2/daily.py")
PIT_CUT = pd.Timestamp("2022-06-30")


def code_sha() -> str:
    h = hashlib.sha256()
    for p in CODE:
        h.update((ROOT / p).read_bytes())
    return h.hexdigest()


def _pick(A: np.ndarray, cols) -> np.ndarray:
    out = A[:, cols[0]].copy()
    for c in cols[1:]:
        out = np.where(np.isfinite(out), out, A[:, c])
    return out


def ends(LC: np.ndarray, LO: np.ndarray) -> tuple:
    """-> (e, l) по сессиям одной бумаги: O — open первого из слотов 0…2, C^E — close последнего из 15…17, C^D — close последнего из 50…52."""
    o, cE, cD = _pick(LO, START), _pick(LC, EARLY), _pick(LC, CLOSE)
    return cE - o, cD - cE


def prepare(cut=LAST_SESSION, src: Src | None = None) -> dict:
    """Дни `build_daily` (SBER, правило IMOEX); E, L (сессии × 16) по барам ≤ cut 18:40; sha баров."""
    src = src or Src()
    sb = src.bars("SBER", cut)
    dd, _ = D.build_daily(sb, index_days=src.index_days(cut))
    days = pd.DatetimeIndex(dd.index)
    E, L, h = np.full((len(days), len(PAP)), np.nan), np.full((len(days), len(PAP)), np.nan), hashlib.sha256(RR.bars_sha(sb).encode())
    for j, t in enumerate(PAP):
        b = src.bars(t, cut)
        h.update(RR.bars_sha(b).encode())
        LC, LO, _, _ = CD.slot_arrays(b, days)
        E[:, j], L[:, j] = ends(LC, LO)
    return dict(days=days, E=E, L=L, bars_sha=h.hexdigest())


def breadth(E: np.ndarray, F: np.ndarray) -> tuple:
    """-> (n, f_E, f_D, b, w): b — доля поддержавших и удержавших раннее общее движение, w — обычная широта по знаку полного фактора; n < 8 или знак 0 — NaN."""
    ok = np.isfinite(E) & np.isfinite(F)
    n = ok.sum(1)
    good = n >= MIN_PAP
    nz = np.where(good, n, 1)
    fE = np.where(good, np.where(ok, E, 0.0).sum(1) / nz, np.nan)
    fD = np.where(good, np.where(ok, F, 0.0).sum(1) / nz, np.nan)
    S, SD = np.sign(fE)[:, None], np.sign(fD)[:, None]
    b = np.where(good & (S[:, 0] != 0), (ok & (np.sign(E) == S) & (np.sign(F) == S)).sum(1) / nz, np.nan)
    w = np.where(good & (SD[:, 0] != 0), (ok & (np.sign(F) == SD)).sum(1) / nz, np.nan)
    return n, fE, fD, b, w


def amp(f: np.ndarray) -> np.ndarray:
    """α_s = min(|f_s| / медиана |f| по s′ ∈ [s − 250, s − 1] (≥ 120 конечных), 6)."""
    a, out = np.abs(f), np.full(len(f), np.nan)
    for s in range(len(f)):
        w = a[max(0, s - WIN): s]
        w = w[np.isfinite(w)]
        if len(w) >= MIN_WIN and np.isfinite(a[s]):
            out[s] = min(a[s] / float(np.median(w)), ACAP)
    return out


def ols_fit(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """ŷ_s = X_s·β̂_s, β̂_s — МНК y ~ X по s′ ∈ [s − 250, s − 1] со всеми конечными (≥ 120); только прошлое."""
    ok, out = np.isfinite(y) & np.isfinite(X).all(1), np.full(len(y), np.nan)
    for s in range(len(y)):
        if not np.isfinite(X[s]).all():
            continue
        i = np.arange(max(0, s - WIN), s)
        i = i[ok[i]]
        if len(i) >= MIN_WIN:
            out[s] = float(X[s] @ np.linalg.lstsq(X[i], y[i], rcond=None)[0])
    return out


def donors(fE: np.ndarray, aE: np.ndarray, days: pd.DatetimeIndex) -> np.ndarray:
    """Донор позднего участка: s* ∈ [s − 250, s − 1], sign f_E = sign f_E(s) ≠ 0, тот же терциль α_E (границы по прошлым 250 дня s); −1 — нет кандидатов."""
    out = np.full(len(fE), -1)
    sg = np.sign(fE)
    for s in range(len(fE)):
        if not (np.isfinite(aE[s]) and sg[s] != 0):
            continue
        i = np.arange(max(0, s - WIN), s)
        i = i[np.isfinite(aE[i])]
        if len(i) < MIN_WIN:
            continue
        q = np.quantile(aE[i], [1.0 / 3.0, 2.0 / 3.0])
        c = i[(sg[i] == sg[s]) & (np.searchsorted(q, aE[i], side="right") == np.searchsorted(q, aE[s], side="right"))]
        if len(c):
            out[s] = int(c[np.random.default_rng([TAG, days[s].toordinal()]).integers(len(c))])
    return out


def late_perm(L: np.ndarray, dn: np.ndarray) -> np.ndarray:
    """Поздний вектор донора целиком по 16 бумагам (совместное движение внутри участка сохранено); нет донора — NaN."""
    return np.where((dn >= 0)[:, None], L[np.maximum(dn, 0)], np.nan)


def features(p: dict) -> dict:
    E, L = p["E"], p["L"]
    n, fE, fD, b, w = breadth(E, E + L)
    aE, aD = amp(fE), amp(fD)
    bh, wh = ols_fit(b, np.column_stack([np.ones(len(b)), aE, w])), ols_fit(w, np.column_stack([np.ones(len(w)), aD]))
    dn = donors(fE, aE, p["days"])
    n_p, _, _, bp, wp = breadth(E, E + late_perm(L, dn))
    bph = ols_fit(bp, np.column_stack([np.ones(len(bp)), aE, wp]))
    return dict(dates=p["days"].to_numpy("datetime64[ns]"), n=n, fE=fE, fD=fD, b=b, w=w, aE=aE, aD=aD, bh=bh, wh=wh, xb=b - bh, xw=w - wh, dn=dn, n_p=n_p, bp=bp, wp=wp,
                bph=bph, xp=bp - bph)


def build_cut(cut=LAST_SESSION) -> tuple:
    p = prepare(cut)
    return features(p), p


def store_sha(st: dict) -> str:
    h = hashlib.sha256()
    for k in ARR:
        h.update(np.ascontiguousarray(np.asarray(st[k])).tobytes())
    return h.hexdigest()


def _meta(st: dict, p: dict) -> dict:
    return dict(v=VERSION, code_sha256=code_sha(), bars_sha256=p["bars_sha"], tag=TAG, store_sha256=store_sha(st), built_at=datetime.datetime.now().isoformat(timespec="seconds"))


def write(path: Path) -> dict:
    if path.exists():
        raise SystemExit("%s существует — перезапись отказана (новая версия — новый файл)" % path)
    st, p = build_cut()
    md = _meta(st, p)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_name(path.stem + ".tmp.npz"), meta=np.array(json.dumps(md)), **{k: st[k] for k in ARR})      # временный файл рядом, затем атомарная замена
    path.with_name(path.stem + ".tmp.npz").replace(path)
    return st


def load(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    md = json.loads(str(z["meta"]))
    if md.get("v") != VERSION or md.get("code_sha256") != code_sha() or md.get("tag") != TAG:
        raise SystemExit("wbr_store %s: версия / код / TAG ≠ текущим — пересобрать" % path)
    st = {k: z[k] for k in ARR}
    if store_sha(st) != md.get("store_sha256"):
        raise SystemExit("wbr_store %s: sha массивов ≠ записанному — отказ" % path)
    st["dates"] = pd.DatetimeIndex(st["dates"])
    st["meta"], st["path"] = md, str(path)
    return st


def get() -> dict:
    """OUT (после регистрации) → SCR (разработка; устаревший — пропускается) → сборка в памяти тем же кодом. sha массивов сверяет проход (`wbr_walk.STORE_SHA`)."""
    if OUT.exists():
        return load(OUT)
    if SCR.exists():
        try:
            return load(SCR)
        except SystemExit as e:
            print("wbr_store: %s — сборка в памяти" % e)
    st, p = build_cut()
    st["meta"] = _meta(st, p)
    st["dates"], st["path"] = pd.DatetimeIndex(st["dates"]), "память"
    return st


def selftest() -> list:
    """Тождества склада на рабочем пути и PIT: доли ∈ [0; 1]; донор строго раньше s, тот же знак и терциль; поздний вектор донора перенесён по 16 бумагам побитно,
    ранний участок не меняется; f = e + l против ln C^D − ln O; мутант «поздние участки бумаг переставлены по отдельности» ловится; сборка по барам ≤ PIT_CUT — те же признаки."""
    p = prepare(LAST_SESSION)
    st, bad = features(p), []
    for k in ("b", "w", "bp", "wp"):
        v = st[k][np.isfinite(st[k])]
        bad += [] if ((v >= 0) & (v <= 1)).all() else ["%s вне [0; 1]" % k]
    dn, s_all = st["dn"], np.arange(len(st["dn"]))
    has = dn >= 0
    bad += [] if (dn[has] < s_all[has]).all() and (dn[has] >= s_all[has] - WIN).all() else ["донор не из [s − 250, s − 1]"]
    sgn = np.sign(st["fE"])
    bad += [] if (sgn[dn[has]] == sgn[has]).all() else ["знак f_E донора ≠ знаку дня"]
    ncls = 0
    for s in s_all[has][::17]:
        i = np.arange(max(0, s - WIN), s)
        i = i[np.isfinite(st["aE"][i])]
        q = np.quantile(st["aE"][i], [1.0 / 3.0, 2.0 / 3.0])
        ncls += int(np.searchsorted(q, st["aE"][dn[s]], side="right") != np.searchsorted(q, st["aE"][s], side="right"))
    bad += [] if ncls == 0 else ["терциль α_E донора ≠ терцилю дня (%d)" % ncls]
    Lp = late_perm(p["L"], dn)
    vec = all(Lp[s].tobytes() == p["L"][dn[s]].tobytes() for s in s_all[has])
    n2, fE2, _, _, _ = breadth(p["E"], p["E"] + Lp)      # ранний участок дня s не меняется: f_E переставленного дня = f_E по тем же бумагам реального e
    okj = np.isfinite(p["E"]) & np.isfinite(p["E"] + Lp)
    fE3 = np.where(n2 >= MIN_PAP, np.where(okj, p["E"], 0.0).sum(1) / np.where(n2 >= MIN_PAP, n2, 1), np.nan)
    early = np.array_equal(fE2, fE3, equal_nan=True)
    rng = np.random.default_rng([TAG, 0])      # поток мутанта проверки (порядковый 0 — не дата), не шум миров
    Lm = Lp.copy()
    for j in range(Lm.shape[1]):      # мутант: поздние участки каждой бумаги — от своего донора (совместное движение разрушено)
        Lm[has, j] = p["L"][rng.permutation(dn[has]), j]
    mut = sum(Lm[s].tobytes() != p["L"][dn[s]].tobytes() for s in s_all[has])
    print("selftest: сессий %d, с донором %d; поздний вектор донора по 16 бумагам побитно: %s; ранний участок не меняется: %s; мутант «участки бумаг по отдельности» — несовпадений %d (> 0)"
          % (len(s_all), int(has.sum()), vec, early, mut))
    bad += [] if vec and early and mut > 0 else ["перенос позднего участка не целиком или проверка слепа"]
    src = Src()
    dev, ndev = 0.0, 0
    for j, t in enumerate(PAP[:4]):
        LC, LO, _, _ = CD.slot_arrays(src.bars(t, LAST_SESSION), p["days"])
        o, cD = _pick(LO, START), _pick(LC, CLOSE)
        f, g = p["E"][:, j] + p["L"][:, j], cD - o
        ok = np.isfinite(f) & np.isfinite(g)
        dev, ndev = max(dev, float(np.max(np.abs(f[ok] - g[ok])))), ndev + int((np.sign(f[ok]) != np.sign(g[ok])).sum())
    print("selftest: f = e + l против ln C^D − ln O (4 бумаги): max |Δ| %.1e (допуск 1e-12), различий знака %d" % (dev, ndev))
    bad += [] if dev <= 1e-12 else ["f ≠ ln C^D − ln O"]
    pc = prepare(PIT_CUT, src)
    sc = features(pc)
    m = len(pc["days"])
    same = pc["days"].equals(p["days"][:m]) and all(np.asarray(sc[k])[:m].tobytes() == np.asarray(st[k])[:m].tobytes() for k in ARR if k != "dates")
    print("selftest: PIT склада — сборка по барам ≤ %s 18:40 даёт те же %d массивов на %d сессиях побитно: %s" % (PIT_CUT.date(), len(ARR) - 1, m, same))
    return bad + ([] if same else ["PIT склада: признаки сессий ≤ cut зависят от баров после cut"])


def info(st: dict) -> list:
    from models_v2.s18 import wf_data as WFD
    x = pd.read_parquet(WFD.RCK, columns=["d"])
    pos = st["dates"].get_indexer(pd.DatetimeIndex(x["d"]))
    bad = [] if (pos >= 0).all() else ["день d пары вне склада (%d)" % int((pos < 0).sum())]
    X = np.column_stack([st["xb"], st["xp"], st["xw"]])[pos]
    fin = np.isfinite(X).all(1)
    print("%s: сессий %d (%s…%s), v %s, код %s…, TAG %d, sha массивов %s" % (st["path"], len(st["n"]), st["dates"][0].date(), st["dates"][-1].date(), st["meta"]["v"],
                                                                             st["meta"]["code_sha256"][:12], st["meta"]["tag"], st["meta"]["store_sha256"]))
    print("дни d D_M: %d; без любого из x_b, x_p, x_w: %d (%s); n бумаг на D_M: min %d, медиана %.0f; с донором %d"
          % (len(pos), int((~fin).sum()), [str(pd.Timestamp(d).date()) for d in st["dates"][pos][~fin]][:6], int(st["n"][pos].min()), float(np.median(st["n"][pos])), int((st["dn"][pos] >= 0).sum())))
    for k in ("b", "w", "bp", "aE", "xb", "xp", "xw"):
        v = st[k][pos][fin]
        print("  %s на D_M: P1/P25/P50/P75/P99 %s; среднее %.4f, sd %.4f" % (k, np.round(np.percentile(v, [1, 25, 50, 75, 99]), 4).tolist(), v.mean(), v.std(ddof=1)))
    c = np.corrcoef(X[fin].T)
    print("corr(x_b, x_p) %.3f, corr(x_b, x_w) %.3f, corr(x_p, x_w) %.3f; corr(b, w) %.3f" % (c[0, 1], c[0, 2], c[1, 2], float(np.corrcoef(st["b"][pos][fin], st["w"][pos][fin])[0, 1])))
    return bad + coverage(st["dates"][pos])


def coverage(dm: pd.DatetimeIndex) -> list:
    """Последний бар и пропуски на днях d D_M (только бары): время начала последнего бара основной сессии в отборе, слот закрытия 52 / 51 / 50, доля отсутствий бумаги."""
    src, days, rows, bad = Src(), None, [], []
    sb = src.bars("SBER", LAST_SESSION)
    days = pd.DatetimeIndex(D.build_daily(sb, index_days=src.index_days(LAST_SESSION))[0].index)
    di = days.get_indexer(dm)
    for t in PAP:
        b = src.bars(t, LAST_SESSION)
        m = D.main_session(b)
        LC, LO, nd, no = CD.slot_arrays(b, days)
        sl = np.select([np.isfinite(LC[di, 52]), np.isfinite(LC[di, 51]), np.isfinite(LC[di, 50])], [52, 51, 50], -1)
        e, l = ends(LC[di], LO[di])
        rows.append("%s: последний бар осн. сессии %s; закрытие слот 52/51/50/нет %d/%d/%d/%d; бумага отсутствует %d из %d; дублей %d, вне сетки %d"
                    % (t, m["begin"].dt.strftime("%H:%M").max(), (sl == 52).sum(), (sl == 51).sum(), (sl == 50).sum(), (sl < 0).sum(), int((~(np.isfinite(e) & np.isfinite(l))).sum()), len(di), nd, no))
        bad += [] if m["begin"].dt.strftime("%H:%M").max() <= "18:40" and (b["begin"] <= LAST_SESSION + pd.Timedelta(hours=18, minutes=40)).all() else ["%s: бар позже 18:40" % t]
    print("coverage (дни d D_M):\n  " + "\n  ".join(rows))
    return bad


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        b = selftest()
        print("selftest: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    elif "--write-scratch" in sys.argv:
        print("записано %d сессий в %s" % (len(write(SCR)["n"]), SCR))
    elif "--write" in sys.argv:
        from models_v2.s18 import w1_reg
        w1_reg.require("BR", "W15-BR1")
        print("записано %d сессий в %s" % (len(write(OUT)["n"]), OUT))
    elif "--info" in sys.argv:
        b = info(get())
        print("--info: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        raise SystemExit("укажите --selftest, --write-scratch, --info или --write")
