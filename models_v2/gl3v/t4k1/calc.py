"""Р8-K1: счёт ступени S-K1 — ряды, контроли, перестановки, справочные «модель + K1». Реестра и диска здесь нет; вызывается из `run` после сторожа регистрации.

`compute(h, scope)`: на ключе базы (main) — g² пяти вариантов (K1, K1v, K1m1, K1p1, K1p), ряды ln F слоем `layer.apply`, оценки (М17, D1) по `t4c2.final.scores`; перестановки C2k и CTk (19 seed, в решение не входят);
простая версия (K1s); справочно «модель + K1» по зёрнам (потери усредняются, № 221). Вложение: пустой набор событий → ряд = база побитно (`SpecMismatch` иначе). Отказ по построению: строк t⁺ = гэп меньше `ladder.MIN_ROWS` → `executed = False`.
Календарь, закрытия и события берутся для scope (`inp`): на dev календарь dev (MGNT 2021-12-31 вне календаря — раскрыто, правило не меняется), на full — календарь full."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t4c2 import final as FN
from models_v2.gl3v.t4k1 import ctl as C, events as E, inp, ladder as LD, layer as L

VARIANTS = ("K1", "K1v", "K1m1", "K1p1", "K1p")


class SpecMismatch(Exception):
    """Вложение (пустой набор → база побитно) или тождество не выполнено."""


def scope_inputs(scope: str) -> dict:
    """События (строгий набор и свод как есть) с датами гэпа по календарю scope, календари, закрытия."""
    cal = inp.calendar(scope)
    return dict(cal=cal, cal_t=inp.cal_by_ticker(scope), strict=E.with_gap(E.load(True), cal), all=E.with_gap(E.load(False), cal), close=inp.closes(scope))


def g2_variants(key: pd.DataFrame, X: dict) -> dict:
    """g² по строкам ключа для пяти вариантов (контроли сдвигают дату гэпа или событие целиком, величина g² та же)."""
    kk, cl = key[["date", "ticker", "tp"]].reset_index(drop=True), X["close"]
    return {"K1": E.g2_rows(kk, X["strict"], cl), "K1v": E.g2_rows(kk, X["all"], cl),
            "K1m1": E.g2_rows(kk, C.shift_gap(X["strict"], X["cal"], -1), cl), "K1p1": E.g2_rows(kk, C.shift_gap(X["strict"], X["cal"], +1), cl),
            "K1p": E.g2_rows(kk, C.placebo(X["strict"], X["cal_t"]), cl)}


def series_of(lb0: np.ndarray, g2: dict) -> dict:
    return {k: L.apply(lb0, g2[k]) for k in g2}


def embedding_ok(lb0: np.ndarray) -> float:
    """Вложение: пустой набор событий (g² ≡ 0) даёт ряд базы побитно; возвращает max|Δ| (0 — норма)."""
    s = L.apply(lb0, np.zeros(len(lb0)))
    if not np.array_equal(s.view(np.int64), np.asarray(lb0, float).view(np.int64)):
        raise SpecMismatch("вложение: без событий ряд ≠ базе побитно")
    return float(np.abs(s - lb0).max())


def perm_control(key: pd.DataFrame, lb0: np.ndarray, X: dict, kind: str, f_m17: float, n: int = LD.N_PERM, strict: bool = True) -> dict:
    """C2k / CTk: n перестановок (seed 1…n), слой над той же базой; p по М17 (решение рядом не входит) и по D1."""
    kk, cl, m, d = key[["date", "ticker", "tp"]].reset_index(drop=True), X["close"], [], []
    for sd in range(1, n + 1):
        ev = C.permute_year(X["strict"], X["cal_t"], sd) if kind == "C2k" else C.permute_tickers(X["strict"], cl, X["cal"], sd)
        s = FN.scores(key, L.apply(lb0, E.g2_rows(kk, ev, cl)), strict)
        m.append(s["m17"])
        d.append(s["d1"])
    return dict(kind=kind, seeds=list(range(1, n + 1)), m17_perm=m, d1_perm=d, p=C.p_perm(m, f_m17), n=n)


def d1_of_q(key: pd.DataFrame, q: np.ndarray, years) -> float:
    """D1: среднее годовых средних потерь (внутри года — пул строк) по годам `years` (год — по дате строки)."""
    y = pd.to_datetime(key["date"]).dt.year.to_numpy()
    s = pd.Series(q).groupby(y).mean()
    return float(s.loc[[v for v in years if v in s.index]].mean())


def ref_model(h: int, name: str, key: pd.DataFrame, g2k1: np.ndarray, scope: str, years) -> dict:
    """Справочно «модель + K1»: слой над точной версией модели (каждое зерно), потери усредняются по зёрнам."""
    fs, bid = inp.model_frames(h, name, key, scope)
    y = key["y"].to_numpy(float)
    q0 = np.mean([evalq.qlike(y, f) for f in fs], axis=0)
    q1 = np.mean([evalq.qlike(y, f + g2k1) for f in fs], axis=0)
    t = key["ticker"].to_numpy()
    m = lambda q: float(pd.Series(q).groupby(t).mean().mean())  # noqa: E731
    return dict(name=name, series_id=bid, fs=fs, lnf0=[np.log(f) for f in fs], lnf=[L.apply(np.log(f), g2k1) for f in fs], m17_base=m(q0), m17=m(q1),
                d1_base=d1_of_q(key, q0, years), d1=d1_of_q(key, q1, years))


def strongest(refs: dict) -> str:
    """Сильнейшая самостоятельная — наименьший М17 базы (без K1) среди точных версий."""
    return min(refs, key=lambda k: refs[k]["m17_base"])


def compute_full(h: int, name: str, log=print) -> dict:
    """Full принятого h: ряд K1 над базой main и справочный «модель + K1» для сильнейшей точной `name` (выбрана на dev); календарь, события и закрытия — full. Оценки и значимость — в отчёте."""
    inp.pin_check(tuple(f for b, f, _ in inp.BASES[h]))
    main = inp.base_ids(h, "main")[0]
    key = inp.base_key(h, main, "full")
    X = scope_inputs("full")
    g2 = E.g2_rows(key[["date", "ticker", "tp"]].reset_index(drop=True), X["strict"], X["close"])
    lb0 = key["lb0"].to_numpy(float)
    embedding_ok(lb0)
    u = dict(h=h, scope="full", base=main, key=key, g2=g2, lnf=L.apply(lb0, g2), n_rows=L.n_rows(g2), n_events=len(X["strict"]), ref=ref_model(h, name, key, g2, "full", tuple(range(2017, 2026))), name=name)
    log(f"h{h} full: база {main}, строк t⁺ = гэп {u['n_rows']}, справочно {name}")
    return u


def compute(h: int, scope: str = "dev", strict: bool = True, with_perm: bool = True, with_refs: bool = True, log=print) -> dict:
    """Единица h dev: ряды K1 и контроли над базой main, K1s над простой, перестановки, справочные модели. Читает входы (PIN), ничего не пишет."""
    if scope != "dev":
        raise ValueError("compute — dev; full — compute_full")
    inp.pin_check(tuple(f for b, f, _ in inp.BASES[h]))
    main = inp.base_ids(h, "main")[0]
    key = inp.base_key(h, main, scope)
    inp.check_expected(h, main, key)
    X = scope_inputs(scope)
    g2 = g2_variants(key, X)
    lb0 = key["lb0"].to_numpy(float)
    emb = embedding_ok(lb0)
    ser = series_of(lb0, g2)
    years = inp.D1.DEV_YEARS
    sc = {"B0": FN.scores(key, lb0, strict)} | {k: FN.scores(key, v, strict) for k, v in ser.items()}
    n_rows = {k: L.n_rows(v) for k, v in g2.items()}
    u = dict(h=h, scope=scope, base=main, key=key, g2=g2, ser=ser, scores=sc, n_rows=n_rows, n_events={"strict": len(X["strict"]), "all": len(X["all"])}, emb=emb, years=list(years),
             executed=n_rows["K1"] >= LD.MIN_ROWS, simple=None, refs={}, perm={}, strongest=None)
    log(f"h{h} {scope}: база {main} М17 {sc['B0']['m17']:.5f}; строк t⁺ = гэп (строгий набор) {n_rows['K1']}, K1 {sc['K1']['m17']:.5f}, K1v {sc['K1v']['m17']:.5f}; исполняется: {u['executed']}")
    if with_perm:
        for kind in ("C2k", "CTk"):
            u["perm"][kind] = perm_control(key, lb0, X, kind, sc["K1"]["m17"], strict=strict)
            log(f"h{h} {scope}: {kind} p = {u['perm'][kind]['p']:.3f} (n = {LD.N_PERM})")
    for sid in inp.base_ids(h, "simple"):
        ks = inp.base_key(h, sid, scope)
        if not ks[["date", "ticker", "tp", "y"]].equals(key[["date", "ticker", "tp", "y"]]):
            raise SpecMismatch(f"h{h}: ключ простой версии {sid} ≠ ключу {main}")
        lbs = ks["lb0"].to_numpy(float)
        u["simple"] = dict(base=sid, lb0=lbs, lnf=L.apply(lbs, g2["K1"]), scores={"B0": FN.scores(key, lbs, strict), "K1": FN.scores(key, L.apply(lbs, g2["K1"]), strict)})
    if with_refs:
        u["refs"] = {n: ref_model(h, n, key, g2["K1"], scope, years) for n in inp.MODELS_OF[h]}
        u["strongest"] = strongest(u["refs"])
        log(f"h{h} {scope}: сильнейшая точная самостоятельная — {u['strongest']} ({u['refs'][u['strongest']]['m17_base']:.5f}), с K1 {u['refs'][u['strongest']]['m17']:.5f}")
    return u


def record_values(u: dict) -> dict:
    """id (без префикса) -> D1 посчитанной пары (для реестра); перестановки — среднее D1; K1s и X.* — собственный D1."""
    out = {k: u["scores"][k]["d1"] for k in VARIANTS}
    out.update({k: float(np.mean(v["d1_perm"])) for k, v in u["perm"].items()})
    if u["simple"]:
        out["K1s"] = u["simple"]["scores"]["K1"]["d1"]
    out.update({f"X.{n}": r["d1"] for n, r in u["refs"].items()})
    return out
