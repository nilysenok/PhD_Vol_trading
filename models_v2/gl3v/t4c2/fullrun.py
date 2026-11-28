"""Р4-H1: гибрид h1 на full 2017–2025 — цепочка D1 над B0 = L, замороженная на dev (`T4C2H1.unit_h1_C.pkl`). CLI (из корня, 1 поток):

  python3 -W ignore -m models_v2.gl3v.t4c2.fullrun dry   считает и печатает сводку; ничего не пишет и не регистрирует
  python3 -W ignore -m models_v2.gl3v.t4c2.fullrun run   ворота (4 пары зарегистрированы) -> расчёт -> сверка с dev -> новые файлы -> результаты в реестр
Запускать через журнал: `python3 -W ignore -m models_v2.gl3v.common.zapusk start --task R4H1-full-h1 ... -- python3 -W ignore -m models_v2.gl3v.t4c2.fullrun run`.

Ничего не подбирается: цепочка и B0 берутся из dev-единицы (иная — отказ); при совпадении ключей ln F и ln каналов full-прогона побитно равны dev-единице (иначе отказ записи).
"""
from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17 as M17, reestr, wf
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.t4 import c1_data as D, c1_final as FIN, c1_ladder as LD1, c1_stage as S1
from models_v2.gl3v.t4c2 import chain as C, chan, frame2, fullframe as FF, fullreg, hchan, m10full as MF

OUT = chan.ROOT / "data/regen/gl3v/T4"
DEV, PKL, PQ = OUT / "T4C2H1.unit_h1_C.pkl", OUT / "T4C2H1.full_h1_C.pkl", OUT / "T4C2H1.full_h1_C.parquet"
YEARS, H = WINDOWS["full"], 1


def gate() -> None:
    miss = [i for i in fullreg.IDS if i not in fullreg.registered()]
    if miss:
        raise chan.NotFrozen(f"не зарегистрировано до расчёта: {miss}")
    if fullreg.params_sha() != _reg_params():
        raise chan.NotFrozen("спецификация или манифест изменены после регистрации")


def _reg_params() -> str:
    return next(r["params_sha"] for r in reestr.read() if r["kind"] == "reg" and r["id"] == fullreg.IDS[0])


def dev_unit() -> dict:
    with open(DEV, "rb") as f:
        u = pickle.load(f)
    if u["chain"] != ["D1"] or u["b0"] != "L":
        raise chan.NotFrozen(f"цепочка dev {u['chain']}, B0 {u['b0']}: ожидается ['D1'] над L (расчёт full отказан)")
    return u


def prepare() -> tuple:
    m10 = MF.load()
    fr = frame2.with_states(FF.frame_full(H), "C", m10)
    steps = list(wf.walk(fr, "full", freq="M"))
    ch = LD1.make_channels(fr, steps, "C")
    hist = {t: g.set_index("date")["rvc"] for t, g in m10.groupby("ticker")}
    return fr, steps, ch, hist


def series_of(fr, steps, ch, b0, chain, hist) -> dict:
    g = ch["geo"]
    F = C.chain_run(fr, steps, g, b0, chain, None)
    return {"H": g["H"], "X": g["X"], "L": g["L"], "B0": g[b0], "F": F, "C1k": FIN.c1_control(fr, steps, hist), "D1r": C.build("D1r", fr, steps, g, g[b0])[0]}


def score1(fr, lf) -> dict:
    L = evalq.align({"s": D.series(fr, lf)})
    return {"m17": float(M17.m17(M17.per_ticker(L, ["s"], YEARS))["s"]), "d1": float(evalq.d1(L, ["s"], YEARS)["s"])}


def tables(fr, ser: dict) -> dict:
    L = evalq.align({k: D.series(fr, v) for k, v in ser.items()})
    names = list(ser)
    T, T22 = M17.per_ticker(L, names, YEARS), M17.per_ticker(L, names, [y for y in YEARS if y != 2022])
    yr, _ = M17.m17_by_year(L, names, YEARS)
    return dict(m17=M17.m17(T), m17_no2022=M17.m17(T22), d1=evalq.d1(L, names, YEARS), by_year=yr, by_ticker=T, by_ticker_no2022=T22, loss=L)


def c2_full(fr, steps, ch, b0, chain, f_score: dict) -> dict:
    cols = [c for c in frame2.STATE_COLS + ["rvc", "ln_rv0"] if c in fr.columns]
    m, d = [], []
    for sd in range(1, FIN.N_PERM + 1):
        src = FIN.block_perm(fr, sd)
        fp = fr.copy()
        for c in cols:
            fp[c] = fr[c].to_numpy()[src]
        s = score1(fr, C.chain_run(fp, steps, ch["geo"], b0, chain, None, src=src))
        m.append(s["m17"])
        d.append(s["d1"])
    n_m, n_d = int(sum(x <= f_score["m17"] for x in m)), int(sum(x <= f_score["d1"] for x in d))
    return dict(m17_perm=m, d1_perm=d, n_le=n_m, n_le_d1=n_d, p=(1 + n_m) / (FIN.N_PERM + 1), p_d1=(1 + n_d) / (FIN.N_PERM + 1))


def dev_check(fr, ser: dict, u: dict) -> dict:
    """Ключи, общие с dev-единицей: ln рядов и цель побитно равны; -> {ряд: максимум |разность|} и число общих ключей."""
    k = fr[["date", "ticker", "y"]].reset_index().merge(u["key"][["date", "ticker", "y"]].reset_index(), on=["date", "ticker"], suffixes=("", "_dev"))
    out = {"n_common": int(len(k)), "n_dev": int(len(u["key"])), "y": float(np.abs(k["y"] - k["y_dev"]).max())}
    for name, lf in ser.items():
        if name in u["series"]:
            out[name] = float(np.abs(lf[k["index"].to_numpy()] - np.asarray(u["series"][name])[k["index_dev"].to_numpy()]).max())
    return out


def scale_o(fr, steps, ser: dict) -> dict:
    """Диагностика шкалы О (цель — RV диссертации, ориентир 0,300): H, X, L — исходные ln прогнозы каналов; F и контроль D1r — ln шкалы С × множитель L1 по закрытым парам (как перевод каналов)."""
    yo = FF.target_o(H).reindex(pd.MultiIndex.from_frame(fr[["date", "ticker"]])).to_numpy(float)
    if not (np.isfinite(yo).all() and (yo > 0).all()):
        raise chan.SpecMismatch("цель шкалы О не найдена для части строк кадра")
    fo = fr.assign(y=yo)
    lv = lambda a: S1.level(fo, steps, a, "l1", S1.MIN_POOL)[0]  # noqa: E731
    so = {"H": fr["lh"].to_numpy(float), "X": fr["lx"].to_numpy(float), "L": fr["ll"].to_numpy(float), "F": lv(ser["F"]), "D1r": lv(ser["D1r"])}
    t = tables(fo, so)
    return dict(m17=t["m17"], m17_no2022=t["m17_no2022"], d1=t["d1"], by_year=t["by_year"], by_ticker=t["by_ticker"], series={k: np.asarray(v) for k, v in so.items()})


def compute() -> dict:
    u = dev_unit()
    fr, steps, ch, hist = prepare()
    ser = series_of(fr, steps, ch, u["b0"], u["chain"], hist)
    tb = tables(fr, ser)
    f_score = {"m17": float(tb["m17"]["F"]), "d1": float(tb["d1"]["F"])}
    return dict(h=H, scale="C", b0=u["b0"], chain=u["chain"], series={k: np.asarray(v) for k, v in ser.items()}, key=fr[["date", "ticker", "y", "tp"]].copy(),
                m17=tb["m17"], m17_no2022=tb["m17_no2022"], d1=tb["d1"], by_year=tb["by_year"], by_ticker=tb["by_ticker"], by_ticker_no2022=tb["by_ticker_no2022"],
                c2=c2_full(fr, steps, ch, u["b0"], u["chain"], f_score), dev_check=dev_check(fr, ser, u), scale_o=scale_o(fr, steps, ser), n_rows=len(fr), n_seeds=fr.attrs.get("n_seeds"),
                n_no_state=int(fr["xD"].isna().sum()), code_sha=fullreg.code_sha(), params_sha=fullreg.params_sha())


def save(r: dict) -> None:
    bad = {k: v for k, v in r["dev_check"].items() if k not in ("n_common", "n_dev") and v != 0.0}
    if bad:
        raise RuntimeError(f"сверка с dev-единицей не побитная: {bad}")
    with open(PKL, "xb") as f:
        pickle.dump(r, f)
    w = r["key"].rename(columns={"y": "rv"}).assign(**{f"f_{k}": np.exp(v) for k, v in r["series"].items()})
    w.to_parquet(PQ, index=False)
    for i, v in zip(fullreg.IDS, (r["d1"]["F"], r["d1"]["D1r"], r["d1"]["C1k"], float(np.mean(r["c2"]["d1_perm"])))):
        reestr.record(i, float(v), h=H)


def show(r: dict) -> None:
    print("b0", r["b0"], "chain", r["chain"], "rows", r["n_rows"], "no_state", r["n_no_state"])
    print(pd.DataFrame({"m17": r["m17"], "m17_no2022": r["m17_no2022"], "d1": r["d1"]}).round(5))
    print("c2 p", r["c2"]["p"], "p_d1", r["c2"]["p_d1"], "n_le", r["c2"]["n_le"], "dev_check", r["dev_check"])
    o = r["scale_o"]
    print("шкала О:", pd.DataFrame({"m17": o["m17"], "m17_no2022": o["m17_no2022"], "d1": o["d1"]}).round(5).to_dict())


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["dry"]:
        show(compute())
    elif a == ["run"]:
        gate()
        if PKL.exists() or PQ.exists():
            raise FileExistsError("результат full h1 уже записан: перезапись отказана")
        res = compute()
        save(res)
        show(res)
    else:
        raise SystemExit(__doc__)
