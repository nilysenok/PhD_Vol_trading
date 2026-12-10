"""К31: перенос замороженного слагаемого Др с Г21 на Г25а."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metr, puti
from .krug25_core import KEYS

DATA = puti.REPO / "data/regen/gl3v_gibrid"
EVENTS = puti.REPO / "docs/plany/gibrid/krug_19/REKOMENDACII_AB.csv"
PERIODS = ("full", "T2019", "pul2026_2017_2025", "Y2026")
RULES = ("G28a", "G28b", "G28v")
BASE = "G25a"


def read_rows(round_n, variant, period, h):
    path = DATA / f"krug_{round_n}" / f"{variant}_{period}_h{h}.parquet"
    frame = pd.read_parquet(path, columns=KEYS + ["f"])
    if frame.duplicated(KEYS[:3]).any():
        raise ValueError(f"{path.name}: повтор ключа")
    if frame[["date", "tp"]].max().max() > pd.Timestamp("2026-02-27"):
        raise ValueError(f"{path.name}: дата за пределом разрешённого входа")
    return frame


def expected_term(f0, f1):
    term = f1 - f0
    if not np.isfinite(term).all() or (term < -1e-14).any():
        raise ValueError("Разность Г21р − Г21 отрицательна или не конечна")
    return np.maximum(term, 0)


def source_frame(period):
    frame = read_rows(25, BASE, period, 22)
    g21, g21r = (read_rows(21, name, period, 22) for name in ("G21", "G21r"))
    for source in (g21, g21r):
        pd.testing.assert_frame_equal(frame[KEYS], source[KEYS])
    term = expected_term(g21["f"].to_numpy(), g21r["f"].to_numpy())
    np.testing.assert_allclose(g21["f"] + term, g21r["f"], rtol=0, atol=1e-14)
    return frame.assign(T=term)


def outcomes():
    source = pd.read_csv(EVENTS)
    source = source.loc[(source["stupen"] == "vtoroj")
                        & (source["v_rasshirennom"] == "да")].copy()
    source = source.rename(columns={"gap": "tp", "rek_izvestna_s": "R",
                                    "ishod_izvesten_s": "X"})
    source["X"] = source["X"].replace("не подтверждён", "2200-01-01")
    for col in ("tp", "R", "X", "rek_publ"):
        source[col] = pd.to_datetime(source[col], errors="raise")
    if (source["rek_publ"] > source["R"]).any() or source.empty:
        raise ValueError("Даты известности не согласованы с публикацией")
    source["category"] = source["ishod"].map(
        {"утверждена": "утверждена", "otkloneno": "отклонена",
         "pereneseno": "перенесена", "utverzhdeno_inache": "изменена"}
    )
    if source["category"].isna().any():
        raise ValueError("Нераспознанные исходы в карточке Др")
    return source


def event_matches(frame, events):
    active = frame.loc[frame["T"] > 0, [*KEYS[:3], "T"]]
    hits = active.merge(events, on=["ticker", "tp"], how="left")
    hits = hits.loc[(hits["R"] <= hits["date"]) & (hits["date"] < hits["X"])]
    missing = active.merge(hits[KEYS[:3]].drop_duplicates(), on=KEYS[:3],
                           how="left", indicator=True)
    if missing["_merge"].ne("both").any():
        raise ValueError("Для ненулевого Др нет события с R ≤ d < X")
    return hits[[*KEYS[:3], "T", "rek_publ", "rek_dps", "R", "X",
                 "category", "istochnik", "rek_reestr"]]


def rules(frame):
    ordered = frame.sort_values(["ticker", "date"], kind="stable")
    shifted = ordered.groupby("ticker")["T"].shift(250, fill_value=0)
    ctrl = shifted.reindex(frame.index).to_numpy()
    f, t = frame["f"].to_numpy(), frame["T"].to_numpy()
    out = frame.assign(G25a=f, T_k=ctrl)
    for term, suffix in ((t, ""), (ctrl, "_k")):
        out[f"G28a{suffix}"] = f + term
        out[f"G28b{suffix}"] = f + np.minimum(term, f)
        out[f"G28v{suffix}"] = np.maximum(f, term)
    return out


def prove_mutation(frame, pred, day):
    cutoff = pd.Timestamp(day)
    future = frame["date"] > cutoff
    targets = frame["tp"] > cutoff
    if not future.any() or not targets.any():
        raise ValueError("Пустая маска будущей подмены")
    mutated = frame.copy()
    mutated.loc[future, ["f", "T"]] = mutated.loc[future, ["f", "T"]] * 3 + .01
    mutated.loc[targets, "rv"] = mutated.loc[targets, "rv"] * 9 + .02
    cols = [*RULES, *(f"{r}_k" for r in RULES)]
    pd.testing.assert_frame_equal(rules(mutated).loc[~future, cols], pred.loc[~future, cols])


def by_outcome(frame, hits, period):
    # Несколько разных исходов в одной строке — одна совместная группа.
    labels = hits.groupby(KEYS[:3])["category"].agg(lambda s: "+".join(sorted(set(s))))
    active = frame.merge(labels, on=KEYS[:3], how="inner", validate="one_to_one")
    count = frame.groupby("ticker")["date"].count()
    base = metr.qlike(active[BASE], active["rv"])
    out = []
    for name in RULES:
        loss = metr.qlike(active[name], active["rv"])
        a = active.assign(changed=active[name] != active[BASE],
                          contribution=(loss - base) / active["ticker"].map(count) / 17)
        stats = a.groupby("category").agg(rows=("date", "size"), changed=("changed", "sum"),
                                          delta_m17=("contribution", "sum"))
        out.append(stats.reset_index().assign(period=period, pravilo=name))
    return pd.concat(out, ignore_index=True)
