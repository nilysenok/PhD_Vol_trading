"""REB: расчёт общего ядра — loss-кадры 7 моделей x 3 h (рекомендованные версии), общие ключи."""
import pandas as pd

import reb_lib as L

_CACHE = {}


def seeds_for(model, h):
    """Возвращает (seeds, version_label, series_id, kl)."""
    snap = L.snapshot()
    if model == "Гибрид":
        s, sn = L.load_hybrid(h)
        return s, sn["id"], sn["id"], sn["kl"]
    if model in ("GJR-GARCH", "LSTM", "GRU"):
        s, f = L.load_m7(model, h)
        return s, "M7 КЛ0 " + f.split("/")[-1], "M7-" + model, "KL0"
    v = L.rec_version(h, model, snap)
    return L.load_version(h, v), v["series_id"], v["series_id"], v["kl"]


def loss_frames(version_fn=seeds_for):
    """Собственные ключи каждой пары (модель, h)."""
    out = {}
    for h in L.HS:
        for m in L.MODELS:
            s, label, sid, kl = version_fn(m, h)
            out[(m, h)] = (L.loss_frame(s), label, sid, kl)
    return out


def common_keys(frames, h, models=None):
    idx = None
    for m in (models or L.MODELS):
        k = L.keyset(frames[(m, h)][0])
        idx = k if idx is None else idx.intersection(k)
    return idx


def common_frames(frames):
    res = {}
    for h in L.HS:
        K = common_keys(frames, h)
        for m in L.MODELS:
            res[(m, h)] = L.restrict(frames[(m, h)][0], K)
    return res
