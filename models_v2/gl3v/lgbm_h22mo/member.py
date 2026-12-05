"""Чтение сохранённых рядов листа В17-BAG с охраной: только файлы `{член}.y{2017…2021}.s{42,43,44}.b{01…16}.<ключ>` каталога `h22bag`, мета совпадает с запросом, даты мета ≤ cut; всё прочитанное — в журнале.
Ряд члена на строках кадра dev — среднее ln по b и по зёрнам (как `lgbm_h22bag.score.member_series`); обучений нет.
"""
from __future__ import annotations

import json

import numpy as np

from models_v2.gl3v.lgbm_h22bag import store
from models_v2.gl3v.lgbm_h22mo import define as DM
from models_v2.gl3v.lgbm_h22n import ens
from models_v2.gl3v.lgbm_irao import probe as P

FORBIDDEN = ("full", "gate", "vorota", "_add_", "fwd", "OTL")


def load_raw(member: str, Y: int, seed: int, b: int, dsha: str, code: str, out=store.OUT, cut=DM.CUT_DEV, log: list | None = None) -> np.ndarray:
    """Сырой ln-прогноз теста шага (член, Y, зерно, b). Отказ: год вне 2017…2021, b вне 1…16, имя с full / gate / vorota, мета не совпала с запросом, дата мета позже cut."""
    if Y not in DM.YEARS or seed not in DM.SEEDS or b not in DM.B_ALL or member not in ("MON", "F3"):
        raise ValueError(f"отказ: {member} y{Y} s{seed} b{b} вне определения листа (только dev: шаги 2017…2021)")
    key = store.key_of(member, Y, seed, b, dsha, code)
    if not store.have(member, Y, seed, b, key, out):
        raise SystemExit(f"отказ: нет ряда {member} y{Y} s{seed} b{b} с текущим ключом")
    pn, pj = (store.path_of(member, Y, seed, b, key, e, out) for e in ("npy", "json"))
    if any(w in pn.name for w in FORBIDDEN):
        raise ValueError(f"отказ: запрещённое имя файла {pn.name}")
    meta = json.loads(pj.read_text())
    if (meta["member"], meta["year"], meta["seed"], meta["b"]) != (member, Y, seed, b):
        raise ValueError(f"отказ: мета {pj.name} — это {meta['member']} y{meta['year']} s{meta['seed']} b{meta['b']}, запрошено {member} y{Y} s{seed} b{b}")
    if max(meta["max_tp_fit"], meta["max_date_test"]) > str(cut.date()):
        raise ValueError(f"отказ: {pj.name}: даты мета позже {cut.date()} (только dev)")
    raw = np.load(pn)
    if len(raw) != meta["n_test"]:
        raise ValueError(f"отказ: {pn.name}: длина {len(raw)} ≠ n_test {meta['n_test']}")
    if log is not None:
        log.append({"file": pn.name, "member": member, "year": Y, "seed": seed, "b": b, "max_tp_fit": meta["max_tp_fit"], "max_date_test": meta["max_date_test"], "n_trees": meta["n_trees"], "wall_s": meta["wall_s"]})
    return raw


class Reader:
    """Ряды членов на строках кадра dev (keys.years — порядок шагов, keys.pos — позиции строк кадра); кэш по (член, зерно, b); журнал прочитанного."""

    def __init__(self, keys, dsha: str, code: str, out=store.OUT, cut=DM.CUT_DEV):
        self.keys, self.dsha, self.code, self.out, self.cut = keys, dsha, code, out, cut
        self.cache, self.log = {}, []

    def f(self, member: str, seed: int, b: int) -> np.ndarray:
        k = (member, seed, b)
        if k not in self.cache:
            parts = [P.f_of(load_raw(member, Y, seed, b, self.dsha, self.code, self.out, self.cut, self.log)) for Y in self.keys.years]
            self.cache[k] = np.concatenate(parts)[self.keys.pos]
        return self.cache[k]

    def member(self, member: str, bs, seeds=DM.SEEDS) -> tuple:
        """(ряд члена — среднее ln по bs и по зёрнам; {зерно: ряд зерна — среднее ln по bs})."""
        per = {s: ens.geo([self.f(member, s, b) for b in bs]) for s in seeds}
        return ens.geo(list(per.values())), per
