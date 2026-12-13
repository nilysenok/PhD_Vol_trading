"""RG, T1: сценарии регистрации `drg_reg` для честного модуля и мутантов (тестов в этом файле нет). Только копии во временном каталоге; боевые CHECKPOINT / ALL_TRIALS не пишутся."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import s18_drg_helpers as H

from models_v2.s18 import drg_rule as R

NOW = "22.11.2026 12:00:00"


def dump(cp) -> str:
    return json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False)


def edit_ckpt(r, fn):
    p = R.Paths(r).ckpt
    cp = json.loads(p.read_text(encoding="utf-8"))
    fn(cp)
    p.write_text(dump(cp), encoding="utf-8")


def edit_reg(r, fn):
    p = R.Paths(r).reg
    reg = json.loads(p.read_text(encoding="utf-8"))
    fn(reg)
    p.write_text(json.dumps(reg, indent=1, ensure_ascii=False), encoding="utf-8")


def trials(r, fn):
    p = R.Paths(r).trials
    p.write_text(fn(p.read_text(encoding="utf-8")), encoding="utf-8")


def w15(cp):
    return [v for k, v in cp.items() if k.startswith("S.W15.") and k.endswith(".registered")]


ROWS = "RG-e,n,f,p,s,01.01.2026 00:00:00\n"
VARIANTS = {
    "no_admit": lambda r: R.Paths(r).admit.unlink(),
    "admit_false": lambda r: R.Paths(r).admit.write_text(json.dumps({"v": "drg-admit-1", "admitted": False})),
    "admit_foreign_v": lambda r: R.Paths(r).admit.write_text(json.dumps({"v": "x", "admitted": True})),
    "key_exists": lambda r: edit_ckpt(r, lambda cp: cp.update({R.KEY: {"n": 1}})),
    "id_exists_tail": lambda r: trials(r, lambda t: t + ROWS),
    "id_exists_middle": lambda r: trials(r, lambda t: "".join((lambda L: L[:3] + [ROWS] + L[3:])(t.splitlines(True)))),
    "ckpt_format": lambda r: R.Paths(r).ckpt.write_text(json.dumps(json.loads(R.Paths(r).ckpt.read_text(encoding="utf-8")), indent=2), encoding="utf-8"),
    "w15_n": lambda r: edit_ckpt(r, lambda cp: w15(cp)[0].update(n=1090)),
    "w15_n_wide": lambda r: edit_ckpt(r, lambda cp: w15(cp)[0].update(n_wide=3922)),
    "no_w15": lambda r: edit_ckpt(r, lambda cp: [cp.pop(k) for k in [k for k in cp if k.startswith("S.W15.") and k.endswith(".registered")]]),
    "no_fwd": lambda r: trials(r, lambda t: "".join(x for x in t.splitlines(True) if not x.startswith("DRE-FWD-H1,"))),
    "reg_card_sha": lambda r: edit_reg(r, lambda g: g.update(card_sha256="0" * 64)),
    "reg_role": lambda r: edit_reg(r, lambda g: g["rows"][0].update(role="ctrl")),
    "reg_id": lambda r: edit_reg(r, lambda g: g["rows"][0].update(id="RG-x")),
    "reg_empty_field": lambda r: edit_reg(r, lambda g: g["rows"][1].update(formula=" ")),
    "reg_v": lambda r: edit_reg(r, lambda g: g.update(v="x")),
    "reg_missing": lambda r: R.Paths(r).reg.unlink(),
    "out_exists": lambda r: (R.Paths(r).out.mkdir(parents=True), (R.Paths(r).out / "RG-e.parquet").write_bytes(b"x")),
}


def refusals(M, tmp) -> None:
    """Каждый отказ — SystemExit, файлы ALL_TRIALS и CHECKPOINT побитно прежние, .tmp нет (до любой записи)."""
    for name, mk in VARIANTS.items():
        r = H.copy_reg_root(Path(tmp) / name)
        mk(r)
        ps = R.Paths(r)
        before = (H.sha(ps.ckpt), H.sha(ps.trials))
        H.must_refuse(lambda: M.register(r, now=NOW, write=True), name)
        assert (H.sha(ps.ckpt), H.sha(ps.trials)) == before, name
        assert not list(ps.ckpt.parent.glob("*.tmp")), name


def success(M, tmp) -> None:
    r = H.copy_reg_root(Path(tmp) / "ok")                     # хвостовая строка ZZ-extra: N ≠ числу строк, реестр проверяется по id, не по позиции
    ps = R.Paths(r)
    prior_t, prior_c = ps.trials.read_bytes(), ps.ckpt.read_text(encoding="utf-8")
    M.register(r, now=NOW, write=True)
    t = ps.trials.read_bytes()
    assert t.startswith(prior_t) and prior_t.endswith(b"\n")
    rows = list(csv.reader(io.StringIO(t[len(prior_t):].decode("utf-8"))))
    assert [x[0] for x in rows] == list(R.IDS) and all(len(x) == 6 and x[5] == NOW for x in rows)
    c, old = json.loads(ps.ckpt.read_text(encoding="utf-8")), json.loads(prior_c)
    assert set(c) == set(old) | {R.KEY} and all(dump(c[k]) == dump(old[k]) for k in old), "остальные ключи CHECKPOINT не побитно"
    assert ps.ckpt.read_text(encoding="utf-8") == dump(c)
    k = c[R.KEY]
    assert (k["n"], k["n_base"], k["n_wide"], k["n_wide_base"], k["rows"]) == (1098, 1095, 3953, 3927, 3) and k["ids"] == list(R.IDS) and k["registered_at"] == NOW
    assert k["roles"] == {"RG-e": "main", "RG-r": "ctrl", "RG-s": "ctrl"} and k["reg_sha256"] == H.sha(ps.reg) and k["admit_sha256"] == H.sha(ps.admit)
    assert k["prior_bytes"] == len(prior_t) and set(k["code_sha256"]) == {"drg_rule.py", "drg_reg.py"}
    assert R.require(ps)["n"] == 1098
    after = (H.sha(ps.ckpt), H.sha(ps.trials))
    H.must_refuse(lambda: M.register(r, now=NOW, write=True), "повторный write")
    assert (H.sha(ps.ckpt), H.sha(ps.trials)) == after and not list(ps.ckpt.parent.glob("*.tmp"))
