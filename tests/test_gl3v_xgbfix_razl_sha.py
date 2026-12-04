"""Лист Р, дополнение 04.12 (круг 2): `VHODY_SHA.csv` — sha256 входов разложения и таблицы 2.8; `--check` называет изменившийся вход, подмена записи ловится; шапка md содержит группы."""
from __future__ import annotations

import shutil

import pandas as pd

from models_v2.gl3v.xgbfix import razl_run as RUN, razl_sha as SHA, tabl28_run as TR

NEEDED_RAZL = ("FIX_h5.json", "STUPENI.csv", "xgboost_h5_annual", "params_h5.json", "ISHODNYE.csv")


def test_vhody_files_exist_unique_paths_and_cover_required_inputs():
    r = pd.read_csv(RUN.OUT / RUN.FILES["VHODY"], encoding="utf-8")
    assert r["путь"].is_unique and (r["sha256"].str.len() == 64).all() and list(r.columns) == SHA.COLS
    text = " ".join(r["путь"])
    assert all(x in text for x in NEEDED_RAZL[:4]) and "T2FULLR2" in " ".join(r["группа"])  # манифест, STUPENI, печатный ряд, params, ряды узла
    t = pd.read_csv(TR.OUT / TR.VHODY, encoding="utf-8")
    tt = " ".join(t["путь"])
    assert all(f"FIX_h{h}.json" in tt and f"params_h{h}.json" in tt for h in (1, 5, 22)) and "ISHODNYE.csv" in tt  # манифесты, params, диапазоны docx


def test_sha_equals_independent_hash_of_file():
    import hashlib  # noqa: PLC0415
    r = pd.read_csv(RUN.OUT / RUN.FILES["VHODY"], encoding="utf-8")
    for _, x in r.sample(5, random_state=0).iterrows():
        assert hashlib.sha256((SHA.ROOT / x["путь"]).read_bytes()).hexdigest() == x["sha256"]


def test_changed_names_input_new_and_removed():
    old = pd.DataFrame({"вход": ["a", "b"], "группа": ["g", "g"], "путь": ["p/a", "p/b"], "sha256": ["1" * 64, "2" * 64]})
    new = pd.DataFrame({"вход": ["a", "c"], "группа": ["g", "g"], "путь": ["p/a", "p/c"], "sha256": ["9" * 64, "3" * 64]})
    msg = "\n".join(SHA.changed(old, new))
    assert "изменился вход «a» (p/a)" in msg and "новый вход «c»" in msg and "вход «b» (p/b) убран" in msg and SHA.changed(old, old) == []


def test_check_names_the_changed_input_for_razl_and_tabl28(tmp_path):
    for mod, out, key in ((RUN, RUN.OUT, RUN.FILES["VHODY"]), (TR, TR.OUT, TR.VHODY)):
        d = tmp_path / mod.__name__.rsplit(".", 1)[1]
        shutil.copytree(out, d)
        v = pd.read_csv(d / key, encoding="utf-8")
        name = v.loc[0, "вход"]
        v.loc[0, "sha256"] = "0" * 64  # вход «изменился» после записи
        v.to_csv(d / key, index=False, encoding="utf-8")
        bad = mod.check(d)
        assert any(f"изменился вход «{name}»" in b for b in bad), (mod.__name__, bad[:3])
        assert mod.check(out) == []  # неподменённая запись совпадает


def test_md_header_has_sha_groups():
    for p in (RUN.OUT / RUN.MD, TR.OUT / TR.MD):
        t = p.read_text(encoding="utf-8")
        assert "sha256 группы" in t and "VHODY_SHA.csv" in t
