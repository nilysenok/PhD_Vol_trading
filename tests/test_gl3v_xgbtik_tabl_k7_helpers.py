"""Общие средства тестов tabl круга 7: синтетический мир с тремя версиями по горизонтам (h1 — общий выбор по сетке, h5 — деревья общие для бумаг, h22 — усадка), файлы выбора и справка.

Мир: ячейки `T12_18gp12` (h1, h5, h22 — h5 не используется), `T12_20v100` (h5), `T19u25` (h22; мета копирует ячейку источника) в корне `cells`; сетка из четырёх точек
(`test_gl3v_xgbtik_tabl_helpers.GRID`, угол — точка 1). Известный ответ (max_depth по точкам сетки 4, 3, 6, 8): h1 — 3,3,3,4,4,4,4,6,8; h5 — 3 (девять из девяти);
h22 — 6,6,6,6,4,4,4,4,8. Состав опоры и входов — как у реальной ступени (6 коэффициентов, 12 отобранных + w0 + m0, на первом якоре все). Прогнозы не создаются.
Файлы выбора: svodka-подобный (картина А и Б) и круг 7 (колонка status), справка — `STUPENI`-подобный. Общий реестр пакета не меняется (register не вызывается).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import test_gl3v_xgbtik_tabl_helpers as H

from models_v2.gl3v.xgbtik import consts
from models_v2.gl3v.xgbtik.consts import OWN_NAMES
from models_v2.gl3v.xgbtik.st14_stages import K_SEL, TREE_EXTRA
from models_v2.gl3v.xgbtik.tabl_refs import Refs

SRC, U, G = "T12_18gp12", "T19u25", "T12_20v100"
VERSIONS = {1: (SRC, "T2c30"), 5: (G, "T2c30"), 22: (U, "T2a")}
FORMS = {"exp": (0.0, None), "T2c30": (0.3, "s2_tr"), "T2a": (0.5, "s2_tr")}
KW = ("root", "general", "grids", "forms")


def gp_edit(m: dict) -> None:
    """Мета как у ступеней gp12: 12 отобранных признаков (первый якорь — все) + w0 + m0, опора из шести коэффициентов, пол и границы объёма."""
    own = list(OWN_NAMES) if m["year"] == consts.ANCHORS[0] else list(OWN_NAMES)[:K_SEL]
    cols = own + list(TREE_EXTRA)
    m.update(var="gp", cols=cols, n_features=len(cols), har_final=m["har_final"] + [0.05, 0.01], floor_final=0.01, v0_bounds_final=[-1.0, 1.0])


def v100_edit(m: dict) -> None:
    gp_edit(m)
    m.update(setka_point=m["point"], point=0, omega=1.0, n_pool_tickers=len(H.TICKERS), source="T20v100_5")


def write_u(root: Path, edit=None) -> None:
    d = root / U
    d.mkdir(parents=True, exist_ok=True)
    for y in H.YEARS:
        for t in H.TICKERS:
            s = json.loads((root / SRC / f"{t}_h22_{y}.json").read_text())
            m = {"stage": U, "ticker": t, "h": 22, "year": y, "w": 0.25, "source": SRC, "source_key": s["key"], "point": s["point"], "n_estimators": s["n_estimators"],
                 "params": s["params"], "key": f"{U}{t}22{y}"}
            if edit:
                edit(m)
            (d / f"{t}_h22_{y}.json").write_text(json.dumps(m))


def write_table(path: Path, head: list, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(head)
        w.writerows(rows)


def write_choice(tmp: Path, a=None, k7=None, spravka=None) -> dict:
    """Файлы выбора и справка; a / k7 / spravka — подмена строк."""
    a = a or [("A", h, *VERSIONS[1], "0,3") for h in (1, 5, 22)] + [("B", h, "T7_6", "T2p", "0,4") for h in (1, 5, 22)]
    k7 = k7 or [(5, 682, 70, "vybrana", *VERSIONS[5], "0,3799", "0,6726", "0,3726"), (22, 770, 225, "vybrana", *VERSIONS[22], "0,5109", "0,7795", "0,4491")]
    spravka = spravka or [("T18gp_0", "T2c30", 5, "0,3746", "0,6736", "0,3820"), ("T18gp_0", "T2a", 22, "0,5020", "0,7557", "0,4512")]
    p = {"a": tmp / "VYBOR_A.csv", "k7": tmp / "VYBOR_K7.csv", "stupeni": tmp / "STUPENI.csv"}
    write_table(p["a"], ["kartina", "h", "stupen", "forma", "M17_dev"], a)
    write_table(p["k7"], ["h", "otkryto_par", "dopushcheno_ne_spravok", "status", "stupen", "forma", "M17_dev", "M17_full", "M17_2019"], k7)
    write_table(p["stupeni"], ["stupen", "forma", "h", "M17_dev", "M17_full", "M17_2019"], spravka)
    return p


@pytest.fixture
def k7world(tmp_path):
    root = tmp_path / "cells"
    H.write_cells(root, SRC, edit=gp_edit)
    H.write_cells(root, G, edit=v100_edit)
    write_u(root)
    H.write_grid(tmp_path / "setka.csv")
    H.write_general(tmp_path / "general.csv")
    files = write_choice(tmp_path)
    return {"root": root, "general": tmp_path / "general.csv", "grids": {"K34": tmp_path / "setka.csv"}, "forms": FORMS, "out": tmp_path / "out", "opis": tmp_path / "out" / "OPIS.md",
            "vybor_files": (files["a"], files["k7"]), "stupeni": files["stupeni"], "tmp": tmp_path, "files": files}


def build(w: dict, mod=None, versions=None, **over) -> dict:
    """{имя файла: текст}; `mod` — tabl_k7 реального пакета или копии-мутанта."""
    from models_v2.gl3v.xgbtik import tabl_k7
    kw = {k: w[k] for k in (*KW, "out", "opis", "vybor_files", "stupeni")}
    kw.update({"refs": Refs(), **over})  # ссылки приложения — по настоящему коду (у копии-мутанта корень репозитория другой)
    return {p.name: t for p, t in (mod or tabl_k7).build(versions or VERSIONS, **kw).items()}


def refuses(w: dict, mod=None, **kw) -> None:
    """Сборка обязана отказать ValueError; иначе AssertionError (ловится `killed`)."""
    try:
        build(w, mod, **kw)
    except ValueError:
        return
    raise AssertionError("ValueError не поднят")


def killed(scenario, *args) -> bool:
    return H.killed(scenario, *args)
