"""K8-5 (Р6-ARH8, автор кодера): отчёт dev цикла 8 — `--check` только читает, отчёт = пересборка (подмена числа ловится), решение по h на синтетике совпадает с R1 (`t4c2/rule.py`) и правилами карточек.
Синтетика — 17 бумаг × 5 лет × 80 дат, `strict=False`; боевые файлы отчётов и реестр читаются только на чтение (снимок sha до и после)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import final as FN, rule as R
from models_v2.gl3v.t4c8 import rep, rep_dec as RD, run_calc as RC, run_steps as ST

H_NOISE = {1: dict(B0=0.50, HH=0.60, HHg=0.4, win=0.15, ctl=0.38), 5: dict(B0=0.40, win=0.18, ctl=0.40), 22: dict(B0=0.50, win=0.15, ctl=0.38)}


def make_key(h: int, seed: int = 3) -> tuple:
    rng = np.random.default_rng(seed)
    d = np.concatenate([pd.bdate_range(f"{y}-01-04", periods=80).to_numpy() for y in range(2017, 2022)])
    tk = [f"T{i:02d}" for i in range(17)]
    key = pd.DataFrame({"date": np.repeat(d, 17), "ticker": tk * len(d)})
    key["tp"] = key["date"] + pd.Timedelta(days=h)
    lat = np.repeat(rng.normal(-8.0, 0.4, len(d)), 17) + np.tile(rng.normal(0, 0.3, 17), len(d))
    key["y"] = np.exp(lat + rng.normal(0, 0.4, len(key)))
    return key, lat, rng


def make_unit(h: int, noise: dict, seed: int = 3) -> dict:
    """ln-ряды: ряд имя -> истина + шум своей дисперсии (меньше шум — точнее)."""
    key, lat, rng = make_key(h, seed)
    ser = {k: lat + rng.normal(0, s, len(key)) for k, s in noise.items()}
    u = dict(h=h, key=key, series=ser)
    u["scores"] = {k: FN.scores(key, v, False) for k, v in ser.items()}
    return u


def noise_h1(hh=0.60, hhi=0.5) -> dict:
    n = H_NOISE[1]
    return dict(B0=n["B0"], HH=hh, **{"HH½": n["win"], "HHk": n["ctl"], "HHk½": n["ctl"], "HHp": n["ctl"], "HH½p": n["ctl"], "HHi": hhi})


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


# ---------- решение по h на синтетике = R1 и правила карточек ----------
def test_h1_synthetic_decision_equals_direct_r1():
    u = make_unit(1, noise_h1())
    a = RD.accepted_by_rules(u, strict=False)
    ser, key = u["series"], u["key"]
    direct = {nm: R.r1(key, 1, ser["B0"], ser[nm], ser["B0"], ser[nm], {k: ser[k] for k in ST.CTLS[1][nm]}, False)["pass"] for nm in ("HH", "HH½")}
    assert {nm: a["rows"][nm]["pass"] for nm in ("HH", "HH½")} == direct == {"HH": False, "HH½": True}
    assert a["dec"]["f"] == "HH½" and a["dec"]["path"] == "улучшение" and a["dec"]["simple"] == a["dec"]["exact"] == "HH½"
    assert a["rows"]["HHi"]["base"] == "HH½" and not a["rows"]["HHi"]["pass"]                  # S2 — над принятым S1′, не над B0


def test_h1_nothing_passes_gives_B0():
    u = make_unit(1, noise_h1(hh=0.6) | {"HH½": 0.55})
    a = RD.accepted_by_rules(u, strict=False)
    assert a["dec"]["f"] == "B0" and a["dec"]["path"] == "нет" and "HHi" not in a["rows"]


def test_h22_synthetic_decision_equals_direct_r1_and_hk22_over_s1():
    n = H_NOISE[22]
    noise = dict(B0=n["B0"], P22=0.6, M22=n["win"], M22p=n["ctl"], P22p=n["ctl"], HK22=0.5, HK22p=0.5)
    u = make_unit(22, noise)
    a = RD.accepted_by_rules(u, strict=False)
    ser = u["series"]
    d = R.r1(u["key"], 22, ser["B0"], ser["M22"], ser["B0"], ser["M22"], {"M22p": ser["M22p"]}, False)
    assert a["rows"]["M22"]["pass"] == d["pass"] is True and not a["rows"]["P22"]["pass"]
    assert a["dec"]["f"] == "M22" and a["rows"]["HK22"]["base"] == "M22" and not a["rows"]["HK22"]["pass"] and a["dec"]["s2"] is None


def test_h5_chain_stops_at_first_fail_and_base_is_anc():
    n = H_NOISE[5]
    noise = {"B0": n["B0"], "ANC-L": 0.2, "ANC-Ly": 0.7, "P5½": 0.15, "ANC-Lp": n["ctl"], "P5½p": n["ctl"]}
    u = make_unit(5, noise)
    simp = RD.simplify_rows(u, strict=False)
    assert [s["name"] for s in simp] == ["ANC-L", "ANC-Ly"] and [s["pass"] for s in simp] == [True, False]        # P5½ не проверяется после непрошедшего
    direct = RC.simplify({"key": u["key"], "h": 5}, u["series"], "ANC-Ly", False)
    assert simp[1]["loss_pct"] == direct["loss_pct"] and simp[1]["upper90_pct"] == direct["upper90_pct"]            # база — ANC (B0 единицы), а не ANC-L
    mutant = [RC.simplify({"key": u["key"], "h": 5}, u["series"], nm, False) for nm in RD.CHAIN5]                  # мутант О12: цепочка не останавливается
    assert len(mutant) != len(simp)


def test_h5_synthetic_improvement_vs_simplification_paths():
    n = H_NOISE[5]
    noise = {"B0": n["B0"], "ANC-L": 0.2, "ANC-Ly": 0.3, "P5½": 0.15, "ANC-Lp": n["ctl"], "P5½p": n["ctl"]}
    a = RD.accepted_by_rules(make_unit(5, noise), strict=False)
    assert a["dec"]["f"] in a["dec"]["improved"] and a["dec"]["path"] == "улучшение"
    assert a["dec"]["f"] == min(a["dec"]["improved"], key=lambda k: a["rows"][k]["m17_alt"])


# ---------- чистые правила (92) ----------
def rows_of(**ok) -> dict:
    return {k: {"pass": v} for k, v in ok.items()}


def test_decide_h1_h22_orders():
    m = {"B0": 0.30, "HH": 0.29, "HH½": 0.292, "HHi": 0.288, "P22": 0.5, "M22": 0.49, "HK22": 0.48}
    assert RD.decide(1, rows_of(HH=True, **{"HH½": True}), [], m)["f"] == "HH"                                       # HH раньше HH½
    assert RD.decide(1, rows_of(HH=False, **{"HH½": True}), [], m)["f"] == "HH½"
    assert RD.decide(1, rows_of(HH=False, **{"HH½": True}, HHi=True), [], m)["f"] == "HHi"
    assert RD.decide(1, rows_of(HH=False, **{"HH½": False}, HHi=True), [], m)["f"] == "B0"                          # S2 без S1 не принимается
    d = RD.decide(22, rows_of(P22=False, M22=True, HK22=False), [], m)
    assert (d["f"], d["s2"], d["path"]) == ("M22", None, "улучшение")


def test_decide_h5_exact_by_92_and_simple_is_last_passer():
    m = {"B0": 0.368, "ANC-L": 0.3654, "ANC-Ly": 0.3675, "P5½": 0.3651}
    pas = lambda *n: [{"name": x, "pass": True} for x in n]  # noqa: E731
    d = RD.decide(5, rows_of(**{"ANC-L": False, "ANC-Ly": False, "P5½": True}), pas("ANC-L", "ANC-Ly", "P5½"), m)
    assert (d["f"], d["exact"], d["simple"], d["path"]) == ("P5½", "P5½", "P5½", "улучшение")
    d = RD.decide(5, rows_of(**{"ANC-L": False, "ANC-Ly": False, "P5½": False}), pas("ANC-L") + [{"name": "ANC-Ly", "pass": False}], m)
    assert (d["f"], d["simple"], d["path"]) == ("ANC-L", "ANC-L", "упрощение")                                      # F = точная среди ANC и прошедших (42)
    m2 = m | {"ANC-L": 0.3700}
    d = RD.decide(5, rows_of(**{"ANC-L": False, "ANC-Ly": False, "P5½": False}), pas("ANC-L"), m2)
    assert (d["f"], d["exact"], d["simple"]) == ("B0", "ANC-L", "ANC-L")                                              # ANC точнее прошедшего (42): F остаётся ANC, простая — ANC-L
    d = RD.decide(5, rows_of(**{"ANC-L": False, "ANC-Ly": False, "P5½": False}), [{"name": "ANC-L", "pass": False}], m)
    assert (d["f"], d["path"], d["exact"]) == ("B0", "нет", "B0")                                                    # (42) не прошёл: «точной» не становится (92)
    d = RD.decide(5, rows_of(**{"ANC-L": True, "ANC-Ly": True, "P5½": False}), pas("ANC-L", "ANC-Ly"), m)
    assert d["f"] == "ANC-L"                                                                                         # несколько улучшений — наименьшая М17


# ---------- отчёт = пересборка, --check не пишет ----------
@pytest.fixture(scope="module")
def built():
    return rep.outputs()


def test_report_equals_rebuild_and_substituted_number_is_caught(built, tmp_path):
    for name, s in built.items():
        (tmp_path / name).write_text(s, encoding="utf-8")
    assert rep.sync(built, True, doc=tmp_path) == []
    for name, old, new in (("C8_DEV.md", "0.2695", "0.2696"), ("C8_R1.csv", "0.26954", "0.26955")):
        p = tmp_path / name
        txt = p.read_text(encoding="utf-8")
        assert old in txt
        p.write_text(txt.replace(old, new, 1), encoding="utf-8")
        assert name in rep.sync(built, True, doc=tmp_path)


def test_write_refuses_to_overwrite_different_content_and_writes_new(built, tmp_path):
    (tmp_path / "C8_DEV.md").write_text("иное", encoding="utf-8")
    bad = rep.sync(built, False, doc=tmp_path)
    assert bad == ["C8_DEV.md"] and (tmp_path / "C8_DEV.md").read_text(encoding="utf-8") == "иное"
    assert (tmp_path / "C8_R1.csv").read_text(encoding="utf-8") == built["C8_R1.csv"]                                 # новые файлы пишутся
    assert rep.sync(built, False, doc=tmp_path) == ["C8_DEV.md"]                                                      # повтор: та же отметка, ничего не затёрто


def test_check_on_empty_dir_writes_nothing(built, tmp_path):
    assert sorted(rep.sync(built, True, doc=tmp_path)) == sorted(built) and list(tmp_path.iterdir()) == []


def test_real_check_reads_only(monkeypatch):
    files = sorted(rep.DOC.glob("C8_*")) + [reestr.REESTR]
    before = {p.name: sha(p) for p in files}
    for fn in ("write_text", "write_bytes"):
        monkeypatch.setattr(Path, fn, lambda *a, **k: (_ for _ in ()).throw(AssertionError("--check пишет файл")))
    rep.main(["--check", "dev"])
    assert {p.name: sha(p) for p in files} == before
    assert {p.name for p in rep.DOC.glob("C8_*")} == {p.name for p in files if p.exists()} - {reestr.REESTR.name}


def test_check_mutant_that_writes_is_caught(built, tmp_path):
    """Мутант `sync` пишет в режиме check: проверка «каталог не изменился» его ловит."""
    def mutant(out, check, doc):
        for name, s in out.items():
            (doc / name).write_text(s, encoding="utf-8")
        return []
    before = sorted(p.name for p in tmp_path.iterdir())
    mutant(built, True, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) != before
    before = sorted(p.name for p in tmp_path.iterdir())
    rep.sync(built, True, doc=tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_cli_unknown_args_refused_without_write():
    for a in (["--help"], ["--write", "cmp"], [], ["dev"], ["--check", "--write"]):
        with pytest.raises(SystemExit):
            rep.main(a)


def test_real_report_decisions_equal_runner():
    from models_v2.gl3v.t4c8 import rep_tab as T
    for h in (1, 5, 22):
        u = T.load_unit(h)
        assert RD.accepted_by_rules(u)["dec"]["f"] == u["f_name"]
