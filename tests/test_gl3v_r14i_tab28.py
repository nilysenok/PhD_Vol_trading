"""Л14-Т: таблица 2.8 (`TAB/CH2/2_8_gbm.csv`), строки LightGBM h5 T3S2.R2 и UPR8.LG5.GF175 — верны по метаданным и коду.

Оракул — прямое чтение json метаданных (`T3/T3S2.R2*.h5.s*.json`, `U/Us.L4.h5.s*.json`, `UPR8/...GF175...json`) и `t3s2/spec.py::spec_of`;
`t2tab/collect.py` как источник ожиданий не используется (только как объект мутаций). Боевые файлы тест не пишет: мутации — monkeypatch, копии в tmp_path.
"""
import csv
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from models_v2.gl3v.t2tab import build, collect, src, t_hp
from models_v2.gl3v.t3s2 import spec as s2spec

ROOT = src.ROOT
R = ROOT / "data/regen/gl3v"
TAB = ROOT / "docs/otchety/gl3v/TAB/CH2"
REL = "docs/otchety/gl3v/TAB/CH2"
PREV = "4930f746c"
R2, GF = "T3S2.R2", "UPR8.LG5.GF175"
HP7 = ("num_leaves", "learning_rate", "subsample", "colsample_bytree", "min_child_samples", "reg_alpha", "reg_lambda")
RETR = "окна обучения и переобучение"


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _rows(path=TAB / "2_8_gbm.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _g(x):
    return f"{x:.6g}"


def _r2_expect():
    """Ожидания по R2 прямым чтением json: HP шага 2022 (Us.L4), деревья по steps, retr."""
    metas = [_j(R / f"T3/T3S2.R2{st}.h5.s{s}.json") for st in ("", ".full") for s in (42, 43, 44)]
    states = {json.dumps(m["state"], sort_keys=True) for m in metas}
    assert len(states) == 1, states  # все зёрна и стадии — одно состояние
    st = metas[0]["state"]
    assert st["hp"] == "common" and st["feat"] is None and st["trees"] is None and st["mcs"] is None
    hp22 = [_j(R / f"U/Us.L4.h5.s{s}.json")["spec"]["hp_by_year"]["2022"] for s in (42, 43, 44)]
    assert hp22[0] == hp22[1] == hp22[2]
    spec, _, retr = s2spec.spec_of(st)  # код: common ⇒ HP 2022 на все годы
    assert retr == st["retr"] == 2
    assert all(spec["hp_by_year"][str(y)] == hp22[0] for y in range(2017, 2027))
    trees = [s["n_trees"] for m in metas[:1] + metas[3:4] for s in m["steps"] if 2017 <= s["year"] <= 2025]  # dev s42 + full s42
    assert len(trees) == 9
    return {"hp": hp22[0], "trees": f"среднее {_g(sum(trees) / len(trees))} (мин {min(trees)}, макс {max(trees)})", "retr": st["retr"]}


def _gf_refit():
    return _j(R / "UPR8/UPR8.LG5.GF175_dev_s42.json")["cfg"]["refit"]


def _problems(rows):
    """Нарушения строк R2 и GF175 относительно оракула (пусто — верно)."""
    bad, e = [], _r2_expect()
    r2 = [r for r in rows if r["series_id"] == R2 and r["h"] == "5"]
    gf = [r for r in rows if r["series_id"] == GF and r["h"] == "5"]
    if len(r2) != 15 or len(gf) != 15:
        bad.append(f"число строк R2/GF175: {len(r2)}/{len(gf)}")
    for r in r2:
        if any(m in c for c in r.values() for m in ("нет в метаданных", "нет файла метаданных")):
            bad.append(f"R2 {r['parameter']}: стёртая формулировка")
    by = {r["parameter"]: r["actual"] for r in r2}
    for k in HP7:
        got = by.get(k, "").split(" ")[0]
        if got != _g(e["hp"][k]):
            bad.append(f"R2 {k}: {got!r} ≠ {_g(e['hp'][k])}")
    if by.get("n_estimators") != e["trees"]:
        bad.append(f"R2 n_estimators: {by.get('n_estimators')!r} ≠ {e['trees']!r}")
    for sid, rs, n in ((R2, r2, e["retr"]), (GF, gf, _gf_refit())):
        t = {r["parameter"]: r["actual"] for r in rs}.get(RETR, "")
        if f"переобучение каждые {n} г." not in t:
            bad.append(f"{sid}: период переобучения {n} не в {t!r}")
        if "раз в год" in t:
            bad.append(f"{sid}: «раз в год» при retr = {n}")
    return bad


def test_live_table_r2_gf175_equal_oracle():
    assert _problems(_rows()) == []


def test_r2_rows_have_no_stale_phrases_in_any_column():
    rows = [r for r in _rows() if r["series_id"] == R2]
    assert rows and not [r for r in rows for c in r.values() if "нет в метаданных" in c or "нет файла метаданных" in c]
    assert all(r["actual_source"] != "нет" for r in rows)


def test_r2_oracle_known_values():  # оракул сам не пустой: известные числа из VOSSTANOVLENIE.md / метаданных
    e = _r2_expect()
    assert e["hp"]["num_leaves"] == 8 and e["hp"]["min_child_samples"] == 43 and abs(e["hp"]["learning_rate"] - 0.0276977) < 1e-7
    assert e["trees"] == "среднее 251.778 (мин 131, макс 332)"


# ---- (2) версии, где кодер ошибку не подтвердил, и все прочие строки «окна обучения и переобучение»
def _expected_retr(sid, h):
    """Период переобучения по метаданным ряда: state.retr / cfg.refit; None — поля нет (или файла нет)."""
    vals = set()
    for p in sorted(R.glob(f"*/{sid}[._]*.json")):
        d = _j(p)
        cfg = d.get("cfg") if isinstance(d.get("cfg"), dict) else {}
        if cfg.get("h") not in (None, h) or d.get("h") not in (None, h):
            continue
        for v in ((d.get("state") or {}).get("retr"), cfg.get("refit")):
            if v is not None:
                vals.add(int(v))
    assert len(vals) <= 1, (sid, vals)
    return vals.pop() if vals else None


_ALL = sorted({(r["series_id"], int(r["h"])) for r in _rows() if r["parameter"] == RETR})
_XFAIL = {"UPR8.XG22.L6": "cfg.refit = 2 во всех 6 метаданных UPR8/UPR8.XG22.L6_{dev,add}_s{42,43,44}.json, а таблица 2.8 пишет «раз в год»: "
                          "collect.xgb_hp ищет `{sid}_h{h}_meta.json` в T2/U и метаданных не находит (hp_kind «нет файла метаданных ряда»)"}


@pytest.mark.parametrize("sid,h", [(s, h) for s, h in _ALL])
def test_retrain_period_consistent_with_series_metadata(sid, h):
    text = [r["actual"] for r in _rows() if r["series_id"] == sid and r["h"] == str(h) and r["parameter"] == RETR]
    assert len(text) == 1
    n = _expected_retr(sid, h)
    if n is None:  # поля в метаданных нет — «каждые N г.» утверждать нельзя
        assert "каждые" not in text[0], text[0]
    elif n == 1:
        assert "раз в год" in text[0] and "каждые" not in text[0], text[0]
    else:
        assert f"переобучение каждые {n} г." in text[0] and "раз в год" not in text[0], text[0]


@pytest.mark.parametrize("path,sid", [("T3/T3c5.RG4f.full.h1.s42.json", "T3c5.F2f"), ("T3/T3c3.NOES.full.h22.s42.json", "T3c3.F3")])
def test_f2f_f3_steps_are_yearly_and_table_says_yearly(path, sid):
    d = _j(R / path)
    years = [s["year"] for s in d["steps"]]
    assert years == list(range(2017, 2027))  # шаг на каждый год подряд ⇒ переобучение раз в год; spec.refit — дообучение, не период
    assert d["spec"]["refit"] is None
    t = [r["actual"] for r in _rows() if r["series_id"] == sid and r["parameter"] == RETR][0]
    assert "раз в год" in t and "каждые" not in t


def test_t400_has_no_retr_field_and_table_does_not_claim_period():
    for p in sorted((R / "UPR10").glob("UPR10.LG22.T400.*.json")):
        assert "refit" not in json.dumps(_j(p)) and "retr" not in json.dumps(_j(p)), p
    t = [r["actual"] for r in _rows() if r["series_id"] == "UPR10.LG22.T400" and r["parameter"] == RETR][0]
    assert "каждые" not in t


# ---- (3) мутанты
def _generated():
    snap = _j(TAB / build.SNAP)
    return t_hp.t28(collect.hp_rows(snap["fix"], snap["slozhnost"]))


def _m_retr1_collect(mp):
    o1, o2 = collect._state_source, collect._cfg_only

    def st(sid, h):
        s = o1(sid, h)
        s[3]["retr"] = 1
        return s
    mp.setattr(collect, "_state_source", st)
    mp.setattr(collect, "_cfg_only", lambda sid, h, out: {**o2(sid, h, out), "retr": 1})


def _m_retr1_thp(mp):
    o = t_hp._extra
    mp.setattr(t_hp, "_extra", lambda r, orig, facts: o({**r, "retr": 1}, orig, facts))


def _m_r2_removed(mp):
    mp.setattr(collect, "STATE_SRC", {})


def _m_hp_from_base(mp):
    o = collect._state_source
    base = _j(ROOT / "moex_volatility/models/lightgbm/params_h5.json")
    assert abs(base["learning_rate"] - 0.1181) < 1e-4

    def st(sid, h):
        dev, sp, steps, ex = o(sid, h)
        sp["hp_by_year"] = {y: {k: base[k] for k in collect.HP_KEYS} for y in sp["hp_by_year"]}
        return dev, sp, steps, ex
    mp.setattr(collect, "_state_source", st)


MUTANTS = {"retr_как_1_в_collect": _m_retr1_collect, "retr_как_1_в_t_hp": _m_retr1_thp, "R2_убран_из_источника": _m_r2_removed, "HP_из_params_h5": _m_hp_from_base}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_caught_by_oracle_and_by_build_check(name, tmp_path, monkeypatch):
    d = tmp_path / "CH2"
    shutil.copytree(TAB, d)
    assert build.check(d) == []  # контроль: без мутации зелёный
    MUTANTS[name](monkeypatch)
    assert _problems(_generated()), "оракул не поймал мутанта"
    assert build.check(d), "build.check не поймал мутанта"


def test_mutant_tamper_table_row_caught_by_oracle():
    rows = _rows()
    for r in rows:
        if r["series_id"] == R2 and r["parameter"] == "learning_rate":
            r["actual"] = r["actual"].replace("0.0276977", "0.118086", 1)
    assert _problems(rows)


# ---- (4) числа QLIKE таблиц 2.x равны версии коммита 4930f746c
def _show(path):
    r = subprocess.run(["git", "show", f"{PREV}:{path}"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"нет git или коммита {PREV}: {r.stderr.strip()[:100]}")
    return r.stdout


def test_qlike_numbers_and_other_tables_equal_commit_4930f746c():
    old = json.loads(_show(f"{REL}/SNAPSHOT.json"))
    new = _j(TAB / build.SNAP)
    assert new["fix"] == old["fix"] and new["slozhnost"] == old["slozhnost"] and new["pins_hard"] == old["pins_hard"]
    assert sum(1 for h in new["fix"] for v in new["fix"][h]["versions"] if v.get("m17_full_cal") is not None) > 20  # сравнение не пустое
    for f in sorted(TAB.glob("*.csv")):
        if f.name == "2_8_gbm.csv":
            continue
        assert f.read_text(encoding="utf-8") == _show(f"{REL}/{f.name}"), f.name
    prev = list(csv.DictReader(_show(f"{REL}/2_8_gbm.csv").splitlines()))
    assert _rest_equal(prev, _rows()) and len(_keep(prev)) > 50
    assert [r for r in prev if r["series_id"] in (R2, GF)] != [r for r in _rows() if r["series_id"] in (R2, GF)]  # правка действительно есть
    for sid in FOUR:
        assert [r for r in prev if r["series_id"] == sid] != [r for r in _rows() if r["series_id"] == sid], sid


# ---- (5) расширение допустимого: ровно четыре версии Л14-К2, с оракулом по метаданным
FOUR = {"UPR8.XG22.L6": "UPR8/UPR8.XG22.L6_dev_s42.json", "UPR8.XG1.I120": "UPR8/UPR8.XG1.I120_dev_s42.json",
        "UPR8.XG5.I5": "UPR8/UPR8.XG5.I5_dev_s42.json", "UPR10.LG22.T400": "UPR10/UPR10.LG22.T400.dev.s42.json"}
HPX = ("max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_alpha", "reg_lambda")
HPL = ("num_leaves", "learning_rate", "subsample", "colsample_bytree", "min_child_samples", "reg_alpha", "reg_lambda")
STALE = ("нет файла метаданных ряда",)


def _keep(rows):
    return [r for r in rows if not (r["series_id"] in (R2, GF) and r["h"] == "5") and r["series_id"] not in FOUR]


def _rest_equal(prev, cur):
    """Вне R2/GF175 h5 и четырёх версий — строки равны; у четырёх версий меняться могут только actual и actual_source."""
    free = ("actual", "actual_source")
    strip = lambda rows: [{k: v for k, v in r.items() if k not in free} for r in rows if r["series_id"] in FOUR]  # noqa: E731
    return _keep(prev) == _keep(cur) and strip(prev) == strip(cur)


def _four_problems(rows):
    """Оракул прямым чтением json: источник существует, период переобучения = cfg.refit, числа HP = метаданным, без значения — без числа."""
    bad = []
    for sid, rel in FOUR.items():
        rs = [{k: str(v) for k, v in r.items()} for r in rows if r["series_id"] == sid]
        if len(rs) != 15:
            bad.append(f"{sid}: строк {len(rs)}")
        p = R / rel
        if not p.exists():
            bad.append(f"{sid}: файла метаданных нет")
            continue
        d = _j(p)
        by = {r["parameter"]: r for r in rs}
        for r in rs:
            if any(m in c for c in r.values() for m in STALE) and r["parameter"] not in ("целевая функция", "метрика отбора"):
                bad.append(f"{sid} {r['parameter']}: стёртая формулировка при существующем файле")
        if rs and by.get(RETR) and by[RETR]["actual_source"] != f"data/regen/gl3v/{rel}":
            bad.append(f"{sid}: источник {by[RETR]['actual_source']!r}")
        if any(r["actual_source"] == "нет" for r in rs):
            bad.append(f"{sid}: actual_source = нет")
        refit = d["cfg"].get("refit")
        t = by.get(RETR, {}).get("actual", "")
        if refit is None:
            if "каждые" in t:
                bad.append(f"{sid}: период {t!r} при отсутствии cfg.refit")
        elif refit == 1:
            if "раз в год" not in t or "каждые" in t:
                bad.append(f"{sid}: refit 1, таблица {t!r}")
        elif f"переобучение каждые {refit} г." not in t or "раз в год" in t:
            bad.append(f"{sid}: refit {refit}, таблица {t!r}")
        hp = d.get("hp") or {}
        for k in (HPL if sid.startswith("UPR10") else HPX):
            a = by.get(k, {}).get("actual", "")
            has_num = any(ch.isdigit() for ch in a)
            if k in hp:
                if has_num and abs(float(a.split(" ")[0]) - hp[k]) > 1e-5 * max(1.0, abs(hp[k])):
                    bad.append(f"{sid} {k}: {a!r} ≠ {hp[k]}")
            elif has_num:
                bad.append(f"{sid} {k}: число {a!r} при отсутствии значения в метаданных")
    return bad


def test_four_versions_live_table_equals_metadata_oracle():
    assert _four_problems(_rows()) == []


def test_four_versions_known_refit_values():  # оракул не пустой
    assert [_j(R / rel)["cfg"].get("refit") for rel in FOUR.values()] == [2, 1, 1, None]


def test_four_versions_hp_rows_do_not_show_numbers_absent_in_metadata():
    t = {r["parameter"]: r["actual"] for r in _rows() if r["series_id"] == "UPR10.LG22.T400"}
    assert "hp" not in _j(R / FOUR["UPR10.LG22.T400"]) and not any(ch.isdigit() for k in HPL for ch in t[k])


def _gen_four(mp, name):
    if name == "refit_XG22_как_1":
        o = collect._cfg_only

        def f(sid, h, out):
            r = o(sid, h, out)
            return {**r, "retr": 1} if sid == "UPR8.XG22.L6" else r
        mp.setattr(collect, "_cfg_only", f)
    else:  # путь метаданных UPR8 не найден
        o = collect._cfg_path
        mp.setattr(collect, "_cfg_path", lambda sid: None if sid.startswith("UPR8.XG") else o(sid))


@pytest.mark.parametrize("name", ["refit_XG22_как_1", "путь_UPR8_не_найден"])
def test_four_versions_mutants_caught(name, tmp_path, monkeypatch):
    d = tmp_path / "CH2"
    shutil.copytree(TAB, d)
    assert build.check(d) == [] and _four_problems(_generated()) == []
    _gen_four(monkeypatch, name)
    assert _four_problems(_generated()), "оракул не поймал мутанта"
    assert build.check(d), "build.check не поймал мутанта"


def test_mutant_fifth_version_row_changed_is_caught_by_base_comparison():
    prev = _rows()  # в качестве базы — живая таблица; «новая» отличается строкой неразрешённой версии
    assert _rest_equal(prev, _rows())
    cur = _rows()
    i = next(i for i, r in enumerate(cur) if r["series_id"] == "T2S5.S1" and r["parameter"] == RETR)
    cur[i] = {**cur[i], "actual": cur[i]["actual"] + "; переобучение каждые 2 г."}
    assert not _rest_equal(prev, cur)


def test_mutant_allowed_version_other_column_changed_is_caught():
    cur = _rows()
    i = next(i for i, r in enumerate(cur) if r["series_id"] == "UPR8.XG22.L6")
    cur[i] = {**cur[i], "recommended": "нет"}
    assert not _rest_equal(_rows(), cur)


def test_mutant_oracle_catches_tampered_four_rows():
    for sid, key, val in (("UPR8.XG22.L6", RETR, "split=не задан; шаг — один год (переобучение раз в год)"),
                          ("UPR8.XG1.I120", "learning_rate", "0.5"), ("UPR10.LG22.T400", "num_leaves", "182")):
        rows = [{**r, "actual": val} if (r["series_id"] == sid and r["parameter"] == key) else r for r in _rows()]
        assert _four_problems(rows), (sid, key)
