"""Л14-Т: таблица 2.8 (`TAB/CH2/2_8_gbm.csv`), строки LightGBM h5 T3S2.R2 и UPR8.LG5.GF175 — верны по метаданным и коду.

Оракул — прямое чтение json метаданных (`T3/T3S2.R2*.h5.s*.json`, `U/Us.L4.h5.s*.json`, `UPR8/...GF175...json`) и `t3s2/spec.py::spec_of`;
`t2tab/collect.py` как источник ожиданий не используется (только как объект мутаций). Боевые файлы тест не пишет: мутации — monkeypatch, копии в tmp_path.
"""
import ast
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
META_EXTRA = {  # метаданные, лежащие не по шаблону `*/{sid}[._]*.json` (прямые пути, не из таблицы)
    "T2S2.D1": ["U/T2S2/D1_h5.json"], "T2S4.Kc": ["U/T2S4/Kc_h22.json"],
    "T3c5.F2f": ["T3/T3c5.RG4f.full.h1.s42.json"], "T3c3.F3": ["T3/T3c3.NOES.full.h22.s42.json"]}


def _meta_paths(sid):
    return sorted({*R.glob(f"*/{sid}[._]*.json"), *(R / x for x in META_EXTRA.get(sid, []))})


def _expected_retr(sid, h):
    """Период переобучения по метаданным ряда: state.retr / cfg.refit; None — поля нет (или файла нет)."""
    vals = set()
    for p in _meta_paths(sid):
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


def _retr_bad(rows, sid, h):
    """Период в строке RETR против cfg.refit / state.retr из метаданных (чтение json прямое); пусто — верно."""
    text = [r["actual"] for r in rows if r["series_id"] == sid and r["h"] == str(h) and r["parameter"] == RETR]
    if len(text) != 1:
        return [f"{sid}: строк RETR {len(text)}"]
    t, n = text[0], _expected_retr(sid, h)
    if n is None:  # поля в метаданных нет — «каждые N г.» утверждать нельзя
        return [f"{sid}: {t!r} при отсутствии поля"] if "каждые" in t else []
    if n == 1:
        return [f"{sid}: refit 1, {t!r}"] if "раз в год" not in t or "каждые" in t else []
    return [f"{sid}: refit {n}, {t!r}"] if f"переобучение каждые {n} г." not in t or "раз в год" in t else []


@pytest.mark.parametrize("sid,h", [(s, h) for s, h in _ALL])
def test_retrain_period_consistent_with_series_metadata(sid, h):
    assert _retr_bad(_rows(), sid, h) == []


def test_retr_oracle_reads_kc_and_d1_from_u_metadata_not_from_table():
    assert (_expected_retr("T2S4.Kc", 22), _expected_retr("T2S2.D1", 5)) == (2, 1)  # cfg.refit в U/T2S4/Kc_h22.json, U/T2S2/D1_h5.json
    assert _j(R / "U/T2S4/Kc_h22.json")["cfg"]["refit"] == 2 and _j(R / "U/T2S2/D1_h5.json")["cfg"]["refit"] == 1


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
    assert len(prev) == len(_rows()) and _rest_equal(prev, _rows()) and len(_keep(prev)) > 20  # допустимо — ровно ALLOWED, только actual/actual_source
    for sid in ALLOWED:  # правка по каждой названной версии действительно есть
        assert [r for r in prev if r["series_id"] == sid] != [r for r in _rows() if r["series_id"] == sid], sid
    for sid in ("T3c5.F2f", "T3c3.F3"):  # значения этих версий закреплены: равны базе
        assert [r for r in prev if r["series_id"] == sid] == [r for r in _rows() if r["series_id"] == sid], sid


# ---- (5) расширение допустимого: ровно четыре версии Л14-К2, с оракулом по метаданным
FOUR = {"UPR8.XG22.L6": "UPR8/UPR8.XG22.L6_dev_s42.json", "UPR8.XG1.I120": "UPR8/UPR8.XG1.I120_dev_s42.json",
        "UPR8.XG5.I5": "UPR8/UPR8.XG5.I5_dev_s42.json", "UPR10.LG22.T400": "UPR10/UPR10.LG22.T400.dev.s42.json"}
HPX = ("max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_alpha", "reg_lambda")
HPL = ("num_leaves", "learning_rate", "subsample", "colsample_bytree", "min_child_samples", "reg_alpha", "reg_lambda")
STALE = ("нет файла метаданных ряда", "нет в метаданных", "нет данных", "значений HP в них нет")  # у четырёх версий метаданные есть: утверждать отсутствие нельзя


# версии, названные в гейтах Л14-К, Л16-К, Л16-К2, Л16-К3 (девять); у них меняются только actual / actual_source
ALLOWED = {R2, GF, *FOUR, "T2S5.S1", "T2S2.D1", "T2S4.Kc"}


def _keep(rows):
    return [r for r in rows if r["series_id"] not in ALLOWED]


def _rest_equal(prev, cur):
    """Вне ALLOWED — строки равны базе; у ALLOWED меняться могут только actual и actual_source."""
    free = ("actual", "actual_source")
    strip = lambda rows: [{k: v for k, v in r.items() if k not in free} for r in rows if r["series_id"] in ALLOWED]  # noqa: E731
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
        if any(ch.isdigit() for ch in by.get("n_estimators", {}).get("actual", "")):  # число деревьев в таблицу не переносится
            bad.append(f"{sid} n_estimators: число в ячейке деревьев")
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
    i = next(i for i, r in enumerate(cur) if r["series_id"] == "T3c5.F2f" and r["parameter"] == RETR)  # версия вне ALLOWED
    cur[i] = {**cur[i], "actual": cur[i]["actual"] + "; переобучение каждые 2 г."}
    assert not _rest_equal(prev, cur)
    cur = _rows()
    i = next(i for i, r in enumerate(cur) if r["series_id"] == "T2S2.D1" and r["parameter"] == "версия пакета")  # ALLOWED, но столбец не actual
    cur[i] = {**cur[i], "recommended": cur[i]["recommended"] + " (изменено)"}
    assert not _rest_equal(prev, cur)


def test_mutant_allowed_version_other_column_changed_is_caught():
    cur = _rows()
    i = next(i for i, r in enumerate(cur) if r["series_id"] == "UPR8.XG22.L6")
    cur[i] = {**cur[i], "recommended": "нет"}
    assert not _rest_equal(_rows(), cur)


def test_mutant_oracle_catches_tampered_four_rows():
    for sid, key, val in (("UPR8.XG22.L6", RETR, "split=не задан; шаг — один год (переобучение раз в год)"),
                          ("UPR8.XG1.I120", "learning_rate", "0.5"), ("UPR10.LG22.T400", "num_leaves", "182"),
                          ("UPR10.LG22.T400", "num_leaves", "нет в метаданных"), ("UPR10.LG22.T400", "n_estimators", "392")):
        rows = [{**r, "actual": val} if (r["series_id"] == sid and r["parameter"] == key) else r for r in _rows()]
        assert _four_problems(rows), (sid, key)
        assert _five_problems(rows), (sid, key)  # «182» больше не «подмена значения», а любая цифра в нейтральной ячейке


# ---- (6) Л16-К: пять версий — HP и деревья в таблицу не перенесены; нейтральная фраза; период — из cfg.refit
NEUT = "в таблицу не перенесено; см. метаданные ряда"
FIVE = {**FOUR, "UPR8.LG5.GF175": "UPR8/UPR8.LG5.GF175_dev_s42.json"}
BANNED = ("нет в метаданных", "нет данных", "значений HP в них нет", "нет файла метаданных")


def _five_problems(rows):
    """Прямое чтение json: источник существует, ячейки HP и деревьев = нейтральной фразе без цифр, период = cfg.refit, запретных фраз нет."""
    bad = []
    for sid, rel in FIVE.items():
        rs = {r["parameter"]: {k: str(v) for k, v in r.items()} for r in rows if r["series_id"] == sid}
        p = R / rel
        if not p.exists() or not rs:
            bad.append(f"{sid}: файла/строк нет")
            continue
        for r in rs.values():
            for c in r.values():
                if any(b in c for b in BANNED):
                    bad.append(f"{sid} {r['parameter']}: запретная формулировка {c!r}")
        if rs[RETR]["actual_source"] != f"data/regen/gl3v/{rel}":
            bad.append(f"{sid}: actual_source {rs[RETR]['actual_source']!r}")
        for k in (HPL if sid.startswith(("UPR10", "UPR8.LG")) else HPX) + ("n_estimators",):
            a = rs.get(k, {}).get("actual", "")
            if a != NEUT or any(ch.isdigit() for ch in a):
                bad.append(f"{sid} {k}: {a!r} ≠ нейтральной фразе")
        refit = _j(p)["cfg"].get("refit")
        t = rs[RETR]["actual"]
        if refit is None:
            if "каждые" in t or "раз в год" in t or "не утверждается" not in t:
                bad.append(f"{sid}: refit не задан, таблица {t!r}")
        elif refit == 1:
            if "раз в год" not in t or "каждые" in t:
                bad.append(f"{sid}: refit 1, таблица {t!r}")
        elif f"переобучение каждые {refit} г." not in t or "раз в год" in t:
            bad.append(f"{sid}: refit {refit}, таблица {t!r}")
    return bad


def test_five_versions_live_table_neutral_and_equal_metadata_oracle():
    assert _five_problems(_rows()) == []


def test_five_versions_known_refit_values():  # оракул не пустой
    assert [_j(R / rel)["cfg"].get("refit") for rel in FIVE.values()] == [2, 1, 1, None, 2]


def _csv_check(tmp_path, rows):
    d = tmp_path / "CH2"
    shutil.copytree(TAB, d)
    assert build.check(d) == []
    with open(d / "2_8_gbm.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return build.check(d)


def _edit(sid, param, val):
    return [{**r, "actual": val} if (r["series_id"] == sid and r["parameter"] == param) else r for r in _rows()]


@pytest.mark.parametrize("name,sid,param,val", [
    ("фраза_нет_в_метаданных_T400_num_leaves", "UPR10.LG22.T400", "num_leaves", "нет в метаданных"),
    ("число_392_в_деревьях_T400", "UPR10.LG22.T400", "n_estimators", "392"),
    ("HP_перенесено_в_XG22_L6", "UPR8.XG22.L6", "max_depth", "3"),
    ("деревья_перенесены_в_XG22_L6", "UPR8.XG22.L6", "n_estimators", "среднее 51 (мин 40, макс 60)"),
])
def test_five_mutants_caught_by_oracle_and_build_check(name, sid, param, val, tmp_path):
    rows = _edit(sid, param, val)
    assert _five_problems(rows), f"{name}: оракул не поймал"
    assert _csv_check(tmp_path, rows), f"{name}: build.check не поймал"


def test_five_mutant_cfg_leaves_value_copied_into_cell_is_caught():  # cfg.leaves = 6 у XG22.L6 перенесено в ячейку
    leaves = _j(R / FIVE["UPR8.XG22.L6"])["cfg"]["leaves"]
    assert leaves == 6 and _five_problems(_edit("UPR8.XG22.L6", "n_estimators", str(leaves)))


def test_five_mutant_refit_xg22_read_as_1_caught_by_oracle_and_build_check(tmp_path, monkeypatch):
    d = tmp_path / "CH2"
    shutil.copytree(TAB, d)
    assert build.check(d) == [] and _five_problems(_generated()) == []
    _gen_four(monkeypatch, "refit_XG22_как_1")
    assert _five_problems(_generated()) and build.check(d)


# ---- (7) общий оракул: утверждение «нет» в ячейке сверяется с метаданными прямым чтением
ABS = {"нет в метаданных": "hp", "нет данных": "trees", "нет файла метаданных": "file"}
TREE_KEYS = ("n_estimators", "trees", "n_trees", "ntrees")


OBJ_KEYS = ("objective", "eval_metric", "metric", "loss")  # что искали по «целевая функция» (ключи метаданных, подстрока)
MET_KEYS = ("eval_metric", "metric", "early_stop", "es_metric")  # по «метрика отбора»


def _all_keys(o, acc):
    if isinstance(o, dict):
        for k, v in o.items():
            acc.add(str(k).lower())
            _all_keys(v, acc)
    elif isinstance(o, list):
        for v in o:
            _all_keys(v, acc)
    return acc


def _meta_files(sid, h):
    out = []
    for p in _meta_paths(sid):
        d = _j(p)
        cfg = d.get("cfg") if isinstance(d.get("cfg"), dict) else {}
        if cfg.get("h") not in (None, h) or d.get("h") not in (None, h):
            continue
        out.append(d)
    return out


def _blocks(d):
    sp = d.get("spec") if isinstance(d.get("spec"), dict) else {}
    hba = sp.get("hp_by_year") if isinstance(sp.get("hp_by_year"), dict) else {}
    cand = [d.get("hp"), sp.get("hp"), *hba.values(), *(d.get("models") or []), *(d.get("steps") or []), d.get("cfg"), sp]
    return [b for b in cand if isinstance(b, dict)]


def _has(d, keys):
    return any(k in b and b[k] is not None for b in _blocks(d) for k in keys)


def _is_claim(a):
    return a.startswith("нет") or any(p in a for p in ABS)


def _source_claim_problems(r, metas, sid):
    """«нет источника … (искали: …)» и «нет» у версии пакета: в метаданных версии нет соответствующих ключей."""
    a, par = r["actual"], r["parameter"]
    if not metas:
        return [f"{sid} {par}: нет файла метаданных для проверки утверждения"]
    keys = set().union(*(_all_keys(d, set()) for d in metas))
    if a.startswith("нет источника"):
        if "(искали:" not in a:
            return [f"{sid} {par}: «нет источника» без перечня «искали»"]
        wanted = {"целевая функция": OBJ_KEYS, "метрика отбора": MET_KEYS}.get(par)
        if wanted is None:
            return [f"{sid} {par}: «нет источника» для неизвестного параметра"]
    elif a == "нет" and par == "версия пакета":
        wanted = ("version",)
    else:
        return [f"{sid} {par}: неразобранное утверждение отсутствия {a!r}"]
    hit = sorted(k for k in keys if any(w in k for w in wanted))
    return [f"{sid} {par}: «{a[:20]}», а в метаданных есть ключи {hit}"] if hit else []


def _absence_problems(rows, sid, h, metas=None):
    bad = []
    metas = _meta_files(sid, h) if metas is None else metas
    for r in (r for r in rows if r["series_id"] == sid and r["h"] == str(h)):
        if r["actual"].startswith("нет") and not any(p in r["actual"] for p in ABS):
            bad += _source_claim_problems(r, metas, sid)
        for phrase, kind in ABS.items():
            if phrase not in r["actual"]:
                continue
            if kind == "file" and metas:
                bad.append(f"{sid} {r['parameter']}: «{phrase}», а файл метаданных есть")
            elif kind == "hp" and any(_has(d, (r["parameter"],)) for d in metas):
                bad.append(f"{sid} {r['parameter']}: «{phrase}», а значение в метаданных есть")
            elif kind == "trees" and any(_has(d, TREE_KEYS) for d in metas):
                bad.append(f"{sid} {r['parameter']}: «{phrase}», а число деревьев в метаданных есть")
    return bad


_ABS_VERS = sorted({(r["series_id"], int(r["h"])) for r in _rows() if _is_claim(r["actual"])})  # версии с любым утверждением отсутствия
_ALL_VERS = sorted({(r["series_id"], int(r["h"])) for r in _rows()})
NEUTRAL8 = {"T2S5.S1", "UPR8.XG1.I120", "UPR8.XG5.I5", "UPR8.XG22.L6", "T2S2.D1", "T2S4.Kc", "UPR8.LG5.GF175", "UPR10.LG22.T400"}  # по гейтам Л16-К…К3


@pytest.mark.parametrize("sid,h", _ABS_VERS)
def test_absence_claims_in_table_match_metadata(sid, h):
    assert _absence_problems(_rows(), sid, h) == []


def _sub(rows, sid, par, val):
    return [{**r, "actual": val} if (r["series_id"] == sid and r["parameter"] == par) else r for r in rows]


def test_absence_statements_of_metadata_kind_are_gone_and_source_claims_remain():
    rows = _rows()
    assert not [r for r in rows if any(p in c for c in r.values() for p in (*ABS, "значений HP в них нет"))]  # пустой перечень — допустимо
    src = [r for r in rows if r["actual"].startswith("нет источника")]
    assert len(src) == 2 * len(NEUTRAL8) and all("(искали:" in r["actual"] for r in src)
    assert {r["parameter"] for r in src} == {"целевая функция", "метрика отбора"}
    assert len(_ABS_VERS) == 8 and {s for s, _ in _ABS_VERS} == NEUTRAL8  # оракул не пуст: проверяет утверждения восьми версий


def test_absence_oracle_mutant_file_phrase_caught_for_every_version_with_file():
    for sid, h in _ALL_VERS:
        assert _meta_files(sid, h), sid  # у всех версий таблицы файл метаданных существует
        assert _absence_problems(_sub(_rows(), sid, RETR, "нет файла метаданных ряда"), sid, h), sid


def test_absence_oracle_mutant_not_in_metadata_caught_in_hp_cell():
    caught = []
    for sid, h in _ALL_VERS:
        par = next(p for p in ("max_depth", "num_leaves") if any(r["series_id"] == sid and r["parameter"] == p for r in _rows()))
        if any(_has(d, (par,)) for d in _meta_files(sid, h)):  # значение в метаданных есть ⇒ «нет в метаданных» ложно
            assert _absence_problems(_sub(_rows(), sid, par, "нет в метаданных"), sid, h), sid
            caught.append(sid)
    # у GF175 в метаданных нет значений HP (только cfg.leaves), у R2 они в U/Us.L4 — «нет в метаданных» там не опровергается файлом версии
    assert set(caught) >= NEUTRAL8 - {GF}, caught


def test_absence_oracle_mutant_no_data_in_trees_cell_caught():
    caught = [sid for sid, h in _ALL_VERS if any(_has(d, TREE_KEYS) for d in _meta_files(sid, h))
              and _absence_problems(_sub(_rows(), sid, "n_estimators", "нет данных"), sid, h)]
    assert set(caught) >= NEUTRAL8 - {"UPR10.LG22.T400"} | {R2}, caught


def test_absence_oracle_mutant_source_claim_with_key_present_caught():
    for sid, h in _ABS_VERS:
        for par, key in (("целевая функция", "objective"), ("метрика отбора", "eval_metric")):
            assert _absence_problems(_rows(), sid, h, metas=[{"cfg": {key: "x"}}]), (sid, par)  # ключ найден ⇒ «нет источника» ложно
        assert _absence_problems(_rows(), sid, h, metas=[]), sid  # без файла метаданных утверждение непроверяемо ⇒ красное


def test_retr_mutant_kc_changed_to_yearly_caught_by_oracle():
    rows = _sub(_rows(), "T2S4.Kc", RETR, "split=не задан в метаданных; шаг — один год (переобучение раз в год)")
    assert _retr_bad(rows, "T2S4.Kc", 22) and _retr_bad(_rows(), "T2S4.Kc", 22) == []
    assert _retr_bad(_sub(_rows(), "T2S2.D1", RETR, "шаг — один год; переобучение каждые 2 г."), "T2S2.D1", 5)


def test_number_in_neutral_cell_caught_for_every_neutral_version():
    for sid in sorted(NEUTRAL8):
        pars = [r["parameter"] for r in _rows() if r["series_id"] == sid and (r["parameter"] in (*HPX, *HPL) or r["parameter"] == "n_estimators")]
        assert len(pars) == 8, (sid, pars)
        for par in pars:
            assert _neutral_problems(_sub(_rows(), sid, par, "12")), (sid, par)
            assert _neutral_problems(_sub(_rows(), sid, par, "нет в метаданных")), (sid, par)


# ---- (8) нейтральное обращение и закреплённые значения
def _neutral_problems(rows):
    bad = []
    got = {r["series_id"] for r in rows if r["parameter"] == "n_estimators" and r["actual"] == NEUT}
    if got != NEUTRAL8:
        bad.append(f"нейтральные версии {sorted(got ^ NEUTRAL8)}")
    for r in rows:
        if r["series_id"] in NEUTRAL8 and (r["parameter"] in (*HPX, *HPL) or r["parameter"] == "n_estimators"):
            if r["actual"] != NEUT or any(ch.isdigit() for ch in r["actual"]):
                bad.append(f"{r['series_id']} {r['parameter']}: {r['actual']!r}")
            if not (ROOT / r["actual_source"]).exists():
                bad.append(f"{r['series_id']}: actual_source {r['actual_source']!r} не существует")
    return bad


def test_neutral_versions_from_table_equal_gate_list_and_have_no_numbers():
    assert _neutral_problems(_rows()) == []


def test_pinned_versions_f2f_f3_r2_keep_values_equal_metadata():
    rows = _rows()
    by = lambda sid: {r["parameter"]: r["actual"] for r in rows if r["series_id"] == sid}  # noqa: E731
    for sid, rel, name in (("T3c5.F2f", "T3/T3c5.RG4f.full.h1.s42.json", "T3c5.RG4f"), ("T3c3.F3", "T3/T3c3.NOES.full.h22.s42.json", "T3c3.NOES")):
        t = [s["n_trees"] for s in _j(R / rel)["steps"] if 2017 <= s["year"] <= 2025]
        assert by(sid)["n_estimators"] == f"среднее {_g(sum(t) / len(t))} (мин {min(t)}, макс {max(t)})", sid
        assert (ROOT / next(r["actual_source"] for r in rows if r["series_id"] == sid)).exists()
    p = _j(ROOT / "moex_volatility/models/lightgbm/params_h22.json")
    for k in HPL:
        assert by("T3c3.F3")[k] == _g(p[k]), k
    assert by("T3c5.F2f")["num_leaves"].split(" ")[0] == "7" and by(R2)["n_estimators"] == _r2_expect()["trees"]


# ---- (9) Л17-Т: значение строк R2 воспроизводится ТОЛЬКО из файлов, названных в actual_source этой строки
def _named(r):
    return [ROOT / x.strip() for x in r["actual_source"].split(";")]


def _nj(r):
    """Названные файлы строки → [(путь, json)]; отсутствие файла — проблема на стороне вызывающего."""
    return [(p, _j(p)) for p in _named(r) if p.exists() and p.suffix == ".json"]


def _hp22(r):
    for _, d in _nj(r):
        v = ((d.get("spec") or {}).get("hp_by_year") or {}).get("2022") if isinstance(d, dict) else None
        if v:
            return v
    return None


def _trees_text(r):
    t = [s["n_trees"] for _, d in _nj(r) for s in (d.get("steps") or []) if 2017 <= s["year"] <= 2025]
    return f"среднее {_g(sum(t) / len(t))} (мин {min(t)}, макс {max(t)})" if t else None


def _fix_row(r):
    for _, d in _nj(r):
        for v in d.get("versions", []):
            if v.get("series_id") == R2:
                return v
    return None


def _find_key(o, key):
    if isinstance(o, dict):
        return ([o[key]] if key in o else []) + [x for v in o.values() for x in _find_key(v, key)]
    if isinstance(o, list):
        return [x for v in o for x in _find_key(v, key)]
    return []


def _patience_in_code(r):
    """Числа PATIENCE из названных .py (AST: присваивание константы), без импорта."""
    out = []
    for p in _named(r):
        if p.suffix == ".py" and p.exists():
            for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PATIENCE" for t in n.targets) and isinstance(n.value, ast.Constant):
                    out.append(n.value.value)
    return out


def _metric_row_problem(r, ds):
    """metric и esy — из spec названного json; patience — из названного кода; лишних частей в ячейке нет."""
    a = r["actual"]
    sp = [d["spec"] for d in ds if isinstance(d.get("spec"), dict) and "metric" in d["spec"] and "esy" in d["spec"]]
    if len(sp) != 1:
        return f"метрика отбора: metric/esy в spec названных json не найдены ({len(sp)})"
    pat = _patience_in_code(r)
    if len(pat) != 1:
        return f"метрика отбора: patience в названном коде не найден ({pat})"
    e = f"{sp[0]['metric']} (умолчание) на блоке ES (esy={sp[0]['esy']}); patience {pat[0]} (t3/core.py, fit_step)"
    return "" if a == e else f"метрика отбора: {a!r} ≠ {e!r}"


def _r2_row_problem(r):
    """Пустая строка — значение `actual` воспроизведено заново из названных файлов; иначе причина."""
    par, a = r["parameter"], r["actual"]
    miss = [str(p) for p in _named(r) if not p.exists()]
    if miss:
        return f"{par}: названного файла нет {miss}"
    if par in HP7:
        hp = _hp22(r)
        if hp is None:
            return f"{par}: в названных файлах нет spec.hp_by_year['2022']"
        return "" if a.split(" ")[0] == _g(hp[par]) else f"{par}: {a.split(' ')[0]!r} ≠ {_g(hp[par])}"
    if par == "n_estimators":
        e = _trees_text(r)
        return "" if e == a else f"{par}: {a!r} ≠ {e!r} (steps названных файлов)"
    if par in ("число признаков", "калибровка (КЛ)"):
        v = _fix_row(r)
        if v is None:
            return f"{par}: в названных файлах нет версии {R2}"
        e = str(int(v["n_inputs"])) if par == "число признаков" else v["kl"]
        return "" if a == e else f"{par}: {a!r} ≠ {e!r}"
    ds = [d for _, d in _nj(r)]
    if par == "метрика отбора":
        return _metric_row_problem(r, ds)
    if par == "целевая функция":
        ok = ds and all(not _find_key(d, k) for d in ds for k in ("objective", "metric", "eval_metric"))
        if not ok:
            return f"{par}: в названном файле нет params без objective/metric"
        return "" if a.startswith("L2 (regression)") and "не заданы" in a else f"{par}: {a!r}"
    if par == RETR:
        retr = {d["state"]["retr"] for d in ds if isinstance(d.get("state"), dict) and "retr" in d["state"]}
        split = {d["spec"]["split"] for d in ds if isinstance(d.get("spec"), dict) and "split" in d["spec"]}
        ok = len(retr) == 1 and f"переобучение каждые {next(iter(retr))} г." in a and len(split) == 1 and f"split={next(iter(split))}" in a
        return "" if ok else f"{par}: retr {retr}, split {split} ≠ {a!r}"
    if par == "происхождение значений параметров":
        com = [d for d in ds if isinstance(d.get("state"), dict) and d["state"].get("hp") == "common"]
        us = [p for p, d in _nj(r) if (d.get("spec") or {}).get("hp_by_year")]
        ok = com and us and "state.hp = common" in a and all(str(p.relative_to(ROOT)) in a for p in us)
        return "" if ok else f"{par}: {a!r}"
    if par == "версия пакета":
        v = [d["lightgbm"] for d in ds if "lightgbm" in d]
        return "" if v and a == v[0] else f"{par}: {a!r} ≠ {v}"
    return f"{par}: нет правила воспроизведения"


_R2_PARS = [r["parameter"] for r in _rows() if r["series_id"] == R2]


@pytest.mark.parametrize("par", _R2_PARS)
def test_r2_value_reproduced_from_named_source_only(par):
    r = next(r for r in _rows() if r["series_id"] == R2 and r["parameter"] == par)
    assert _r2_row_problem(r) == ""


def test_r2_has_all_15_rows_covered_by_oracle():
    assert len(_R2_PARS) == 15
    assert not [p for p in _R2_PARS if _r2_row_problem(next(r for r in _rows() if r["series_id"] == R2 and r["parameter"] == p)).endswith("нет правила воспроизведения")]


# остальные версии: названные файлы существуют; период переобучения — из названного файла
_VERS = sorted({(r["series_id"], int(r["h"])) for r in _rows()})


def _missing_sources(rows):
    return [f"{r['series_id']} {r['parameter']}: {p}" for r in rows for p in _named(r) if not p.exists()]


def _retr_named_bad(rows, sid, h):
    r = [r for r in rows if r["series_id"] == sid and r["h"] == str(h) and r["parameter"] == RETR][0]
    vals = set()
    for _, d in _nj(r):
        st, cfg = d.get("state"), d.get("cfg")
        for v in ((st.get("retr") if isinstance(st, dict) else None), (cfg.get("refit") if isinstance(cfg, dict) else None)):
            if v is not None:
                vals.add(int(v))
    t = r["actual"]
    if len(vals) > 1:
        return [f"{sid}: в названных файлах разные периоды {vals}"]
    n = vals.pop() if vals else None
    if n is None:
        return [f"{sid}: {t!r} при отсутствии поля"] if "каждые" in t else []
    if n == 1:
        return [] if "раз в год" in t and "каждые" not in t else [f"{sid}: refit 1, {t!r}"]
    return [] if f"переобучение каждые {n} г." in t and "раз в год" not in t else [f"{sid}: refit {n}, {t!r}"]


@pytest.mark.parametrize("sid,h", _VERS)
def test_every_named_source_exists_and_retr_matches_named_file(sid, h):
    rows = [r for r in _rows() if r["series_id"] == sid and r["h"] == str(h)]
    assert rows and _missing_sources(rows) == []
    assert _retr_named_bad(_rows(), sid, h) == []


# ---- мутанты оракула источника (правка строк в памяти; боевые файлы не пишутся)
def _src(rows, par, src, sid=R2):
    return [{**r, "actual_source": src} if (r["series_id"] == sid and r["parameter"] == par) else r for r in rows]


def test_mutant_r2_trees_source_back_to_us_l4_caught_by_oracle():
    us = "data/regen/gl3v/U/Us.L4.h5.s42.json"
    r = next(r for r in _src(_rows(), "n_estimators", us) if r["series_id"] == R2 and r["parameter"] == "n_estimators")
    assert _trees_text(r) == "среднее 213.333 (мин 30, макс 332)"  # по Us.L4 выходит 213,33
    p = _r2_row_problem(r)
    assert "251.778" in p and "213.333" in p  # значение ячейки ≠ воспроизведённому из названного файла


def test_mutant_r2_hp_source_without_hp_by_year_caught_by_oracle():
    for par in HP7:
        r = next(r for r in _src(_rows(), par, "data/regen/gl3v/T3/T3S2.R2.h5.s42.json") if r["series_id"] == R2 and r["parameter"] == par)
        assert "hp_by_year" in _r2_row_problem(r), par


def test_mutant_nonexistent_named_file_caught_for_r2_and_all_versions():
    r = next(r for r in _src(_rows(), "n_estimators", "data/regen/gl3v/T3/T3S2.R2.NET.h5.s42.json") if r["series_id"] == R2 and r["parameter"] == "n_estimators")
    assert "названного файла нет" in _r2_row_problem(r)
    for sid, h in _VERS:
        bad = _src(_rows(), RETR, "data/regen/gl3v/NET/нет_такого.json", sid)
        assert _missing_sources([r for r in bad if r["series_id"] == sid]), sid
    assert _retr_named_bad(_src(_rows(), RETR, "data/regen/gl3v/U/Us.L4.h5.s42.json", "UPR8.XG22.L6"), "UPR8.XG22.L6", 22)  # другой файл ⇒ другой период


def _metric_row(src=None, actual=None):
    r = next(r for r in _rows() if r["series_id"] == R2 and r["parameter"] == "метрика отбора")
    return {**r, **({"actual_source": src} if src else {}), **({"actual": actual} if actual else {})}


def test_metric_row_ok_and_mutants_caught():
    assert _r2_row_problem(_metric_row()) == ""
    ok = _metric_row()["actual"]
    assert _r2_row_problem(_metric_row(src="moex_volatility/models/lightgbm/params_h5.json"))  # источник снова только params_h5.json
    assert _r2_row_problem(_metric_row(actual=ok.replace("esy=2", "esy=3")))
    assert _r2_row_problem(_metric_row(actual=ok.replace("patience 50", "patience 40")))
    assert _r2_row_problem(_metric_row(src="data/regen/gl3v/U/Us.L4.h5.s42.json"))  # кода среди названных нет ⇒ patience не воспроизводится
