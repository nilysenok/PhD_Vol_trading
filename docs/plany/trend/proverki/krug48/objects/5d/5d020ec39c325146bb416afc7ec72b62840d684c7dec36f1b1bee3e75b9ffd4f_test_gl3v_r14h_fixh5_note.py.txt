"""Л13-Т: пометка `hp.note` версии T3S2.R2 в FIX_h5.json — верна по метаданным и коду; остальное содержимое манифеста не тронуто; генератор даёт тот же текст.

Оракулы: прямое чтение json метаданных рядов, вызов `t3.core.make_params`, `git show 4098f1eb3`. Боевые файлы тест не пишет.
"""
import copy
import json
import re
import shutil
import subprocess

import pytest

from models_v2.gl3v.common import fix_h_hp
from models_v2.gl3v.t3 import core

ROOT = fix_h_hp.S.ROOT
MAN = ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json"
REL = "docs/otchety/gl3v/FIX/FIX_h5.json"
FREEZE = "4098f1eb3"
SID = "T3S2.R2"
SEEDS = (42, 43, 44)
STALE = ("нет источника", "значений нет", "нет значений")


def _manifest():
    return json.loads(MAN.read_text(encoding="utf-8"))


def _hp(man):
    (v,) = [x for x in man["versions"] if x.get("series_id") == SID]
    return v["hp"]


def _meta(root, seed):
    return json.loads((root / f"data/regen/gl3v/U/Us.L4.h5.s{seed}.json").read_text(encoding="utf-8"))


def _problems(hp, root):
    """Список нарушений пометки относительно метаданных и кода (пусто — пометка верна)."""
    note, bad = hp["note"], []
    for s in STALE:
        if s in note:
            bad.append(f"устаревшая фраза: {s}")
    files = re.findall(r"data/regen/gl3v/U/(Us\.L4\.h5\.s)\{([\d,]+)\}\.json", note)
    if not files:
        return bad + ["файл метаданных не назван"]
    named = [f"{p}{n}.json" for p, ns in files for n in ns.split(",")]
    if sorted(named) != [f"Us.L4.h5.s{s}.json" for s in SEEDS]:
        bad.append(f"названы не три зерна: {named}")
    hps = []
    for n in named:
        p = root / "data/regen/gl3v/U" / n
        if not p.exists():
            bad.append(f"файл не существует: {n}")
            continue
        sp = json.loads(p.read_text(encoding="utf-8")).get("spec") or {}
        if not sp.get("hp_by_year"):
            bad.append(f"нет spec.hp_by_year: {n}")
        hps.append(sp.get("hp_by_year"))
    if len({json.dumps(h, sort_keys=True) for h in hps}) > 1:
        bad.append("hp_by_year у зёрен различается")
    return bad


def test_note_has_no_stale_claims_and_names_metadata_file():
    note = _hp(_manifest())["note"]
    assert not [s for s in STALE if s in note]
    assert "Us.L4.h5.s{42,43,44}.json" in note and "spec.hp_by_year" in note
    assert _hp(_manifest())["hp_by_year"] is None  # значения в манифест не переносились


def test_named_files_exist_and_hp_by_year_equal_across_seeds():
    metas = [_meta(ROOT, s)["spec"] for s in SEEDS]
    assert all(m["hp_by_year"] for m in metas)
    assert metas[0]["hp_by_year"] == metas[1]["hp_by_year"] == metas[2]["hp_by_year"]
    assert sorted(metas[0]["hp_by_year"]) == [str(y) for y in range(2018, 2027)]  # «годы 2018–2026»
    assert _problems(_hp(_manifest()), ROOT) == []


def test_all_years_replaced_by_record_2022_and_boost_gbdt():
    sp = _meta(ROOT, 42)["spec"]
    assert sp["boost"] == "gbdt" and sp["hp"] == {}  # «hp = common»
    rec = sp["hp_by_year"]["2022"]
    # запись 2022 содержит все перекрываемые поля, названные в пометке
    for k in ("learning_rate", "num_leaves", "min_child_samples", "colsample_bytree", "subsample", "subsample_freq", "reg_alpha", "reg_lambda"):
        assert k in rec, k


def test_overridden_fields_differ_from_manifest_params_or_set_by_make_params():
    hp = _hp(_manifest())
    base = hp["params"]
    rec = _meta(ROOT, 42)["spec"]["hp_by_year"]["2022"]
    # «в базе boosting_type = dart; при обучении gbdt»
    assert base["boosting_type"] == "dart" and _meta(ROOT, 42)["spec"]["boost"] == "gbdt"
    for k in ("learning_rate", "num_leaves", "min_child_samples", "colsample_bytree", "subsample", "reg_alpha", "reg_lambda"):
        assert k in base and base[k] != rec[k], k  # действительно перекрыты другим значением
    assert "subsample_freq" not in base and rec["subsample_freq"] == 1  # «в базе его нет»
    mp = core.make_params(5, "gbdt", 42)
    assert (mp["boosting_type"], mp["random_state"], mp["n_jobs"], mp["deterministic"], mp["force_row_wise"]) == ("gbdt", 42, 1, True, True)
    assert base["n_jobs"] == -1  # n_jobs = 1 при обучении — именно перекрытие
    # «не перекрыты» max_depth, min_split_gain, n_estimators, verbosity: ни make_params, ни запись 2022 их не задают иначе
    for k in ("max_depth", "min_split_gain", "n_estimators", "verbosity"):
        assert k not in rec and mp.get(k) == base[k], k


def _oracle_sets(hp):
    """(перекрыты, не перекрыты) по коду: итоговые параметры `eng._params` R2 против базы `hp.params`, по трём зёрнам."""
    from models_v2.gl3v.t3 import eng
    from models_v2.gl3v.t3s2 import spec as S
    st = dict(S.START, hp="common", retr=2)
    sp, _, _ = S.spec_of(st)
    base = hp["params"]
    over, keys = set(), set(base)
    for seed in SEEDS:
        p = eng._params(sp, 5, seed, 2022)
        keys |= set(p)
        over |= {k for k in p if k not in base or p[k] != base[k]}
    return over, keys - over


def _note_sets(note, universe):
    """Списки из текста пометки: поля между «перекрыта» и «не перекрыты» / после «не перекрыты» до «Итоговая»."""
    assert note.count("не перекрыты") == 1 and "она перекрыта" in note
    left, right = note.split("не перекрыты")
    left = left.split("она перекрыта", 1)[1]
    right = right.split("Итоговая", 1)[0]
    tok = lambda s: set(re.findall(r"[a-z][a-z_]*", s)) & universe
    return tok(left), tok(right)


def _list_problems(note, hp):
    over, same = _oracle_sets(hp)
    got_o, got_s = _note_sets(note, over | same)
    bad = []
    if got_o != over:
        bad.append(f"перекрыты: пометка {sorted(got_o)} ≠ оракул {sorted(over)}")
    if got_s != same:
        bad.append(f"не перекрыты: пометка {sorted(got_s)} ≠ оракул {sorted(same)}")
    return bad


def test_note_lists_equal_oracle_sets():
    hp = _hp(_manifest())
    over, same = _oracle_sets(hp)
    assert {"learning_rate", "boosting_type", "subsample_freq", "n_jobs"} <= over
    assert {"max_depth", "min_split_gain", "n_estimators", "verbosity"} <= same
    assert _list_problems(hp["note"], hp) == []


def test_mutant_max_depth_moved_to_overridden_is_caught():  # М5
    hp = _hp(_manifest())
    note = hp["note"].replace("не перекрыты max_depth, ", "не перекрыты ").replace("boosting_type = gbdt (", "max_depth, boosting_type = gbdt (", 1)
    assert note != hp["note"]
    assert any("перекрыты" in p for p in _list_problems(note, hp))


def test_mutant_overridden_field_named_not_overridden_is_caught():
    hp = _hp(_manifest())
    note = hp["note"].replace("не перекрыты ", "не перекрыты learning_rate, ", 1).replace("learning_rate, num_leaves", "num_leaves", 1)
    assert note != hp["note"]
    assert any("перекрыты" in p for p in _list_problems(note, hp))


def test_manifest_without_note_equals_freeze_commit():
    r = subprocess.run(["git", "show", f"{FREEZE}:{REL}"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"нет git или коммита {FREEZE}: {r.stderr.strip()[:100]}")
    old, new = json.loads(r.stdout), _manifest()
    _hp(old)["note"] = _hp(new)["note"] = None
    assert old == new


def test_generator_note_equals_manifest():
    v = next(x for x in _manifest()["versions"] if x.get("series_id") == SID)
    b = fix_h_hp.block({"series_id": SID, "h": v["h"], "model": v["model"]})
    assert b["note"] == v["hp"]["note"]
    assert b["params"] == v["hp"]["params"] and b["hp_by_year"] is None


# ---- мутанты: проверка `_problems` на подложенных данных (копия метаданных в tmp_path)

def _copy_root(tmp_path):
    d = tmp_path / "data/regen/gl3v/U"
    d.mkdir(parents=True)
    for s in SEEDS:
        shutil.copy(ROOT / f"data/regen/gl3v/U/Us.L4.h5.s{s}.json", d)
    return tmp_path


def test_mutant_old_phrase_returned_is_caught(tmp_path):
    hp = copy.deepcopy(_hp(_manifest()))
    hp["note"] = "нет источника: " + hp["note"]
    assert any("устаревшая" in p for p in _problems(hp, _copy_root(tmp_path)))


def test_mutant_nonexistent_file_named_is_caught(tmp_path):
    hp = copy.deepcopy(_hp(_manifest()))
    hp["note"] = hp["note"].replace("Us.L4.h5.s{42,43,44}", "Us.L4.h5.s{42,43,45}")
    root = _copy_root(tmp_path)
    assert any("не существует" in p or "не три" in p for p in _problems(hp, root))
    (root / "data/regen/gl3v/U/Us.L4.h5.s44.json").unlink()
    assert any("не существует" in p for p in _problems(_hp(_manifest()), root))


def test_mutant_hp_by_year_differs_across_seeds_is_caught(tmp_path):
    root = _copy_root(tmp_path)
    p = root / "data/regen/gl3v/U/Us.L4.h5.s43.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["spec"]["hp_by_year"]["2022"]["num_leaves"] += 1
    p.write_text(json.dumps(d), encoding="utf-8")
    assert any("различается" in x for x in _problems(_hp(_manifest()), root))


def test_mutant_number_changed_with_note_is_caught_by_freeze_comparison(tmp_path):
    r = subprocess.run(["git", "show", f"{FREEZE}:{REL}"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("нет git или коммита заморозки")
    for mutate in (lambda m: _hp(m)["params"].__setitem__("learning_rate", 0.5),
                   lambda m: _hp(m).__setitem__("hp_by_year", {"2022": {}})):
        old, new = json.loads(r.stdout), _manifest()
        mutate(new)  # число изменено вместе с пометкой
        _hp(new)["note"] = "пометка согласована с подменой"
        _hp(old)["note"] = None
        _hp(new)["note"] = None
        assert old != new
