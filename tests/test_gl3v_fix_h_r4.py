"""Р4-FIX: переиздание манифестов заморозки FIX_h{1,5,22}.json (решения (42), (49), (55)). Читает боевые манифесты и архив, ряды не пересчитывает (кроме `fix_h.check`)."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from models_v2.gl3v.common import fix_h, fix_h_r4 as R4, fix_h_src as S

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/otchety/gl3v"
FIX = DOCS / "FIX"
ARH = {1: "FIX_h1_ca652fca", 5: "FIX_h5_cb783044", 22: "FIX_h22_ca652fca"}
ARH_SHA = {1: "9255070a6f1db6c7a29b7e63846c3a178201cacf9d3f14e72d46a46379efe07b", 5: "a0df83eed214c6d9bfcfd24e6dc01828aa298a47e1d8b414176f81e31d58ed4f",
           22: "8bf1c241b6f99123f03963195386584faee1e9f093b616e03d46b64a18411e6f"}  # blob-ы `gl3-v` до переиздания
NEW_OK = "ждёт проверки (Р4-V)"


def man(h: int) -> list:
    return json.loads((FIX / f"FIX_h{h}.json").read_text(encoding="utf-8"))["versions"]


def table() -> dict:
    """{(h, модель): {роль r4: (id, КЛ)}}."""
    out = {}
    for h in (1, 5, 22):
        for v in man(h):
            for r in v["r4"]["roles"]:
                assert out.setdefault((h, v["model"]), {}).setdefault(r, (v["series_id"], v["kl"])) == (v["series_id"], v["kl"]), (h, v["model"], r)
    return out


def test_old_manifests_archived_unchanged():
    for h, name in ARH.items():
        assert hashlib.sha256((FIX / "arhiv" / f"{name}.json").read_bytes()).hexdigest() == ARH_SHA[h]


def test_roles_table_known_answer():
    """Три версии на модель и горизонт по (42), (49), (55); если версия одна — роли у одной строки."""
    one = lambda x: {"exact": x, "simplest": x, "recommended": x}  # noqa: E731
    want = {(1, "HAR-J"): {"exact": ("T1-FULL-FINAL", "KL1"), "simplest": ("T1S.S1", "KL1"), "recommended": ("T1S.S1", "KL1")},
            (1, "XGBoost"): one(("T2-FULL", "KL2")), (1, "LightGBM"): one(("T3c5.F2f", "KL0")),
            (5, "HAR-J"): {"exact": ("T1-FULL-FINAL", "KL1"), "simplest": ("T1-U5-K6x0", "KL1"), "recommended": ("T1-U5-K6x0", "KL1")},
            (5, "HAR-C"): one(("T1-C3B-HARC-F", "KL1")),
            (5, "XGBoost"): {"exact": ("T2-FULL.r2", "KL4"), "simplest": ("T2U.Kv.r2", "KL1"), "recommended": ("T2U.Kv.r2", "KL1")},
            (5, "LightGBM"): {"exact": ("T3-FULL", "KL4"), "simplest": ("US.L4", "KL1"), "recommended": ("US.L4", "KL1")},
            (22, "HAR-J"): one(("T1-FULL-FINAL", "KL0")),
            (22, "XGBoost"): {"exact": ("T2-FULL", "KL0"), "simplest": ("T2U.Kv", "KL0"), "recommended": ("T2U.Kv", "KL0")},
            (22, "LightGBM"): one(("T3c3.F3", "KL0"))}
    assert table() == want


def test_one_recommended_per_model_and_no_artificial_duplicates():
    for h in (1, 5, 22):
        vs = man(h)
        for m in {v["model"] for v in vs}:
            mine = [v for v in vs if v["model"] == m]
            assert sum(v["recommended"] for v in mine) == 1, (h, m)
            keys = [(v["series_id"], v["kl"]) for v in mine]
            assert len(keys) == len(set(keys)), (h, m, "дубль строки одной версии")


def test_every_version_has_decision_reference():
    for h in (1, 5, 22):
        for v in man(h):
            d = v["r4"]["decision"]
            assert d and re.search(r"\(\d{2}\)|NI_FIX|S_DEV|FIX_READY", d), (h, v["series_id"], d)
            if v["series_id"] in ("T1S.S1", "US.L4"):
                assert v["verify"]["required"]["status"] == NEW_OK  # независимой проверки у новых версий ещё нет: не выдаётся за «воспроизведено»


def _num(path: str, pat: str) -> float:
    m = re.search(pat, (DOCS / path).read_text(encoding="utf-8"), re.M)
    assert m, (path, pat)
    return float(m.group(1))


def test_new_ids_numbers_equal_team_reports():
    s1 = next(v for v in man(1) if v["series_id"] == "T1S.S1")
    l4 = next(v for v in man(5) if v["series_id"] == "US.L4")
    assert round(s1["numbers"]["m17_full"], 4) == _num("T1/S/S_FULL.md", r"## h = 1: S1.*\n\n- М17 full (\d\.\d+)")
    assert round(s1["numbers"]["m17_dev"], 4) == _num("T1/S/S_DEV.md", r"^\| 1 \| S1 \|.*?\| КЛ1 \| 5 \| (\d\.\d+) \|")
    assert round(l4["numbers"]["m17_full"], 4) == _num("U/S/S_FULL.md", r"^\| US\.L4 \| KL1 \| (\d\.\d+) \|")
    assert round(l4["numbers"]["m17_dev"], 4) == _num("U/S/S_DEV.md", r"^\| US\.L4 \|.*?\| KL1 \| (\d\.\d+) \|")
    assert (s1["n_inputs"], l4["n_inputs"]) == (4.0, 23.0) and s1["kl"] == l4["kl"] == "KL1"


def test_reissue_keeps_old_series_and_numbers_bitwise():
    """Ряды и числа прежних версий в новых манифестах те же (побитно по sha и числам); исчезнуть строка не может."""
    for h, name in ARH.items():
        old = json.loads((FIX / "arhiv" / f"{name}.json").read_text(encoding="utf-8"))["versions"]
        new = {(v["team"], v["series_id"], v["kl"]): v for v in man(h)}
        for v in old:
            n = new[(v["team"], v["series_id"], v["kl"])]
            assert n["series"] == v["series"] and n["numbers"] == v["numbers"], (h, v["series_id"], v["kl"])


def changed_code(h: int) -> list:
    old = json.loads((FIX / "arhiv" / f"{ARH[h]}.json").read_text(encoding="utf-8"))["code"]
    return sorted(f for g in old.values() for f, s in g.items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != s)


def builds_series(src: str) -> bool:
    return "to_parquet" in src or "write_bytes" in src


def test_warned_modules_do_not_build_series():
    """Предупреждение `fix_h --check 5`: правки t3c5/fix.py, t3c5/report.py (и t1c5/fix_ready.py) — генераторы отчётов; код рядов побитно прежний."""
    allowed = {"models_v2/gl3v/t3c5/fix.py", "models_v2/gl3v/t3c5/report.py", "models_v2/gl3v/t1c5/fix_ready.py"}
    ch = [f for f in changed_code(5) if f.startswith(("models_v2/gl3v/t3c5/", "models_v2/gl3v/t1c5/"))]
    assert set(ch) <= allowed and ch, ch  # остальные модули пакетов (fit, run, …) не менялись
    for f in ch:
        assert not builds_series((ROOT / f).read_text(encoding="utf-8")), f
    assert builds_series("d.to_parquet(p)") and builds_series("p.write_bytes(b)")  # мутант: модуль, пишущий ряд, признаётся


def _blockers(tmp: Path, h: int, sid: str, kl: str, team: str, model: str) -> list:
    (tmp / "FIX").mkdir(parents=True)
    (tmp / "FIX/FIX_R4_SPEC.csv").write_text(f"h,team,model,role,series_id,kl,rec,source,decision\n{h},{team},{model},simple,{sid},{kl},да,old,\"тест (42)\"\n", encoding="utf-8")
    (tmp / "STAT").mkdir()
    shutil.copy(DOCS / "STAT/NI_FIX.csv", tmp / "STAT/NI_FIX.csv")
    v = {"series_id": sid, "kl": kl, "role": "x", "problems": [], "recommended": False}
    return R4.apply(h, {"teams": {team: {"versions": [v], "blockers": []}}}, tmp)["teams"][team]["blockers"]


def test_mutation_recommended_without_decision_is_refused(tmp_path, monkeypatch):
    """XGBoost h1: простая T2H.Kv не принята по (42) — как рекомендованная отвергается; принятая T2U.Kv.r2 h5 проходит."""
    assert any("решения (42)" in b for b in _blockers(tmp_path / "a", 1, "T2H.Kv", "KL1", "T2", "XGBoost"))
    assert _blockers(tmp_path / "b", 5, "T2U.Kv.r2", "KL1", "T2", "XGBoost") == []
    monkeypatch.setattr(R4, "accepted_42", lambda *a: True)  # мутант: решение (42) не проверяется — отказа нет, тест выше упал бы
    assert _blockers(tmp_path / "c", 1, "T2H.Kv", "KL1", "T2", "XGBoost") == []


def test_accepted_42_sources_known_answer():
    assert R4.accepted_42(DOCS, 1, "T1S.S1", "KL1") and R4.accepted_42(DOCS, 5, "US.L4", "KL1") and R4.accepted_42(DOCS, 5, "T1-U5-K6x0", "KL1")
    assert not R4.accepted_42(DOCS, 5, "US.L5", "KL1") and not R4.accepted_42(DOCS, 1, "T2H.Kv", "KL1") and not R4.accepted_42(DOCS, 5, "T1S.S1", "KL1")


def test_roles_single_version_gets_all_three():
    vs = [{"model": "M", "role": "exact", "recommended": True, "r4": {}}]
    R4._roles(vs)
    assert vs[0]["r4"]["roles"] == ["exact", "simplest", "recommended"]
    vs = [{"model": "M", "role": "exact", "recommended": False, "r4": {}}, {"model": "M", "role": "simple", "recommended": True, "r4": {}},
          {"model": "M", "role": "extra:x", "recommended": False, "r4": {}}]
    R4._roles(vs)
    assert [v["r4"]["roles"] for v in vs] == [["exact"], ["simplest", "recommended"], []]


@pytest.mark.parametrize("h", [1, 5, 22])
def test_check_green_and_new_series_substituted_is_red(h, tmp_path):
    assert fix_h.check(h) == 0
    shutil.copy(FIX / f"FIX_h{h}.json", tmp_path / f"FIX_h{h}.json")
    d = json.loads((tmp_path / f"FIX_h{h}.json").read_text(encoding="utf-8"))
    v = next(x for x in d["versions"] if x["recommended"] and x["model"] != "HAR-C")
    f = next(iter(v["series"]))
    v["series"][f] = "0" * 64  # мутант: sha ряда рекомендованной версии не тот
    (tmp_path / f"FIX_h{h}.json").write_text(json.dumps(d), encoding="utf-8")
    assert fix_h.check(h, tmp_path) == 1
    assert S.ROOT == ROOT
