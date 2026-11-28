"""Р4-FIX: переиздание манифестов заморозки FIX_h{1,5,22}.json (решения (42), (49), (55)). Читает боевые манифесты и архив, ряды не пересчитывает (кроме `fix_h.check`)."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest
import test_gl3v_fixt_lib as FL

from models_v2.gl3v.common import fix_h, fix_h_r4 as R4, fix_h_src as S

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/otchety/gl3v"
FIX = DOCS / "FIX"
ARH = {1: "FIX_h1_ca652fca", 5: "FIX_h5_cb783044", 22: "FIX_h22_ca652fca"}
ARH_SHA = {1: "9255070a6f1db6c7a29b7e63846c3a178201cacf9d3f14e72d46a46379efe07b", 5: "a0df83eed214c6d9bfcfd24e6dc01828aa298a47e1d8b414176f81e31d58ed4f",
           22: "8bf1c241b6f99123f03963195386584faee1e9f093b616e03d46b64a18411e6f"}  # blob-ы `gl3-v` до переиздания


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
    """Роли (r4.roles) читаются из манифеста и сверяются с выведенными из полей `role`/`recommended` (не зашиты под выпуск, № 224 (г));
    если версия модели одна — все три роли у одной строки; роли HAR-J не на строках контроля HAR-RV (101), (107)."""
    want: dict = {}
    for h in (1, 5, 22):
        for v in man(h):
            for r in ([] if FL.is_control(v) else FL.derived_roles(v)):
                want.setdefault((h, v["model"]), {})[r] = (v["series_id"], v["kl"])
    assert table() == want
    for h in (1, 5, 22):
        for m in {v["model"] for v in man(h)}:
            if len([v for v in man(h) if v["model"] == m and not FL.is_control(v) and v["r4"]["roles"]]) == 1:
                assert len(set(table()[(h, m)].values())) == 1, (h, m)  # версия одна — три роли у неё
    ctrl = {(h, v["series_id"]) for h in (1, 5, 22) for v in man(h) if FL.is_control(v)}
    assert ctrl and not ctrl & {(h, i) for (h, m), t in table().items() for i, _ in t.values() if m == "HAR-J"}  # мутант «роль указывает на HAR-RV» ловится


def test_mutation_roles_table_pointing_to_har_rv_is_caught():
    """Мутант: рекомендованная HAR-J h1 переписана на контроль HAR-RV — таблица ролей расходится с выведенной из полей `role`/`recommended`."""
    d = json.loads((FIX / "FIX_h1.json").read_text(encoding="utf-8"))
    rec = next(v for v in d["versions"] if v["recommended"] and v["model"] == "HAR-J")
    ctl = next(v for v in d["versions"] if FL.is_control(v))
    ctl["r4"]["roles"], rec["r4"]["roles"] = rec["r4"]["roles"], []
    assert FL.role_problems(d["versions"], FL.prev(1)["versions"])


def test_one_recommended_per_model_and_no_artificial_duplicates():
    for h in (1, 5, 22):
        vs = man(h)
        for m in {v["model"] for v in vs}:
            mine = [v for v in vs if v["model"] == m]
            assert sum(v["recommended"] for v in mine) == 1, (h, m)
            keys = [(v["series_id"], v["kl"]) for v in mine]
            assert len(keys) == len(set(keys)), (h, m, "дубль строки одной версии")


def test_every_version_has_decision_reference():
    """Ссылка на номер решения (две–три цифры, в т. ч. (101)) или файл-источник; новая версия выпуска (нет в прежнем архиве) не выдаётся за «воспроизведено»,
    а «воспроизведено» держится на ссылке проверки (мутанты — `test_gl3v_fixt_manifest.py::test_mutation_status_and_decision_reference_are_caught`)."""
    for h in (1, 5, 22):
        assert FL.decision_problems(man(h), FL.prev(h)["versions"]) == [], h
    d = json.loads((FIX / "FIX_h1.json").read_text(encoding="utf-8"))
    ctl = next(v for v in d["versions"] if v["series_id"] == "T1S2.R1")
    assert ctl["r4"]["decision"] and "(101)" in ctl["r4"]["decision"] and FL.REF_DECISION.search(ctl["r4"]["decision"])  # решение (101) — трёхзначный номер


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
    """Ряды и числа версий прежних выпусков в действующем манифесте те же (побитно по sha и числам); исчезнуть строка не может.
    Прежний выпуск — архив с именем коммита действующего манифеста — сверяется целиком; старшие архивы — по своим файлам (дописанные файлы ряда допустимы).
    Мутант (архив перезаписан, число изменено, строка удалена) — `test_gl3v_fixt_manifest.py::test_mutation_reissue_changes_are_caught`."""
    for h, name in ARH.items():
        old = json.loads((FIX / "arhiv" / f"{name}.json").read_text(encoding="utf-8"))["versions"]
        assert FL.reissue_problems(old, man(h), strict=False) == [], (h, name)
        assert FL.reissue_problems(FL.prev(h)["versions"], man(h)) == [], h
    changed = json.loads((FIX / "FIX_h5.json").read_text(encoding="utf-8"))["versions"]
    changed[0]["numbers"] = dict(changed[0]["numbers"], m17_full=0.0)
    assert FL.reissue_problems(FL.prev(5)["versions"], changed)  # мутант: число прежней версии изменено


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
