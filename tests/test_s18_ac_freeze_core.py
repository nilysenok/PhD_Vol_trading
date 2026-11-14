"""AC-SYN-T, тестировщик: AC-FREEZE (S_AC_SPEC разд. 7; GATES_AC F.G1): замыкание модулей, «чистота» относительно ветки счёта `harj-x1` (git hash-object против git rev-parse harj-x1:<файл>), сверка sha (AC-M10).
Список модулей — независимый подсчёт в чистом процессе (свой код, не `LIST_MODS` автора). `dirty` — на временном git-репозитории (ветка harj-x1, правка / нет файла в ветке / коммит только в другой ветке).
`problems` — на построенном ключе: подмена sha модуля или спецификации, потеря/лишний модуль, подмена сидов, R, порогов, θ*, ḡ — каждая ловится; мутанты `ac_freeze` (сверка отключена) на тех же подменах пропускают — тест их ловит.
Боевой CHECKPOINT только читается; ничего не пишется (класс № 145)."""
import json
import os
import subprocess
import sys

import pytest

import s18_ac_syn_helpers as H

ENV = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
SNIP = "import json, sys\nimport models_v2.s18.ac_syn\nprint(json.dumps(sorted({m.__spec__.origin for m in sys.modules.values() if getattr(m, '__spec__', None) and m.__spec__.origin and m.__spec__.origin.endswith('.py')})))\n"
REQUIRED = {"ac_world", "ac_or", "ac_tune", "ac_syn", "ac_syn_der", "al_rule", "al_world", "al_tune", "al_syn", "amd_guard", "amd_world", "r_walk", "r_loss", "cm_model", "cm_layers", "iv_syn"}


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


@pytest.fixture(scope="module")
def AF():
    return H.freeze()


@pytest.fixture(scope="module")
def closure(AF):
    return AF.modules()


def git(repo, *a):
    return subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, text=True, env=ENV).stdout.strip()


def test_modules_equal_independent_closure_of_ac_syn_and_contain_required(AF, closure):
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", SNIP], cwd=H.ROOT, env=dict(os.environ, PYTHONPATH=str(H.ROOT)), capture_output=True, text=True, check=True)
    mine = json.loads(r.stdout.strip().splitlines()[-1])
    base = str(H.ROOT / "models_v2") + os.sep
    mine = sorted(os.path.relpath(p, H.ROOT) for p in mine if p.startswith(base) and os.path.basename(p) != "__init__.py")
    assert closure == mine and closure == sorted(set(closure)) and not any(c.endswith(("ac_freeze.py", "ac_syn_chk.py")) for c in closure)
    names = {os.path.basename(c)[:-3] for c in closure}
    assert REQUIRED <= names, "в замыкании нет: %s" % sorted(REQUIRED - names)          # `ac_syn_der.py` — новый модуль: обязан попасть в FREEZE
    assert all((H.ROOT / c).is_file() and c.startswith("models_v2/") for c in closure)


@pytest.fixture()
def repo(tmp_path, AF, monkeypatch):
    r = tmp_path / "repo"
    (r / "models_v2").mkdir(parents=True)
    git(r, "init", "-q", "-b", "harj-x1")
    for n in ("a.py", "b.py"):
        (r / "models_v2" / n).write_text("x = 1\n")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "c")
    monkeypatch.setattr(AF, "ROOT", r)
    return r


def test_dirty_clean_modified_untracked_and_commit_only_on_other_branch(AF, repo):
    a, b = "models_v2/a.py", "models_v2/b.py"
    assert AF.dirty([a, b]) == []
    (repo / a).write_text("x = 2\n")
    assert AF.dirty([a, b]) == [a]                                          # правка в рабочем дереве, не в harj-x1
    git(repo, "checkout", "-q", "-b", "work")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "w")
    assert AF.dirty([a, b]) == [a]                                          # закоммичено в ДРУГУЮ ветку: `git diff` текущей ветки чист, а harj-x1 — нет
    (repo / "models_v2" / "c.py").write_text("y = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "c2")
    assert AF.dirty(["models_v2/c.py"]) == ["models_v2/c.py"]               # файла нет в harj-x1
    assert AF.dirty(["models_v2/zzz.py"]) == ["models_v2/zzz.py"]
    git(repo, "checkout", "-q", "harj-x1")
    assert AF.dirty([a, b]) == []                                           # вернулись: файл как в ветке (git checkout вернул содержимое)


@pytest.mark.parametrize("name,edit", [("hash_check_dropped", ('_git("hash-object", r) != _git("rev-parse", "%s:%s" % (BRANCH, r))', "False")),
                                       ("not_in_branch_ignored", ('not _git("rev-parse", "%s:%s" % (BRANCH, r)) or', "False or"))])
def test_dirty_mutants_are_caught(AF, repo, tmp_path, name, edit):
    m = H.mutant("ac_freeze", [(edit[0], edit[1], 1)], tmp_path / "m" if (tmp_path / "m").mkdir() is None else None)
    m.ROOT = repo
    (repo / "models_v2" / "a.py").write_text("x = 2\n")
    git(repo, "checkout", "-q", "-b", "w2")
    (repo / "models_v2" / "n.py").write_text("n = 1\n")
    want = ["models_v2/a.py", "models_v2/n.py", "models_v2/nowhere.py"]      # правка; новый файл вне ветки; файла нет нигде (оба git-вызова пусты)
    assert AF.dirty(want) == want
    assert m.dirty(want) != want                                            # мутант пропустил хотя бы один: тест различает


@pytest.fixture()
def fr_cp(AF, closure):
    cp = json.loads(H.CKPT.read_text(encoding="utf-8"))
    return AF.key_of(cp, closure, "c" * 40, "t"), cp


def test_problems_honest_key_is_clean_and_fields_are_independent_copies(AF, closure, fr_cp):
    fr, cp = fr_cp
    assert AF.problems(fr, cp, closure) == []
    o, tn = cp["S.AC.OR"], cp["S.AC.TUNE"]
    assert fr["R"] == tn["R"] and fr["seeds"] == dict(tune=[20261114, 271, 1], valid=[20261114, 271, 2]) and fr["branch"] == "harj-x1"
    assert fr["thresholds"] == dict(share_min=0.10, null_min_pct=-0.15, z=1.645, hi_lt=0.0)
    assert fr["g_full"]["mem"] == o["g_full"]["mem"] and fr["g_A"]["weak"] == o["weak"]["g_A"] and fr["g_full"]["rob"] == o["g_full"]["rob"]
    assert fr["theta_star"]["mem"] == list(o["scen"]["mem"]["theta"]) and fr["theta_or"]["int"] == list(o["theta_or"]["int"])
    assert set(fr["modules"]) == set(closure) and all(H.sha(H.ROOT / k) == v for k, v in fr["modules"].items()) and all(H.sha(H.ROOT / k) == v for k, v in fr["specs"].items())
    assert len(fr["specs"]) == 2 and {k.rsplit("/", 1)[-1] for k in fr["specs"]} == {"S_AC_SPEC.md", "S_AC_SPEC_ADD.md"}


def tampers(fr, closure):
    rel = sorted(fr["modules"])[0]
    spec = sorted(fr["specs"])[0]
    return {"sha модуля": ({**fr, "modules": {**fr["modules"], rel: "0" * 64}}, closure), "sha спецификации": ({**fr, "specs": {**fr["specs"], spec: "0" * 64}}, closure),
            "потерян модуль": ({**fr, "modules": {k: v for k, v in fr["modules"].items() if k != rel}}, closure), "лишний модуль в замыкании": (fr, closure + ["models_v2/s18/zzz_new.py"]),
            "сид проверочного": ({**fr, "seeds": {**fr["seeds"], "valid": fr["seeds"]["tune"]}}, closure), "R": ({**fr, "R": 64}, closure),
            "порог share": ({**fr, "thresholds": {**fr["thresholds"], "share_min": 0.05}}, closure), "θ*": ({**fr, "theta_star": {**fr["theta_star"], "mem": [0.0] * 6}}, closure),
            "ḡ_full": ({**fr, "g_full": {**fr["g_full"], "mem": fr["g_full"]["mem"] * 2}}, closure), "θ_or": ({**fr, "theta_or": {**fr["theta_or"], "int": [0.0] * 6}}, closure)}


def test_every_tamper_of_freeze_is_caught_AC_M10(AF, closure, fr_cp):
    fr, cp = fr_cp
    for name, (f, clo) in tampers(fr, closure).items():
        assert AF.problems(f, cp, clo), "подмена «%s» не поймана" % name


def test_real_file_change_after_freeze_is_caught_on_tmp_root(AF, tmp_path, monkeypatch):
    for n in ("m1.py", "m2.py"):
        (tmp_path / n).write_text("v = 1\n")
    monkeypatch.setattr(AF, "ROOT", tmp_path)
    fr = {"modules": {"m1.py": AF.sha_of("m1.py"), "m2.py": AF.sha_of("m2.py")}, "specs": {}}
    assert AF.sha_now(fr) == fr["modules"]
    (tmp_path / "m2.py").write_text("v = 2\n")                              # модуль правили между «до» и «после»
    assert AF.sha_now(fr)["m2.py"] != fr["modules"]["m2.py"] and AF.sha_now(fr)["m1.py"] == fr["modules"]["m1.py"]
    (tmp_path / "m1.py").unlink()
    assert AF.sha_now(fr)["m1.py"] is None


MUTS = {"sha": ('if h != {**fr["modules"], **fr["specs"]}[r]', "if False"), "closure": ('if sorted(fr["modules"]) != (modules() if closure is None else closure):', "if False:"),
        "copies": ("if fr.get(k) != v", "if False")}


@pytest.mark.parametrize("name", list(MUTS))
def test_freeze_mutants_are_caught_by_some_tamper(AF, closure, fr_cp, tmp_path, name):
    fr, cp = fr_cp
    m = H.mutant("ac_freeze", [(MUTS[name][0], MUTS[name][1], 1)], tmp_path)
    m.ROOT = H.ROOT                                                         # копия лежит в tmp: корень репозитория возвращаем
    miss = [n for n, (f, clo) in tampers(fr, closure).items() if AF.problems(f, cp, clo) and not m.problems(f, cp, clo)]
    assert miss, "мутант %s не отличим от честного ни на одной подмене" % name
