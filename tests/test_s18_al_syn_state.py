"""AL-SYN-T, тестировщик: запись `al_syn.write`, предпосылки `pre`/`check_pre`, проверки `al_syn_chk`, мутанты AL-M4, AL-M5, AL-M9, AL-M14, AL-M20 (S_AL_SPEC разд. 5.3, 5.8, 8; GATES_AL Y.G1, Y.G2, Y.G4).
Всё в tmp: `al_syn.CSV/CKPT`, `r_reg.CKPT`, `al_syn_chk.WATCH` подменены на копии (боевые `S_AL_SYN.csv`, `CHECKPOINT.json`, реестр не пишутся, класс № 145); обучение `al_syn.run` — построенные таблицы повторов (`make_F`).
Ключ `S.AL.SYN` сверяется с независимым пересчётом `parts_ref` из тех же чисел; формат файла — indent 1 + sort_keys, чужие ключи сохранены. `--check` проверяется независимым sha256 до и после и шпионом записи.
Мутанты: сид проверочного = настроечному / 268 / 269 (подмена `al_world.SEEDS`, `al_syn.SEED`); запуск без `S.AL.TUNE`, без Н.1, без Н.2, с R ≠ `S.AL.TUNE.R`; R выбран в `write`; `--check`, пишущий CSV или CHECKPOINT;
проход мимо `walk2`; подменённое число в CSV и ключе."""
import builtins
import hashlib
import json
import pathlib

import pandas as pd
import pytest

import test_s18_al_h as H
import test_s18_al_syn_h as SH

N = 2198
R_REAL = 64


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    SH.reset()


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fake_run(F):
    def run(R):
        bad = __import__("models_v2.s18.al_syn", fromlist=["x"]).pre(R)
        if bad:
            raise SystemExit("AL-SYN не запущен: %s" % bad)
        return [dict(scen=s, r=r, f=dict(F[(s, r)]), bad=[], wall=0.0) for s in ("mem", "int", "null", "weak") for r in range(R)], 5.0
    return run


@pytest.fixture()
def env(tmp_path, monkeypatch):
    from models_v2.s18 import r_reg
    S, chk = SH.S(), SH.C()
    real_ck = r_reg.CKPT
    ck, csv = tmp_path / "CHECKPOINT.json", tmp_path / "S_AL_SYN.csv"
    ck.write_bytes(real_ck.read_bytes())
    for mod, name, val in ((r_reg, "CKPT", ck), (S, "CKPT", ck), (S, "CSV", csv), (chk, "WATCH", [csv, S.T.CSV, ck, tmp_path / "ALL_TRIALS.csv"])):
        monkeypatch.setattr(mod, name, val)
    assert S.CKPT != real_ck and S.CSV.parent == tmp_path and r_reg.CKPT.parent == tmp_path        # боевые пути не тронуты
    return dict(S=S, chk=chk, ck=ck, csv=csv, real_ck=real_ck, tmp=tmp_path)


def written(env, monkeypatch, **kw):
    S = env["S"]
    F = SH.make_F(R_REAL, **dict(dict(sh_mem=0.30, sd_mem=0.2, sh_int=0.25, sd_int=0.2), **kw))
    monkeypatch.setattr(S, "run", fake_run(F))
    return F, S.write()


def test_write_key_equals_independent_reference_and_keeps_foreign_keys(env, monkeypatch):
    F, key = written(env, monkeypatch)
    S, ref = env["S"], SH.parts_ref(F, R_REAL)
    cp = json.loads(env["ck"].read_text(encoding="utf-8"))
    real = json.loads(env["real_ck"].read_text(encoding="utf-8"))
    assert cp[S.KEY] == key and cp["S.AL.TUNE"] == real["S.AL.TUNE"]
    assert {k: v for k, v in cp.items() if k not in (S.KEY,)} == {k: v for k, v in real.items() if k != S.KEY}
    from models_v2.s18 import r_reg
    assert env["ck"].read_text(encoding="utf-8") == r_reg._dump(cp)                                          # формат indent 1 / sorted keys
    assert (key["a"]["passed"], key["a1"]["passed"], key["v"]["passed"], key["admitted"]) == (bool(ref["a_ok"]), bool(ref["a1_ok"]), bool(ref["c_ok"]), bool(ref["adm"])) == (True, True, True, True)
    assert key["a"]["Y.mem.new.share_e.lo"] == pytest.approx(ref["a_lo"], rel=1e-9) and key["a"]["Y.mem.new.d_AM_AMP_e.hi"] == pytest.approx(ref["a_hi"], rel=1e-9)
    assert key["a1"]["Y.int.new.share_e.lo"] == pytest.approx(ref["a1_lo"], rel=1e-9)
    assert key["R"] == R_REAL and key["seeds"] == [20261114, 270, 2] and key["g_s"] == SH.GS and key["csv_sha256"] == sha(env["csv"])
    assert key["thresholds"] == {"share_min": 0.10, "null_min_pct": -0.15} and key["q_or"] == 0.23263315913819718 and key["wall_sec"] == 5.0


@pytest.mark.parametrize("kw,adm", [(dict(sh_mem=0.05), False), (dict(sh_int=0.0), False), (dict(dq_al=-1.0), False), (dict(dap=0.2), False)])
def test_written_admitted_false_follows_reference(env, monkeypatch, kw, adm):
    F, key = written(env, monkeypatch, **kw)
    assert key["admitted"] is adm and key["admitted"] == bool(SH.parts_ref(F, R_REAL)["adm"])


def test_check_derive_honest_and_tampered_number_in_csv_or_key_is_caught(env, monkeypatch):
    F, key = written(env, monkeypatch)
    chk, S = env["chk"], env["S"]
    df, rows, k = chk._load()
    assert chk.check_derive(df, rows, k) == []
    for tamper in ("Y.mem.new.share_e.lo", "Y.null.dq_new_AM_ALT_pct", "Y.int.new.share_e.mean"):
        d2 = df.copy()
        d2.loc[d2["key"] == tamper, "value"] = repr(float(d2.loc[d2["key"] == tamper, "value"].iloc[0]) + 1e-6)
        assert chk.check_derive(d2, [(a, float(b), s) for a, b, s in d2.itertuples(index=False)], k), tamper
    for path, val in ((("admitted",), False), (("a", "passed"), False), (("a1", "passed"), False), (("v", "passed"), False)):
        k2 = json.loads(json.dumps(k))
        node = k2
        for p in path[:-1]:
            node = node[p]
        node[path[-1]] = val
        assert chk.check_derive(df, rows, k2), path
    k3 = json.loads(json.dumps(k))
    k3["a"]["Y.mem.new.share_e.lo"] += 1e-9
    assert chk.check_derive(df, rows, k3)


def test_check_verdict_and_check_measure_are_clean_and_do_not_depend_on_files(env):
    chk = env["chk"]
    assert chk.check_verdict() == [] and chk.check_measure() == []


# ---------- Y.G1: AL-M4, AL-M20 ----------

def test_check_pre_honest_clean(env, monkeypatch):
    written(env, monkeypatch)
    assert env["chk"].check_pre() == []


@pytest.mark.parametrize("seed", [(20261114, 270, 1), (20261113, 268), (20261114, 269)])
def test_mutation_m4_valid_seed_collides_check_pre_catches(env, monkeypatch, seed):
    written(env, monkeypatch)
    W = H.real("world")
    monkeypatch.setitem(W.SEEDS, "valid", seed)
    bad = env["chk"].check_pre()
    assert bad and any("совпал" in b or "сиды" in b for b in bad), bad


def test_mutation_m4_syn_seed_constant_changed_is_caught(env, monkeypatch):
    written(env, monkeypatch)
    monkeypatch.setattr(env["S"], "SEED", (20261114, 270, 1))
    assert any("сиды" in b for b in env["chk"].check_pre())


def edit_tune(env, f):
    cp = json.loads(env["ck"].read_text(encoding="utf-8"))
    f(cp)
    from models_v2.s18 import r_reg
    env["ck"].write_text(r_reg._dump(cp), encoding="utf-8")


@pytest.mark.parametrize("name,f", [
    ("нет S.AL.TUNE", lambda cp: cp.pop("S.AL.TUNE")),
    ("Н.1 не пройдена", lambda cp: cp["S.AL.TUNE"].update(n1_ok=False)),
    ("Н.2 не пройдена", lambda cp: cp["S.AL.TUNE"]["n2"].update(passed=False)),
    ("R настройки ≠ R допуска", lambda cp: cp["S.AL.TUNE"].update(R=32))])
def test_mutation_m20_pre_refuses_and_run_refuses_before_any_computation(env, monkeypatch, name, f):
    S = env["S"]
    assert S.pre(R_REAL) == [], "честные предпосылки на копии боевого CHECKPOINT"
    edit_tune(env, f)
    assert S.pre(R_REAL)
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("вычисление до отказа"))
    monkeypatch.setattr(S, "one", boom)
    import multiprocessing as mp
    monkeypatch.setattr(mp, "get_context", boom)
    with pytest.raises(SystemExit):
        S.run(R_REAL)
    if not name.startswith("R настройки"):             # `write` берёт R из S.AL.TUNE.R сам: расхождение R возможно только у прямого `run(R)`
        with pytest.raises(SystemExit):
            S.write()
    assert not env["csv"].exists(), "запись до отказа (№ 174)"


def refuses_without_writing(env, monkeypatch, call):
    """№ 174: при отказе нет ни CSV, ни изменения CHECKPOINT (снимок байтов в tmp)."""
    before = env["ck"].read_bytes()
    with pytest.raises(SystemExit):
        call()
    assert not env["csv"].exists(), "CSV записан до отказа (№ 174)"
    assert env["ck"].read_bytes() == before, "CHECKPOINT изменён при отказе"
    assert not list(env["tmp"].glob("*.tmp"))


@pytest.mark.parametrize("name,f", [
    ("нет S.AL.TUNE", lambda cp: cp.pop("S.AL.TUNE")),
    ("Н.1 не пройдена", lambda cp: cp["S.AL.TUNE"].update(n1_ok=False)),
    ("Н.2 не пройдена", lambda cp: cp["S.AL.TUNE"]["n2"].update(passed=False))])
def test_write_refusal_on_tune_gate_writes_neither_csv_nor_checkpoint(env, monkeypatch, name, f):
    S = env["S"]
    edit_tune(env, f)
    monkeypatch.setattr(S, "run", fake_run(SH.make_F(R_REAL, 0.3, 0.2, 0.25, 0.2)))
    refuses_without_writing(env, monkeypatch, S.write)


def test_run_refusal_on_R_mismatch_writes_nothing(env, monkeypatch):
    refuses_without_writing(env, monkeypatch, lambda: env["S"].run(R_REAL + 1))


def test_write_refusal_on_bad_checkpoint_format_writes_neither_csv_nor_checkpoint(env, monkeypatch):
    """Формат CHECKPOINT не indent 1 / sorted keys: отказ обязан наступить ДО записи CSV (дефект № 174, найден в al_tune.write)."""
    S = env["S"]
    cp = json.loads(env["ck"].read_text(encoding="utf-8"))
    env["ck"].write_text(json.dumps(cp, indent=4), encoding="utf-8")
    monkeypatch.setattr(S, "run", fake_run(SH.make_F(R_REAL, 0.3, 0.2, 0.25, 0.2)))
    refuses_without_writing(env, monkeypatch, S.write)


def test_mutation_csv_written_before_refusal_is_caught(env, monkeypatch, tmp_path):
    edit_tune(env, lambda cp: cp["S.AL.TUNE"]["n2"].update(passed=False))
    with H.mutant("syn", [("    bad = pre(R)\n    if bad:", "    CSV.write_text('x')\n    bad = pre(R)\n    if bad:", 1)], tmp_path) as M:
        monkeypatch.setattr(M, "CKPT", env["ck"])
        monkeypatch.setattr(M, "CSV", env["csv"])
        with pytest.raises(AssertionError, match="до отказа"):
            refuses_without_writing(env, monkeypatch, lambda: M.run(R_REAL))


def test_run_passes_the_gate_with_honest_tune_and_matching_R(env, monkeypatch):
    """Контроль силы: те же шаги на честном CHECKPOINT доходят до создания пула (вычисления), а не отказывают."""
    import multiprocessing as mp
    S = env["S"]

    class Reached(Exception):
        pass
    monkeypatch.setattr(mp, "get_context", lambda *a, **k: (_ for _ in ()).throw(Reached()))
    with pytest.raises(Reached):
        S.run(R_REAL)
    with pytest.raises(SystemExit):
        S.run(R_REAL + 1)


def test_mutation_m20_check_pre_catches_every_precondition_change(env, monkeypatch):
    written(env, monkeypatch)
    assert env["chk"].check_pre() == []
    good = env["ck"].read_text(encoding="utf-8")
    for f in (lambda cp: cp["S.AL.TUNE"].update(n1_ok=False), lambda cp: cp["S.AL.TUNE"]["n2"].update(passed=False), lambda cp: cp["S.AL.TUNE"].update(R=32)):
        env["ck"].write_text(good, encoding="utf-8")
        edit_tune(env, f)
        assert env["chk"].check_pre(), "проверка предпосылок пропустила порчу S.AL.TUNE"
    env["ck"].write_text(good, encoding="utf-8")
    edit_tune(env, lambda cp: cp.pop("S.AL.TUNE"))
    with pytest.raises(KeyError):                     # ключа настройки нет вовсе: проверка не молчит
        env["chk"].check_pre()


def test_mutation_m5_R_chosen_in_write_instead_of_from_tune_is_caught(env, monkeypatch, tmp_path):
    seen = []
    S = env["S"]
    monkeypatch.setattr(S, "run", lambda R: (seen.append(R), (_ for _ in ()).throw(SystemExit("остановка")))[1])
    with pytest.raises(SystemExit):
        S.write()
    assert seen == [R_REAL], "R должен браться из S.AL.TUNE.R"
    edit_tune(env, lambda cp: cp["S.AL.TUNE"].update(R=96))
    seen.clear()
    with pytest.raises(SystemExit):
        S.write()
    assert seen == [96], "R следует за S.AL.TUNE.R, а не константе"
    text = H.real_source("syn")
    old = 'R = json.loads(CKPT.read_text(encoding="utf-8")).get(TUNE_KEY, {}).get("R")'
    with H.mutant("syn", [(old, "R = 32", 1)], tmp_path) as M:
        seen.clear()
        for mod, name, val in ((M, "CKPT", env["ck"]), (M, "CSV", env["csv"])):
            monkeypatch.setattr(mod, name, val)
        monkeypatch.setattr(M, "run", lambda R: (seen.append(R), (_ for _ in ()).throw(SystemExit("остановка")))[1])
        with pytest.raises(SystemExit):
            M.write()
    assert seen == [32] and seen != [96], "мутант (R выбран в коде) обязан расходиться с честным ответом [96]"
    assert "pick_R" not in text


# ---------- Y.G2, Y.G4, AL-M9, AL-M14: проверки только читают ----------

class Writes:
    """Шпион записи: open(…'w'|'a'|'x'|'+'), Path.write_text/write_bytes/replace/rename/unlink, DataFrame.to_csv/to_parquet."""

    def __init__(self, monkeypatch):
        self.log = []
        mo, log = builtins.open, self.log

        def op(f, mode="r", *a, **k):
            if any(c in mode for c in "wax+"):
                log.append(("open", str(f), mode))
            return mo(f, mode, *a, **k)
        monkeypatch.setattr(builtins, "open", op)
        for cls, name in ((pathlib.Path, "write_text"), (pathlib.Path, "write_bytes"), (pathlib.Path, "replace"), (pathlib.Path, "rename"), (pathlib.Path, "unlink"), (pd.DataFrame, "to_csv"), (pd.DataFrame, "to_parquet")):
            f = getattr(cls, name)
            monkeypatch.setattr(cls, name, (lambda f, name: lambda s, *a, **k: (log.append((name, str(s))), f(s, *a, **k))[1])(f, name))


def test_check_report_and_check_pre_via_cli_write_nothing(env, monkeypatch, capsys):
    written(env, monkeypatch)
    w = Writes(monkeypatch)
    before = {p: sha(p) for p in (env["csv"], env["ck"])}
    for flag in ("--check-pre", "--check-report"):
        assert env["S"].main([flag]) == 0, flag
    assert w.log == [], w.log
    assert {p: sha(p) for p in before} == before
    assert "--check-report: ok" in capsys.readouterr().out


def test_mutation_m9_check_that_writes_is_caught_by_run(env, monkeypatch, capsys):
    written(env, monkeypatch)
    chk = env["chk"]
    assert chk.run(lambda: [], "--check-x") == 0

    def writes_csv():
        with open(env["csv"], "a", encoding="utf-8") as f:
            f.write("лишняя,1,диагностика\n")
        return []

    def writes_ckpt():
        cp = json.loads(env["ck"].read_text(encoding="utf-8"))
        cp["S.AL.SYN"]["wall_sec"] += 1.0
        env["ck"].write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        return []
    for fn in (writes_csv, writes_ckpt):
        assert chk.run(fn, "--check-mutant") == 1
    assert "выходы изменились" in capsys.readouterr().out


def test_write_spy_is_not_blind(env, monkeypatch):
    w = Writes(monkeypatch)
    env["csv"].write_text("x", encoding="utf-8")
    assert w.log and w.log[0][0] == "write_text"


def stub_world(monkeypatch, S):
    """Мир без обучения: `walk2` — построенные таблицы (как в test_s18_al_syn_one), ctx — метка; реальный ctx только для проверки rv окна."""
    import test_s18_al_syn_one as O
    from models_v2.s18 import al_rule, al_tune, al_world
    al_world.world()
    real = al_world.ctx
    monkeypatch.setattr(al_world, "ctx", lambda kind, y: real(kind, y) if (len(y) == N and float(y[0]) == 2.0 and float(y[-1]) == 2.0) else (kind, float(sum(y))))
    monkeypatch.setattr(al_rule, "walk2", lambda label, positions=None: O.frames(label, None))
    monkeypatch.setattr(al_tune, "n1_check", lambda o, n: ([], 1, 0, 0))


@pytest.fixture()
def stubbed_state(env, monkeypatch):
    """R = 8 в копии ключа настройки; таблица и ключ допуска записаны настоящим `write` на заглушённом проходе."""
    S = env["S"]
    edit_tune(env, lambda cp: cp["S.AL.TUNE"].update(R=8))
    stub_world(monkeypatch, S)
    orig_run = S.run

    def run(R):
        assert S.pre(R) == []
        out = [S.one((s, r)) for r in range(R) for s in S.SCENS]
        return out, 3.0
    monkeypatch.setattr(S, "run", run)
    S.write()
    monkeypatch.setattr(S, "run", orig_run)
    return env


def test_check_all_fast_mode_clean_on_stubbed_state_and_writes_nothing(stubbed_state, monkeypatch, capsys):
    env = stubbed_state
    w = Writes(monkeypatch)
    before = {p: sha(p) for p in (env["csv"], env["ck"])}
    assert env["S"].main(["--check"]) == 0
    assert w.log == [] and {p: sha(p) for p in before} == before, w.log


def test_mutation_m14_check_all_catches_pass_not_via_walk2(stubbed_state, monkeypatch):
    env = stubbed_state
    S = env["S"]
    assert env["chk"].check_all() == [], "честный код: Y.G2 чист (контроль силы)"
    monkeypatch.setattr(S, "walk_kind", lambda kind, y: __import__("test_s18_al_syn_one").frames((kind, float(sum(y))), None))   # проход мимо walk2
    bad = env["chk"].check_all()
    assert any("AL-M14" in b for b in bad), bad


def test_mutation_check_all_catches_substituted_number_and_sha(stubbed_state):
    env = stubbed_state
    csv = env["csv"]
    text = csv.read_text(encoding="utf-8")
    csv.write_text(text.replace("Y.admitted,", "Y.admitted_,", 1), encoding="utf-8")
    assert env["chk"].check_all()
    csv.write_text(text, encoding="utf-8")
    assert env["chk"].check_all() == []
