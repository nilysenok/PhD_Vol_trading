"""HARJ-CENTR, К4: `--krug N --perekod` — перерегистрация кода. Правка счётного модуля меняет `code_sha`, и `--check` круга краснеет; `--perekod` пересчитывает ВСЕ клетки круга новым кодом и при полном побитном совпадении (sha256 каждого ряда, все числа
`STUPENI.csv`, `DEV.csv`, контроль K11.Jl15) дописывает в реестр одну строку `perekod` и принимает новый `code_sha`; при любом расхождении — отказ без записи. Счётчики (`SCHET.json`, строки `reg` и `res`) не растут. `--check` принимает только `code_sha`, записанный при регистрации
или принятый перерегистрацией. Сквозной прогон на синтетике (2 клетки, 17 бумаг, «правка кода» — подмена `code_sha`; правка, меняющая один ряд, — подмена фильтра у одной клетки).
Мутанты: перерегистрация без сверки; `--check` принимает любой код; принятие не привязано к кругу; запись перерегистрации считается регистрацией."""
from __future__ import annotations

from models_v2.gl3v.harj_centr import ct_dvizhok as CD, ct_komanda as KM, ct_krug as K, ct_reestr as RE, ct_reg as R, ct_shagi as SH, ct_spec as S, ct_sverka as SV
from tests.test_gl3v_harj_centr_kit import killed_assert, load_mutant, make_circle, must_raise
from tests.test_gl3v_harj_centr_schet import refs, panel  # noqa: F401 — фикстуры синтетической панели и «готовых рядов K11.Jl15»

SVM, RM, RGM = "models_v2.gl3v.harj_centr.ct_sverka", "models_v2.gl3v.harj_centr.ct_reestr", "models_v2.gl3v.harj_centr.ct_reg"
PLANE = {"imya": "T", "forma": [0.5], "lagi": [[1, 2]], "okno_mes": [66], "k_up": [1.0, 1.05]}
NEW, NEW2 = "новый_код_" + "a" * 54, "новый_код_" + "b" * 54


def built(monkeypatch, root, panel, refs, count: bool = True):
    """Круг 12 на синтетике: регистрация → (счёт) → `--check` ok; ряды хранятся (keep = 1e9)."""
    cells, d = make_circle(monkeypatch, root, plane=PLANE)
    (root / "pod_ref").mkdir(exist_ok=True)
    for name, fr in refs.items():
        fr.to_parquet(root / "pod_ref" / name, index=False)
    monkeypatch.setattr(SH, "LOAD", lambda scope: panel)
    monkeypatch.setattr(K, "KEEP_D", 1e9)
    R.cmd_reg(12)
    if count:
        K.cmd_all(12, cells)
        assert SV.check(12) == []
    return cells, d


def edit_code(monkeypatch, tag: str) -> None:
    """«Правка кода»: `code_sha` стал другим, выходы те же; память движка сброшена (в боевом запуске это новый процесс)."""
    monkeypatch.setattr(S, "code_sha", lambda: tag)
    SH.reset()


def counters() -> tuple:
    rows = RE.read()
    return (sum(r["kind"] == "reg" for r in rows), sum(r["kind"] == "res" for r in rows), RE.schet_text(), RE.schet_file().read_bytes())


def test_check_red_after_code_edit_perekod_accepts_and_counters_stay(tmp_path, monkeypatch, panel, refs):
    cells, d = built(monkeypatch, tmp_path, panel, refs)
    real_code_sha = S.code_sha
    old = S.code_sha()
    before_bytes = RE.path().read_bytes()
    n_reg, n_res, sch_text, sch_bytes = counters()
    edit_code(monkeypatch, NEW)
    assert any("sha кода" in b for b in SV.check(12)), "--check без перерегистрации после правки кода не краснеет"
    must_raise(SystemExit, R.need_registered, 12, cells)
    must_raise(SystemExit, R.cmd_reg, 12)
    out = SV.perekod(12)
    assert "совпало побитно" in out[0] and "клеток 2, рядов 12" in out[0]
    after = RE.path().read_bytes()
    assert after.startswith(before_bytes) and after[len(before_bytes):].count(b"\n") == 1  # старые строки побайтно прежние, добавлена одна
    row = RE.read()[-1]
    assert (row["kind"], row["krug"], row["scope"], row["code_sha"], row["params_sha"], row["card_sha"], row["value"], row["new_info"]) == ("perekod", "12", "sovpalo_pobitno", NEW, old, S.card_sha(12), "2", "12")
    assert len(row["series_sha"]) == 64 and row["time"]
    assert counters() == (n_reg, n_res, sch_text, sch_bytes), "счётчики изменились при перерегистрации"
    assert SV.check(12) == [] and R.cmd_reg(12) == ["регистрация уже выполнена"]
    R.need_registered(12, cells)
    again = SV.perekod(12)  # повтор — записи нет
    assert "не нужна" in again[0] and RE.path().read_bytes() == after
    edit_code(monkeypatch, NEW2)  # принят только записанный код, не «любой после перерегистрации»
    assert any("sha кода" in b for b in SV.check(12))
    out2 = SV.perekod(12)
    assert RE.read()[-1]["params_sha"] == NEW and RE.read()[-1]["code_sha"] == NEW2 and "совпало побитно" in out2[0]
    assert SV.check(12) == [] and counters()[:3] == (n_reg, n_res, sch_text)
    monkeypatch.setattr(S, "code_sha", real_code_sha)  # вернулся исходный код — он записан при регистрации: принят без новой записи
    SH.reset()
    n_rows = len(RE.read())
    assert S.code_sha() == old and SV.check(12) == [] and "не нужна" in SV.perekod(12)[0] and len(RE.read()) == n_rows


def bend_one_cell(monkeypatch) -> None:
    """Правка, меняющая ряды ОДНОЙ клетки (k_up = 1,05) в последних битах; клетка по умолчанию и контроль K11.Jl15 не затронуты."""
    real = CD.filt

    def bent(z, lo, hi, mean, k_up):
        out, bad = real(z, lo, hi, mean, k_up)
        return (out * (1 + 1e-9) if k_up == 1.05 else out), bad

    monkeypatch.setattr(CD, "filt", bent)
    SH.reset()


def refuses_without_record(perekod_fn) -> None:
    """Перерегистрация обязана отказать (SystemExit) и ничего не записать в реестр."""
    before = RE.path().read_bytes()
    try:
        perekod_fn(12)
    except SystemExit as e:
        assert "отказана" in str(e)
        assert RE.path().read_bytes() == before, "отказ оставил запись в реестре"
        return
    raise AssertionError("перерегистрация приняла правку, меняющую ряд")


def test_perekod_refuses_when_one_series_changes(tmp_path, monkeypatch, panel, refs, capsys):
    built(monkeypatch, tmp_path, panel, refs)
    edit_code(monkeypatch, NEW)
    bend_one_cell(monkeypatch)
    refuses_without_record(SV.perekod)
    bad = SV.check(12, probe=True)
    assert any("STUPENI" in b or "ряд на диске" in b for b in bad), f"расхождение рядов не названо: {bad[:3]}"
    assert any("sha кода" in b for b in SV.check(12))  # и без перерегистрации красный
    capsys.readouterr()
    assert KM.main(["--krug", "12", "--perekod"]) == 1 and "отказ:" in capsys.readouterr().err


def test_perekod_mutant_without_comparison_is_caught(tmp_path, monkeypatch, panel, refs):
    m = load_mutant(SVM, "    bad = check(n, probe=True)\n", "    bad = []\n", "nocmp")
    built(monkeypatch, tmp_path / "a", panel, refs)
    edit_code(monkeypatch, NEW)
    bend_one_cell(monkeypatch)
    refuses_without_record(SV.perekod)
    monkeypatch.undo()
    built(monkeypatch, tmp_path / "b", panel, refs)
    edit_code(monkeypatch, NEW)
    bend_one_cell(monkeypatch)
    assert killed_assert(refuses_without_record, m.perekod), "перерегистрация без сверки принимает правку, меняющую ряд"


def test_perekod_refuses_before_counting(tmp_path, monkeypatch, panel, refs):
    built(monkeypatch, tmp_path, panel, refs, count=False)  # зарегистрирован, не посчитан
    edit_code(monkeypatch, NEW)
    refuses_without_record(SV.perekod)
    assert not any(r["kind"] == "perekod" for r in RE.read())


def test_command_line_perekod_flag(tmp_path, monkeypatch, panel, refs, capsys):
    built(monkeypatch, tmp_path, panel, refs)
    edit_code(monkeypatch, NEW)
    assert KM.main(["--krug", "12", "--perekod"]) == 0 and "совпало побитно" in capsys.readouterr().out
    assert KM.main(["--krug", "12", "--check"]) == 0
    assert KM.main(["--krug", "12", "--perekod", "--all"]) == 2 and KM.main(["--perekod"]) == 2 and KM.main(["--krug", "x", "--perekod"]) == 2


def accept_scenario(REm, Rm=None) -> None:
    """Принятие кода: только строка `perekod` ЭТОГО круга с признаком «совпало побитно» и ЭТИМ code_sha; регистрация и чужой круг не в счёт; записанное в реестр не меняет счётчики."""
    base = {"kind": "perekod", "krug": "12", "scope": "sovpalo_pobitno", "code_sha": "X"}
    assert REm.perekod_codes(12, []) == set()
    assert REm.perekod_codes(12, [base]) == {"X"}
    assert REm.perekod_codes(12, [dict(base, krug="13")]) == set(), "принятие не привязано к кругу"
    assert REm.perekod_codes(12, [dict(base, scope="pair")]) == set(), "принятие без признака «совпало побитно»"
    assert REm.perekod_codes(12, [dict(base, kind="reg")]) == set()


def test_accept_rules_and_mutants(monkeypatch):
    accept_scenario(RE)
    monkeypatch.setattr(S, "code_sha", lambda: "X")
    base = {"kind": "perekod", "krug": "12", "scope": "sovpalo_pobitno", "code_sha": "X"}
    assert not RE.code_accepted(12, []) and RE.code_accepted(12, [base]) and RE.code_accepted(12, [], probe=True) and not RE.code_accepted(13, [base])
    for old, new, tag in (('r["krug"] == str(n) and r["scope"] == SCOPE_PEREKOD}', 'r["scope"] == SCOPE_PEREKOD}', "anykrug"), ('r["kind"] == KIND_PEREKOD and r["krug"]', 'r["krug"]', "anykind"),
                          (' and r["scope"] == SCOPE_PEREKOD}', "}", "anyscope")):
        assert killed_assert(accept_scenario, load_mutant(RM, old, new, tag)), f"мутант {tag} не пойман"


def check_edit_stops(Rm_check) -> None:
    """Без перерегистрации правка кода после регистрации краснит `check` круга."""
    assert any("sha кода" in b for b in Rm_check(12)), "правка кода не замечена"


def test_mutants_of_code_acceptance_in_check(tmp_path, monkeypatch, panel, refs):
    cells, _ = built(monkeypatch, tmp_path, panel, refs, count=False)
    edit_code(monkeypatch, NEW)
    check_edit_stops(lambda n: R.check(n, cells))
    m = load_mutant(RGM, 'elif k[0]["code_sha"] != code and not ok:', "elif False:", "anycode")
    assert killed_assert(check_edit_stops, lambda n: m.check(n, cells))
    m2 = load_mutant(RGM, 'code, ok = S.code_sha(), RE.code_accepted(n, rows, probe)', "code, ok = S.code_sha(), True", "okalways")
    assert killed_assert(check_edit_stops, lambda n: m2.check(n, cells))


def test_perekod_record_is_not_a_registration_or_result(tmp_path, monkeypatch, panel, refs):
    cells, _ = built(monkeypatch, tmp_path, panel, refs)
    edit_code(monkeypatch, NEW)
    n_reg, n_res, sch, _ = counters()
    assert RE.record_perekod(12, "старый", S.card_sha(12), 2, 12, "p" * 64) and not RE.record_perekod(12, "старый", S.card_sha(12), 2, 12, "p" * 64)  # повтор того же кода — не запись
    assert counters()[:3] == (n_reg, n_res, sch)
    assert not any(r["id"] == "K12" and r["kind"] in ("reg", "res") for r in RE.read())
    m = load_mutant(RM, '"kind": KIND_PEREKOD, "id"', '"kind": "reg", "id"', "asreg")
    edit_code(monkeypatch, NEW2)
    m.record_perekod(12, "старый", S.card_sha(12), 2, 12, "p" * 64)
    assert counters()[:3] != (n_reg, n_res, sch), "мутант (перерегистрация как регистрация) не меняет счётчики — тест не различает"
