"""AMD-T2, тестировщик: отчёт `amd_doc` из таблицы `AMD_LADDER.csv` (AMD_PLAN разд. 7.1, 8: М12 и М5/М10 для отчёта; GATES_AMD G5.1). Оракул — разбор отчёта и таблицы прямо в тесте:
вердикты, средние, SE, интервалы, доли и ответ первой строки сверяются с ключами таблицы, формат чисел выписан независимо от `amd_doc.fm`. Проверки `chk_*` вызываются на боевом коде (здесь)
и на мутантах (`test_s18_amd_doc_mut.py`). Работа — во временном дереве (tmp_path), боевые AMD_REPORT.md, CHECKPOINT, ALL_TRIALS, reps не трогаются (№ 145); реальная RV не читается."""
import pytest

import test_s18_amd_t2h as T

CAUSES = ("priznaki", "funkciya", "lambda", "pravilo", "sloi")
STEM = {"priznaki": "признаки (конечная", "funkciya": "функция обучения R", "lambda": "регуляризация λ", "pravilo": "правило выбора λ", "sloi": "пересчёт слоёв"}
PERTURB = ("in.share_pop", "in.n_rep", "in.delta", "in.t95", "in.g_s", "lam_fix", "lad.L4.share", "lad.L4.sd", "cause.lambda.mean", "cause.pravilo.se", "repro.n_keys", "fisher.gam_p.sd",
           "adm.L3.mem", "dq.L3.F.mem", "gam_c.L2.mem.mean", "null.share.L4.mean", "perm.joint", "dm.mean", "dtie.mean")


@pytest.fixture(scope="module", autouse=True)
def _guard():
    yield
    T.cleanup()


def num(x: float, nd: int = 0) -> str:
    return ("−" if x < 0 else "") + ("%.*f" % (nd, abs(x))).replace(".", ",")


def table_rows(text: str) -> list:
    rows = [ln for ln in text.splitlines() if ln.startswith("| ") and "|---" not in ln]
    i = next(k for k, ln in enumerate(rows) if ln.startswith("| причина"))
    return [[c.strip() for c in ln.strip("|").split(" | ")] for ln in rows[i + 1:i + 6]]


def chk_report(m, tree=None) -> None:
    """М12: вердикты, средние, SE, интервалы, доли и ответ первой строки отчёта = таблице."""
    kv = m.load()
    text = m.render(kv)
    first = text.splitlines()[0]
    assert first.startswith("**Ответ: в прежней К2") and STEM[kv["main"]] in first, first
    for c, row in zip(CAUSES, table_rows(text)):
        p = "cause." + c
        part = (num(100 * kv[p + ".part"]) + " %") if isinstance(kv.get(p + ".part"), float) else "—"
        if part != "—" and kv[p + ".verdict"] != "подавляет":
            part += " (при вердикте «%s»)" % kv[p + ".verdict"]      # доля не «подавляющей» ступени — с оговоркой
        want = [num(100 * kv[p + ".mean"]) + " %", num(100 * kv[p + ".se"]) + " %", "[%s; %s]" % (num(100 * kv[p + ".lo"]), num(100 * kv[p + ".hi"])), kv[p + ".verdict"], part]
        assert row[1:] == want, "%s: отчёт %s ≠ таблица %s" % (c, row[1:], want)
        assert STEM[c] in row[0]
    dt = "D = share(D-tie) − share(L3) = %s %%" % num(100 * kv["dtie.mean"])       # знак D-tie: плюс — подавляет
    assert dt in text and "D = share(L3) − share(D-tie)" not in text.split("## Отступления")[0], "знак D-tie в отчёте ≠ таблице"
    assert kv["dtie.verdict"] in next(ln for ln in text.splitlines() if ln.startswith("- D-tie")), "вердикт D-tie"
    jl = next(ln for ln in text.splitlines() if ln.startswith("- Совместно λ + правило"))
    assert num(100 * kv["joint_L1_L3.mean"]) in jl and kv["joint_L1_L3.verdict"] in jl and kv["joint_L1_L3.note"] in jl and "диагностика" in jl, "joint_L1_L3 без пометки диагностики: " + jl


def chk_answer(m) -> None:
    """Первая строка — ответ по `main` таблицы: одна ступень / две неразличимые / ни одной."""
    kv = m.load()
    cases = [("lambda", ["lambda"], ""), ("pravilo", ["pravilo"], ""), ("funkciya+lambda (главные, неразличимые между собой)", ["funkciya", "lambda"], "главные, неразличимые между собой"),
             ("нет ступени «подавляет»", [], "ни одна ступень")]
    for main, ks, extra in cases:
        first = m.render(dict(kv, main=main)).splitlines()[0]
        assert first.startswith("**Ответ: в прежней К2"), first
        for c in CAUSES:
            assert (STEM[c] in first) == (c in ks), "main=%r: ступень %s в ответе: %s" % (main, c, STEM[c] in first)
        assert extra in first
        assert ("подавляла ступень" in first) == bool(ks) and "компенсировала" not in first, "слово ответа (подавляла / компенсировала) перепутано: %s" % first


def chk_numbers(m) -> None:
    """Числа отчёта — из таблицы; вписанное число ловится."""
    kv = m.load()
    text = m.render(kv)
    assert m.numbers_ok(text, kv) == []
    assert m.numbers_ok(text + "\nПодменённое число 7,7777 и 91,2.", kv), "число не из таблицы не поймано"
    assert m.source_ok() == [], m.source_ok()


def chk_follows_table(m) -> None:
    """Каждое используемое число идёт из таблицы: возмущение ключа меняет отчёт (число не вписано рукой)."""
    kv = m.load()
    base = m.render(kv)
    for k in PERTURB:
        assert m.render(dict(kv, **{k: kv[k] * 3.1 + 0.57})) != base, "ключ %s не влияет на отчёт (число вписано или не используется)" % k
    assert m.render(dict(kv, **{"cause.lambda.verdict": "компенсирует"})) != base


def chk_tamper(m, tree) -> None:
    """Подмена числа / «подавляет» ↔ «компенсирует» в готовом отчёте ловится `--check`."""
    assert m.main(["--write"]) == 0 and m.check() == [] and m.main(["--check"]) == 0
    rep = tree / "docs/otchety/harj_struct/AMD_REPORT.md"
    good = rep.read_text(encoding="utf-8")
    for a, b in (("подавляет", "компенсирует"), ("компенсирует", "подавляет"), ("λ_fix = ", "λ_fix = 9"), ("| не различимо |", "| подавляет |")):
        assert a in good
        rep.write_text(good.replace(a, b, 1), encoding="utf-8")
        bad = m.check()
        assert any("AMD_REPORT.md" in x for x in bad) and m.main(["--check"]) == 1, "подмена %r → %r не поймана" % (a, b)
    rep.write_text(good, encoding="utf-8")
    assert m.check() == []


def chk_readonly(m, tree) -> None:
    """М5 для отчёта: `--check` не пишет ничего (sha256 + mtime всех выходов, CHECKPOINT, ALL_TRIALS)."""
    assert m.main(["--write"]) == 0
    files = [p for p in tree.rglob("*.*") if p.suffix != ".py"]
    for p in files:
        T.old(p)
    before = T.sig(files)
    assert m.main(["--check"]) == 0
    assert T.sig(files) == before, "--check изменил выходы"


def chk_write_scope(m, tree) -> None:
    """М10 для отчёта: `--write` пишет только AMD_REPORT.md."""
    watch = [tree / "docs/otchety/harj_struct/AMD_LADDER.csv", tree / "docs/otchety/harj_x1/CHECKPOINT.json", tree / "docs/otchety/harj_x1/ALL_TRIALS.csv",
             tree / "data/regen/harj_struct/AMD/reps.parquet", tree / "docs/otchety/harj_struct/S_AM_SYN.csv"]
    before = T.sig(watch)
    assert m.main(["--write"]) == 0
    assert T.sig(watch) == before, "--write отчёта затронул таблицу / CHECKPOINT / реестр / reps"
    assert {p.name for p in tree.rglob("*.*") if p.suffix != ".py"} == {p.name for p in watch} | {"AMD_REPORT.md"}


ALL = dict(report=chk_report, answer=lambda m, t: chk_answer(m), numbers=lambda m, t: chk_numbers(m), follows=lambda m, t: chk_follows_table(m), tamper=chk_tamper, readonly=chk_readonly, scope=chk_write_scope)


@pytest.mark.parametrize("name", sorted(ALL))
def test_honest_doc(name, tmp_path):
    tree = T.make_tree(tmp_path, ladder=True)
    ALL[name](T.load("doc", tree), tree)


def test_report_equals_stored_report_and_first_line_is_answer(tmp_path):
    tree = T.make_tree(tmp_path, ladder=True)
    m = T.load("doc", tree)
    m.main(["--write"])
    text = (tree / "docs/otchety/harj_struct/AMD_REPORT.md").read_text(encoding="utf-8")
    assert text.splitlines()[0].startswith("**Ответ: в прежней К2") and "бесполезн" in text.splitlines()[0]
    stored = T.H / "AMD_REPORT.md"
    if stored.exists():
        assert stored.read_text(encoding="utf-8") == text, "AMD_REPORT.md в репозитории ≠ генерации из AMD_LADDER.csv"


def chk_watch(m, tree) -> None:
    """WATCH указывает на существующие файлы дерева (reps, CHECKPOINT, ALL_TRIALS), не на docs/docs/…"""
    m.main(["--write"])
    missing = [p for p in m.WATCH if not p.exists()]
    assert not missing, "WATCH указывает на несуществующие файлы: %s" % [str(p.relative_to(tree)) for p in missing]


def test_doc_watch_paths_exist(tmp_path):
    tree = T.make_tree(tmp_path, ladder=True)
    chk_watch(T.load("doc", tree), tree)


@pytest.mark.skipif(T.MUT is not None, reason="в режиме AMD_MUT_DIR работает тест файла-мутанта")
def test_mut_watch_from_docs_parents_is_caught(tmp_path):
    tree = T.make_tree(tmp_path, ladder=True)
    m = T.load("doc", tree, [('ROOT / "data/regen/harj_struct/AMD/reps.parquet"', 'H.parents[1] / "data/regen/harj_struct/AMD/reps.parquet"'),
                             ('ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"', 'H.parents[1] / "docs/otchety/harj_x1/CHECKPOINT.json"')])
    with pytest.raises(AssertionError):
        chk_watch(m, tree)


def test_check_without_report_fails(tmp_path):
    tree = T.make_tree(tmp_path, ladder=True)
    m = T.load("doc", tree)
    assert any("AMD_REPORT.md" in x for x in m.check())
