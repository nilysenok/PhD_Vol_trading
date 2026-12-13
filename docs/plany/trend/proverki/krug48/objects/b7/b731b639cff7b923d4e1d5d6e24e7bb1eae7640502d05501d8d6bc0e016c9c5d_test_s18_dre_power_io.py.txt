"""KT, G5–G7: `write` / `check` / `render` / `fill` на tmp-корне (боевые выходы и CHECKPOINT не трогаются; `compute` подменён готовым результатом синтетики).
Мутанты (копии `dre_power.py` в scratchpad, `DREKT_MUT_DIR`): `--check` пишет, запись до проверки, повторная запись иным содержимым, число в KRITERII.md не из CSV."""
import pytest

import s18_dre_power_helpers as H
from s18_dre_power_fix import BLOCKS, doc_text, env, synth  # noqa: F401

P = H.P


def guards(ps):
    return H.snap([ps.ckpt, ps.trials])


def test_write_creates_csv_and_blocks_guards_untouched_and_rewrite_is_noop(env):  # noqa: F811
    ps, res, d, _ = env
    g = guards(ps)
    P.write(ps)
    csv = (d / P.CSV_NAME).read_text(encoding="utf-8")
    assert csv == P.texts(res)[P.CSV_NAME] and csv.startswith('# {"v": "dre-power-1"}') and "код sha256" in csv.split("\n")[1] and "входы sha256" in csv.split("\n")[2]
    assert not list(d.glob("*.tmp")) and guards(ps) == g
    s = H.snap(d.iterdir())
    P.write(ps)
    assert H.snap(d.iterdir()) == s                                                                                  # тем же — без изменений (и mtime)


def test_rewrite_with_other_content_refused_and_nothing_changes(env):  # noqa: F811
    ps, res, d, _ = env
    P.write(ps)
    csv = d / P.CSV_NAME
    csv.write_text(csv.read_text(encoding="utf-8").replace("sigma_lr", "sigma_LR", 1), encoding="utf-8")
    s = H.snap(d.iterdir())
    with pytest.raises(SystemExit, match="иным содержимым"):
        P.write(ps)
    assert H.snap(d.iterdir()) == s
    csv.write_text(P.texts(res)[P.CSV_NAME], encoding="utf-8")                                                       # блок документа с иным содержимым
    doc = d / P.DOC_NAME
    doc.write_text(doc.read_text(encoding="utf-8").replace("<!-- /dre_power:nh -->", "число 42\n<!-- /dre_power:nh -->"), encoding="utf-8")
    s = H.snap(d.iterdir())
    with pytest.raises(SystemExit, match="уже заполнен"):
        P.write(ps)
    assert H.snap(d.iterdir()) == s


def test_refusal_before_first_write_csv_not_created(env):  # noqa: F811
    ps, res, d, _ = env
    doc = d / P.DOC_NAME
    doc.write_text(doc.read_text(encoding="utf-8").replace("<!-- /dre_power:nh -->", "чужое\n<!-- /dre_power:nh -->"), encoding="utf-8")
    with pytest.raises(SystemExit):
        P.write(ps)
    assert not (d / P.CSV_NAME).exists()                                                                             # отказ до записи: CSV не появился
    doc.unlink()
    with pytest.raises(SystemExit, match="нет KRITERII.md"):
        P.write(ps)
    assert not (d / P.CSV_NAME).exists()
    doc.write_text(doc_text().replace("<!-- dre_power:procedure -->\n<!-- /dre_power:procedure -->\n", ""), encoding="utf-8")   # нет одного блока
    with pytest.raises(SystemExit, match="нет блоков"):
        P.write(ps)
    assert not (d / P.CSV_NAME).exists()


def test_write_refuses_when_checkpoint_changes_during_compute(env, monkeypatch):  # noqa: F811
    ps, res, d, _ = env

    def evil(ps_=None):
        ps.ckpt.write_text('{"x": 1}', encoding="utf-8")
        return res
    monkeypatch.setattr(P, "compute", evil)
    with pytest.raises(SystemExit, match="изменились"):
        P.write(ps)
    assert not (d / P.CSV_NAME).exists()


def test_check_reads_only_ok_after_write_and_catches_tampering(env):  # noqa: F811
    ps, res, d, root = env
    P.write(ps)
    s = H.snap(list(d.iterdir()) + [ps.ckpt, ps.trials])
    assert P.check(ps) == [] and H.snap(list(d.iterdir()) + [ps.ckpt, ps.trials]) == s                              # снимок (sha + mtime) равен
    csv, doc = d / P.CSV_NAME, d / P.DOC_NAME
    good_csv, good_doc = csv.read_text(encoding="utf-8"), doc.read_text(encoding="utf-8")
    csv.write_text(good_csv.replace(",act,H1,sigma_lr,", ",act,H1,sigma_lr,9", 1), encoding="utf-8")
    s = H.snap(d.iterdir())
    assert P.check(ps) and H.snap(d.iterdir()) == s                                                                  # подмена ячейки CSV; на красной проверке тоже ничего не пишет
    csv.write_text(good_csv, encoding="utf-8")
    doc.write_text(good_doc.replace(P._i(res["nh"]), "9 999", 1), encoding="utf-8")
    assert any("блоки" in b for b in P.check(ps))                                                                    # число в документе не из CSV
    doc.write_text(good_doc, encoding="utf-8")
    assert P.check(ps) == []
    csv.unlink()
    assert P.check(ps) and not csv.exists()                                                                          # нет CSV: отчёт о расхождении, файл не создан


def test_render_numbers_come_from_csv_cells(env):  # noqa: F811
    ps, res, d, _ = env
    df = P.parse(P.texts(res)[P.CSV_NAME])
    out = P.render(df)
    nh = res["nh"]
    assert set(out) == set(BLOCKS) and "1 150" not in out["nh"] and P._i(nh) in out["nh"] and "(N_H)" in out["precision"] and "(N_H)" in out["power_act"]
    f3 = lambda v: ("%.3f" % v).replace("-", "−").replace(".", ",")  # noqa: E731
    for n in (500, nh):
        row = [r for r in out["precision"].split("\n") if r.startswith("| %s" % P._i(n))][0]
        assert f3(H.val(df, "hw_pct", "act", "H1", "", None, n)) in row and f3(H.val(df, "hw_A", "act", "A_K2", "", None, n)) in row
    hz = [r for r in out["horizon"].split("\n") if r.startswith("| основной")][0]
    assert P._i(nh) in hz and f3(H.val(df, "horizon", "act", "Gminus_avg", "main:sim_power_at_N_H", 0.05, 0)) in hz
    pr = [r for r in out["procedure"].split("\n") if r.startswith("| goalA5")][0]
    assert f3(H.val(df, "procedure", "act", "P_goal_yes", "goalA5", 0.05, nh)) in pr
    row = [r for r in out["nreq"].split("\n") if r.startswith("| H1, Δ −0,885")][0]
    assert [c.strip() for c in row.strip("|").split("|")[1:]] == [P._i(H.val(df, "n_req", s, "H1", "decl", 0.05, 0)) for s in P.SAMPLES]      # все четыре выборки — свои ячейки


def test_fill_strict_refusals_and_idempotence(env):  # noqa: F811
    _, res, d, _ = env
    blocks = P.render(P.parse(P.texts(res)[P.CSV_NAME]))
    once = P.fill(doc_text(), blocks)
    assert P.fill(once, blocks) == once and P.fill(once, blocks, strict=False) == once
    with pytest.raises(SystemExit, match="иным содержимым"):
        P.fill(once.replace("<!-- /dre_power:nh -->", "лишнее\n<!-- /dre_power:nh -->"), blocks)
    with pytest.raises(SystemExit, match="неизвестный блок"):
        P.fill(doc_text() + "<!-- dre_power:zzz -->\n<!-- /dre_power:zzz -->\n", blocks)
    with pytest.raises(SystemExit, match="нет блоков"):
        P.fill("# пусто\n", blocks)
