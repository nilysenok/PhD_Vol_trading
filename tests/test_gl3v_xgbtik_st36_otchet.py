"""К11-Л3: отчёт и открытие круга 11 на синтетическом пакете (192 кандидата, формы exp и T2c30; потеря каждой пары известна: r = rv / f).
Известный ответ: у всех пар r = 1,2, кроме `T28lpc62kv50` (r = 1,02, лучшая по dev на всех горизонтах) — выбор круга: T28lpc62kv50 на h1, h5, h22, все допущены; попыток 2 + 64 × 2 = 130;
отчёт содержит (г) «Рядом» (ob25 выбранной, восемь опор без деревьев, пары на `st`, K14), (ж) «По шести опорам», (з) умолчания; все таблицы не шире 60 знаков; `--check` совпадает."""
from __future__ import annotations

import test_gl3v_xgbtik_st30_helpers as H

from models_v2.gl3v.xgbtik import st30_kandidaty as K, st30_reestr as RE, st30_run as RUN, st36_kandidaty as K36, st36_pravilo as Q

DA = "да, 07.12.2026, тест"
BEST = "T28lpc62kv50"


def world(tmp_path, monkeypatch, umolch=None, best=BEST):
    cands = K36.candidates_k11()
    spec = {(r["stupen"], int(r["h"])): (1.02 if r["stupen"] == best else 1.2,) * 3 for r in cands}
    pkg = H.make_package(spec, cands=cands)
    ctx, pkg = H.write_world(tmp_path, None, pkg, krug=11, cands=cands)
    monkeypatch.setattr(RE, "PACKAGES", {pkg.name: pkg})
    if umolch is not None:
        (ctx.krug_dir(11) / "UMOLCHANIYA.md").write_text(umolch, encoding="utf-8")
    return ctx


def run(ctx) -> str:
    assert RUN.otkryt(ctx, 11, DA, log=lambda *_: None) == 0
    return (ctx.krug_dir(11) / "OTCHET_KRUG_11.md").read_text(encoding="utf-8")


def test_known_answer_choice_and_sections(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch, "- У13. тест\n")
    text = run(ctx)
    vy = (ctx.krug_dir(11) / "VYBOR_K11.csv").read_text(encoding="utf-8").splitlines()
    assert [ln.split(";")[2] for ln in vy[1:]] == [BEST] * 3 and all(ln.split(";")[1] == "допущена" for ln in vy[1:])
    assert "Попыток нарастающим итогом: 130;" in text
    for head in ("## (г) Рядом", "## (ж) По шести опорам", "## (з) Умолчания, принятые без владельца\n\n- У13. тест"):
        assert head in text
    assert text.index("## (ж)") < text.index("## (з)") and "Выбрана опора lpc62k: допущенная пара есть на каждом из трёх горизонтов (целей взято 8 из 8)." in text
    assert "| lpc62k | 2 | 3 | 3 | 8 |" in text and "| lpc62g | 2 | 3 | 3 | 8 |" in text
    near = text.split("## (г) Рядом")[1].split("## (д)")[0]
    for label in ("ob25 выбранной опоры", "опора lpceg без дер.", "опора st без дер.", "st: общие v", "st: бумаги b", "HAR-J K14"):
        assert label in near
    assert all(len(ln) <= 60 for ln in text.splitlines() if ln.startswith("|"))
    assert RUN.check(ctx, 11, log=lambda *_: None) == 0


def test_fallback_report_says_goal_not_taken(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch)
    pkg = RE.PACKAGES["fake"]
    old = pkg.frames

    def hard(stage, rows):  # у всех пар 2019 хуже цели 0,270: полной опоры нет
        fr = old(stage, rows)
        for f in fr.values():
            f.loc[f["date"].dt.year == 2019, "f"] *= 0.2
        return fr
    monkeypatch.setitem(RE.PACKAGES, "fake", RE.Package(pkg.name, pkg.stages, pkg.ready, pkg.forms, frames=hard, rows=pkg.rows, harj=pkg.harj))
    text = run(ctx)
    assert "полной опоры нет — цель круга не взята" in text and "| нет |" in text


def test_dry_run_accepts_file_and_does_not_write(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch)
    before = H.snapshot(ctx)
    msgs = []
    assert RUN.suho(ctx, 11, log=msgs.append) == 0 and "сухая проверка: ошибок нет; ступеней 64, пар (ступень, форма) 128" in msgs[-1]
    assert H.snapshot(ctx) == before and not (ctx.krug_dir(11) / "OTCHET_KRUG_11.md").exists()


def test_dry_run_refuses_when_cells_not_ready_and_writes_nothing(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch)
    pkg = RE.PACKAGES["fake"]
    monkeypatch.setitem(RE.PACKAGES, "fake", RE.Package(pkg.name, pkg.stages, lambda s, h: (0, 459) if s == BEST else (459, 459), pkg.forms, frames=pkg.frames, rows=pkg.rows, harj=pkg.harj))
    before, msgs = H.snapshot(ctx), []
    assert RUN.suho(ctx, 11, log=msgs.append) == 2 and "не готово" in msgs[-1] and BEST in msgs[-1]
    assert H.snapshot(ctx) == before


def test_st_in_choice_is_refused_before_any_write(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch)
    path = ctx.krug_dir(11) / "KANDIDATY.csv"
    rows = [{**r, "rol": "vybor"} if r["gruppa"] == "st" else r for r in K36.candidates_k11()]
    path.write_text(K.csv_text(rows), encoding="utf-8")
    before = H.snapshot(ctx)
    try:
        RUN.otkryt(ctx, 11, DA, log=lambda *_: None)
        raise AssertionError("st в выборе должен отказать")
    except K.Refusal as e:
        assert "пары не шести опор" in str(e)
    assert H.snapshot(ctx) == before and Q.SIX[0] == "lpc62k"


def test_umolch_wide_table_refused(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch, "| " + "x" * 70 + " |\n")
    before = H.snapshot(ctx)
    try:
        RUN.otkryt(ctx, 11, DA, log=lambda *_: None)
        raise AssertionError("широкая таблица должна отказать")
    except ValueError as e:
        assert "шире 60" in str(e)
    assert H.snapshot(ctx) == before
