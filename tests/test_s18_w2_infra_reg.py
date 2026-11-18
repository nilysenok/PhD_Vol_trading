"""W2-INFRA-T: регистратор волны W2 (`w1_reg.use_wave`, `w1_reg_w2`; Ж-275): N из строки `W2-N:` плана, ключ `S.W2.<X>.registered`, plan_sha256, отказы до записи; W1 не меняется.
Переключение волны — глобальное состояние процесса: фикстура возвращает `use_wave("W1")` после каждого теста и проверяет «W1 на входе» (№ 43/52). Только копии в tmp_path.
Модуль под тестом — боевой; при `W1_MUT_DIR` — копия `w1_reg.py` (и, если есть, `w1_reg_w2.py`) оттуда (`test_s18_w2_infra_mut.py`)."""
import json
import os

import pytest
from w1_reg_common import BATTLE, NOW, RG, chk, dump, reg, rewrite_reg, sha, snap, team
from w1_reg_common import team as _team
from w1_reg_common import world as w1world


def team(w, x="A", ids=None):
    """Манифест команды; для G…J — минимальные роли W2 (`rows_roles`): одна main; у G ровно одна ablx (kind off), у J ровно одна refit; прочие — ctrl. Поэтому у G и J минимум 2 строки."""
    kw = _team(w, x, ids)
    if x in "GHIJ":
        def roles(m):
            for i, r in enumerate(m["rows"]):
                r["role"] = "main" if i == 0 else "ablx" if (x == "G" and i == 1) else "refit" if (x == "J" and i == 1) else "ctrl"
                if r["role"] == "ablx":
                    r["kind"] = "off"
        rewrite_reg(kw, roles)
    return kw

# база волны W2 (`w2_n`): ключи S.W1.* с N ровно 933 / 3571 и никакой другой `.registered` (кроме S.W2.*) с N выше базы
W2BASE = {"S.RR.registered": dict(n=885, n_wide=3475), "S.W1.Z.registered": dict(n=933, n_wide=3571, rows=1), "plain": {"x": 1}}


def world(tmp, extra=None, w1=False):
    w = w1world(tmp, extra if w1 else None)
    if not w1:
        w["ckpt"].write_text(dump({**W2BASE, **(extra or {})}), encoding="utf-8")
    return w


LINE = "W2-N: base_n=933 base_nw=3571 res=20 res_w=40 rmax=5"      # не совпадает с W1 (48 / 96 / 8): отличает «правило из плана» от зашитого
N2, NW2 = 933 + 20, 3571 + 40


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF"), "волна протекла из предыдущего теста (№ 43/52)"
    yield
    if not os.environ.get("W2T_NO_RESET"):       # W2T_NO_RESET — мутация «волна не сброшена после теста» (test_s18_w2_infra_mut)
        RG.use_wave("W1")


def plan(tmp, text=None):
    p = tmp / "W2_STAT_PLAN.md"
    p.write_text("# план\n%s\n" % LINE if text is None else text, encoding="utf-8")
    return p


def on(tmp):
    p = plan(tmp)
    RG.use_wave("W2", p)
    return p


def k2(kw, x="G"):
    return json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W2.%s.registered" % x]


def test_known_answer_n_from_plan_line_key_and_plan_sha(tmp_path):
    p = on(tmp_path)
    kw = team(world(tmp_path), "G")
    prior = kw["trials"].read_bytes()
    assert reg(kw) == 3
    cp = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
    assert dump(cp) == kw["ckpt"].read_text(encoding="utf-8") and {k: v for k, v in cp.items() if not k.startswith("S.W2.")} == W2BASE
    assert "S.W1.G.registered" not in cp
    k = cp["S.W2.G.registered"]
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (N2, NW2, 933, 3571, 3)      # 933 + res; 3571 + res_w (не 885 / 3475, не база + строки)
    assert k["ids"] == ["G1", "G2", "G3"] and k["registered_at"] == NOW and k["plan_sha256"] == sha(p) and k["card_sha256"] == sha(kw["docs"] / "CARD.md")
    assert kw["trials"].read_bytes().startswith(prior) and chk(kw) == []


def test_n_is_the_same_for_all_teams_and_row_counts(tmp_path):
    on(tmp_path)
    w = world(tmp_path)
    a, b, c = team(w, "G", ["G1", "G2"]), team(w, "H", ["H%d" % i for i in range(5)]), team(w, "J", ["J1", "J2"])
    for kw in (a, b, c):
        reg(kw)
    assert [(k2(a, "G")["n"], k2(a, "G")["n_wide"]), (k2(b, "H")["n"], k2(b, "H")["n_wide"]), (k2(c, "J")["n"], k2(c, "J")["n_wide"])] == [(N2, NW2)] * 3
    assert chk(a) == [] and chk(b) == [] and chk(c) == []     # G не ломается регистрацией H, J (№ 178)


def test_w2_does_not_need_s_rr_and_ignores_w1_rows_in_reserve(tmp_path):
    on(tmp_path)
    w = world(tmp_path)
    w["ckpt"].write_text(dump({"S.W1.A.registered": dict(n=933, n_wide=3571, rows=48), "plain": {"x": 1}}), encoding="utf-8")       # S.RR нет; W1-резерв исчерпан
    kw = team(w, "G")
    reg(kw)
    assert k2(kw)["n"] == N2


@pytest.mark.parametrize("used,rows,ok", [(0, 5, True), (15, 5, True), (16, 5, False), (19, 2, False), (18, 2, True), (10, 3, True)])      # у G минимум 2 строки (main + ablx)
def test_reserve_boundaries_sum_of_all_s_w2(tmp_path, used, rows, ok):
    on(tmp_path)
    w = world(tmp_path, extra={"S.W2.J.registered": dict(rows=used), "S.W2.J.eval": dict(rows=99)} if used else None)    # не-registered ключ в сумму не входит
    kw = team(w, "G", ["G%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before, "отказ после записи (№ 174)"


@pytest.mark.parametrize("rows", [6, 8, 9])
def test_rows_over_rmax_refused_before_write(tmp_path, rows):
    on(tmp_path)
    kw = team(world(tmp_path), "G", ["G%d" % i for i in range(rows)])
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


def _base_bad(name):
    ex = {"no_w1_key": None, "w1_key_n_885": {"S.W1.Z.registered": dict(n=885, n_wide=3571, rows=1)}, "w1_key_wide_3475": {"S.W1.Z.registered": dict(n=933, n_wide=3475, rows=1)},
          "w1_key_n_above": {"S.W1.Z.registered": dict(n=934, n_wide=3571, rows=1)}, "other_key_n_above": {"S.AA.registered": dict(n=2000, n_wide=3000)},
          "other_key_wide_above": {"S.AA.registered": dict(n=10, n_wide=3572)}, "one_w1_key_wrong_of_two": {"S.W1.Y.registered": dict(n=885, n_wide=3475, rows=1)}}[name]
    return ex


@pytest.mark.parametrize("name", ["no_w1_key", "w1_key_n_885", "w1_key_wide_3475", "w1_key_n_above", "other_key_n_above", "other_key_wide_above", "one_w1_key_wrong_of_two"])
def test_base_of_wave_checked_in_checkpoint_before_write(tmp_path, name):
    on(tmp_path)
    kw = team(world(tmp_path), "G")
    cp = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
    ex = _base_bad(name)
    if ex is None:
        cp = {k: v for k, v in cp.items() if not k.startswith("S.W1.")}
    else:
        cp.update(ex)
    kw["ckpt"].write_text(dump(cp), encoding="utf-8")
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


def test_base_check_ignores_other_w2_keys_with_n_above_base(tmp_path):
    on(tmp_path)
    kw = team(world(tmp_path, extra={"S.W2.H.registered": dict(n=N2, n_wide=NW2, rows=2)}), "G")
    reg(kw)
    assert k2(kw)["n"] == N2


def test_rows_zero_refused(tmp_path):
    on(tmp_path)
    kw = team(world(tmp_path), "G")
    rewrite_reg(kw, lambda m: m.update(rows=[]))
    with pytest.raises(SystemExit):
        reg(kw)


BAD_PLANS = {
    "missing_file": None,
    "no_line": "# нет строки\nW1-N: base_n=933\n",
    "missing_field": "W2-N: base_n=933 base_nw=3571 res=20 res_w=40\n",
    "extra_field": LINE + " zz=1\n",
    "rmax_over_res": "W2-N: base_n=933 base_nw=3571 res=4 res_w=8 rmax=5\n",
    "zero": "W2-N: base_n=933 base_nw=3571 res=0 res_w=40 rmax=0\n",
    "not_numbers": "W2-N: base_n=a base_nw=3571 res=20 res_w=40 rmax=5\n",
    "indented_line": "  " + LINE + "\n",
}


@pytest.mark.parametrize("name", sorted(BAD_PLANS))
def test_plan_without_valid_w2n_refuses_and_wave_stays_w1(tmp_path, name):
    p = tmp_path / "W2_STAT_PLAN.md"
    if BAD_PLANS[name] is not None:
        p.write_text(BAD_PLANS[name], encoding="utf-8")
    with pytest.raises(SystemExit):
        RG.use_wave("W2", p)
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF") and RG.W1_RES == 48     # состояние не тронуто при отказе


@pytest.mark.parametrize("how", ["line_removed", "file_deleted"])
def test_plan_lost_after_switch_refuses_registration_before_write(tmp_path, how):
    p = on(tmp_path)
    kw = team(world(tmp_path), "G")
    p.write_text("# строки нет\n", encoding="utf-8") if how == "line_removed" else p.unlink()
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


def test_teams_by_wave(tmp_path):
    w = world(tmp_path)
    g, a = _team(w, "G"), team(w, "A")          # манифест G без ролей W2: W1-регистрация могла бы его принять, если бы G был допустим
    with pytest.raises(SystemExit):
        reg(g)                                  # W1: G не принимается
    on(tmp_path)
    with pytest.raises(SystemExit):
        reg(a)                                  # W2: A не принимается
    assert RG.key_of("G") == "S.W2.G.registered" and RG.TEAMS == tuple("GHIJ")
    RG.use_wave("W1")
    assert RG.key_of("A") == "S.W1.A.registered" and RG.TEAMS == tuple("ABCDEF")


def test_use_wave_unknown_wave_refused(tmp_path):
    with pytest.raises(SystemExit):
        RG.use_wave("W15", plan(tmp_path, LINE + "\nW15-N: base_n=933 base_nw=3571 res=20 res_w=40 rmax=5\n"))      # строка плана есть — отказ только из-за неизвестной волны
    assert RG.WAVE[0] == "W1"


def test_use_wave_w1_restores_everything(tmp_path):
    on(tmp_path)
    assert (RG.W1_RES, RG.W1_RES_W, RG.W1_RMAX, RG.W1_BASE_N, RG.W1_BASE_NW) == (20, 40, 5, 933, 3571) and RG.PLAN == tmp_path / "W2_STAT_PLAN.md"
    RG.use_wave("W1")
    assert (RG.W1_RES, RG.W1_RES_W, RG.W1_RMAX, RG.W1_BASE_N, RG.W1_BASE_NW) == (48, 96, 8, 885, 3475) and RG.WAVE[0] == "W1" and RG.DOCS.name == "W1" and RG.OUT.name == "W1"
    assert RG.PLAN.name == "W1_STAT_PLAN.md"


@pytest.mark.parametrize("name", ["outs", "key", "fmt", "id", "card"])
def test_w2_refusals_before_any_write(tmp_path, name):
    on(tmp_path)
    kw = team(world(tmp_path), "G")
    if name == "outs":
        kw["out"].mkdir(parents=True)
        (kw["out"] / "x.parquet").write_text("x")
    elif name == "key":
        cp = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
        kw["ckpt"].write_text(dump({**cp, "S.W2.G.registered": {"n": 1}}), encoding="utf-8")
    elif name == "fmt":
        kw["ckpt"].write_text(json.dumps(json.loads(kw["ckpt"].read_text(encoding="utf-8")), indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    elif name == "id":
        kw["trials"].write_text(kw["trials"].read_text(encoding="utf-8") + "G2,n,f,p,s,t\n", encoding="utf-8")
    else:
        (kw["docs"] / "CARD.md").write_text("другая\n", encoding="utf-8")
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


def test_check_catches_old_sequential_n_and_w1_n_in_w2_key(tmp_path):
    on(tmp_path)
    kw = team(world(tmp_path), "G")
    reg(kw)
    assert chk(kw) == []
    for bad in (dict(n=933 + 3, n_wide=NW2), dict(n=933 + 48), dict(n=N2, n_wide=3475 + 96), dict(n_base=885)):
        cp = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
        good = dict(cp["S.W2.G.registered"])
        cp["S.W2.G.registered"].update(bad)
        kw["ckpt"].write_text(dump(cp), encoding="utf-8")
        assert chk(kw) != [], bad
        cp["S.W2.G.registered"] = good
        kw["ckpt"].write_text(dump(cp), encoding="utf-8")


def test_w1_unchanged_after_w2_n_933_check_a_to_e(tmp_path):
    w = world(tmp_path)
    g = team(w, "G")
    on(tmp_path)
    reg(g)
    RG.use_wave("W1")
    kws = [team(w, x, [x + "1"]) for x in "ABCDE"]
    for kw in kws:
        reg(kw)
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    for x in "ABCDE":
        k = cp["S.W1.%s.registered" % x]
        assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"]) == (933, 3571, 885, 3475) and RG.key_of(x) == "S.W1.%s.registered" % x
    assert all(chk(kw) == [] for kw in kws) and "S.W2.G.registered" in cp
    with pytest.raises(SystemExit):
        chk(g)                                  # под W1 команда G не принимается и в check


def test_w1_reserve_ignores_w2_rows(tmp_path):
    w = world(tmp_path, extra={"S.W2.G.registered": dict(rows=19), "S.W1.F.registered": dict(rows=45)}, w1=True)
    kw = team(w, "A")
    reg(kw)                                     # 45 + 3 = 48: S.W2-строки в резерв W1 не входят
    assert json.loads(w["ckpt"].read_text(encoding="utf-8"))["S.W1.A.registered"]["n"] == 933


def test_battle_files_untouched_by_everything_above():
    h = {str(p): sha(p) for p in BATTLE}
    RG.main([])
    assert {str(p): sha(p) for p in BATTLE} == h


def test_zz_canary_wave_is_w1_at_the_end():
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF") and RG.key_of("A") == "S.W1.A.registered"
