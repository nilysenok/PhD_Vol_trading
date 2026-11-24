"""AB, Т-А2: мутанты `dab_reg.py` (CARD разд. 9 «процесс»: запись до отказа № 174, проверка реестра по позиции № 164, N = числу строк № 103, максимум по ключам № 178, N из ключа UE; dry-run пишет; CLI без охраны `__main__` № 187).
Сценарии — `test_s18_dab_reg.py` (проходят на честном модуле, падают на мутанте); копии `dab_reg.py` — в scratchpad `ta2/mut/`."""
from __future__ import annotations

import pytest
import s18_dab_rule_helpers as X
from test_s18_dab_reg import scen_cli, scen_reg

guard = X.guard

ADM = '    if p["admit"]:\n        raise SystemExit("AB: " + "; ".join(p["admit"]) + " — регистрация отказана до записи")\n'
REPL = "    for path in (ps.trials, ps.ckpt):\n        path.with_name(path.name + \".tmp\").replace(path)\n"
KEY = "registered_at=now, n=N, n_base=N_BASE"
MUT = [
    ("dry_run_writes", scen_reg, [("    if not write:\n        return p\n", "    if not write:\n        pass\n")]),
    ("no_admit_refusal", scen_reg, [(ADM, "")]),
    ("write_before_refuse_n174", scen_reg, [(ADM, ""), (REPL, ADM + REPL)]),
    ("n_is_number_of_rows_n103", scen_reg, [(KEY, "registered_at=now, n=len(ids) + ROWS, n_base=N_BASE")]),
    ("n_max_over_keys_n178", scen_reg, [(KEY, 'registered_at=now, n=max(v.get("n", 0) for v in cp.values() if isinstance(v, dict)) + ROWS, n_base=N_BASE')]),
    ("n_is_ue_key", scen_reg, [(KEY, "registered_at=now, n=N_BASE, n_base=N_BASE")]),
    ("n_wide_is_base", scen_reg, [("n_wide=NW,", "n_wide=NW_BASE,")]),
    ("base_not_checked", scen_reg, [('if (base.get("n"), base.get("n_wide")) != (N_BASE, NW_BASE) else []', "if False else []")]),
    ("later_key_ignored", scen_reg, [('return out + (["после %s зарегистрировано: %s — N базы устарел" % (BASE_KEY, later)] if later else [])', "return out")]),
    ("ids_by_position_n164", scen_reg, [('keep_default_na=False)["id"])', 'keep_default_na=False)["id"].iloc[-4:])')]),
    ("key_exists_ignored", scen_reg, [('out += ["ключ %s уже есть" % R.KEY] if R.KEY in cp else []', "out += []")]),
    ("format_ignored", scen_reg, [('out += ["CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys"] if _dump(cp) != raw else []', "out += []")]),
    ("output_exists_ignored", scen_reg, [('if ps.out.exists() and any(p.is_file() for p in ps.out.rglob("*")) else []', "if False else []")]),
    ("role_not_checked", scen_reg, [('if r.get("id") in ROLES and r.get("role") != ROLES[r["id"]]]', "if False]")]),
    ("card_sha_ignored", scen_reg, [('if reg.get("card_sha256") != R.sha(ps.doc / "CARD.md"):', "if False:")]),
    ("admit_v_ignored", scen_reg, [('ad.get("v") == "dab-admit-1" and ', "")]),
    ("admit_truthy", scen_reg, [('ad.get("admitted") is True', 'bool(ad.get("admitted"))')]),
    ("newline_not_added", scen_reg, [('("" if prior.endswith(b"\\n") else "\\n")', '""')]),
    ("other_keys_dropped", scen_reg, [("    cp[R.KEY] = key\n", "    cp = {R.KEY: key}\n")]),
    ("reg_sha_is_card_sha", scen_reg, [("reg_sha256=reg_sha,", 'reg_sha256=R.sha(ps.doc / "CARD.md"),')]),
    ("cli_no_main_guard", scen_cli, [('if __name__ == "__main__":\n    sys.exit(main(sys.argv[1:]))\n', "sys.exit(main(sys.argv[1:]))\n")]),
]


@pytest.mark.parametrize("tag,scen,pairs", MUT, ids=[m[0] for m in MUT])
def test_mutant_caught(tag, scen, pairs):
    X.caught(scen, pairs, tag, mod="dab_reg")
