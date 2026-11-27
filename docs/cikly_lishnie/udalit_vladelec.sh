#!/bin/sh
# Удаление того, что агенту запрещено удалять правами (rm -r, git worktree remove, find -delete), и удаление
# файлов из git, которое хук vernut.sh активной сессии откатывает (круг 1 → круг 2).
# Состав и доказательства — docs/cikly_lishnie_fajly.md (круги 1–3), docs/cikly_lishnie/k1_n*.md, k2_n*.md.
# Запуск владельцем: ! sh docs/cikly_lishnie/udalit_vladelec.sh
# Всё ниже воспроизводимо (кэши, сборка), есть в истории git (п. 2) или сохранено заранее
# (рабочие копии — refs/sohraneno/worktree/*). Части независимы: пропуск одной не останавливает остальные.
set -u
cd "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading" || exit 1
echo "До:"; df -h . | tail -1

# 1. Рабочие копии агентов (22 ГБ). HEAD, незакоммиченное (git stash create) и индекс каждой сохранены в
#    refs/sohraneno/worktree/<имя>/{head,izm,indeks}; без такой ссылки копия пропускается.
for w in .claude/worktrees/agent-*; do
    [ -d "$w" ] || continue
    n=$(basename "$w")
    if git rev-parse -q --verify "refs/sohraneno/worktree/$n/head" > /dev/null ||
       git rev-parse -q --verify "refs/sohraneno/worktree/$n/indeks" > /dev/null; then
        git -C "$w" fsmonitor--daemon stop > /dev/null 2>&1
        git worktree remove --force --force "$w" && echo "снята копия $n"
    else
        echo "нет сохранённой ссылки для $n — пропуск"
    fi
done
git worktree prune

# 2. Файлы из git (список и доказательства — docs/cikly_lishnie/udalit_iz_git.txt, k2_n4_kandidaty.tsv). Только когда
#    ни одна сессия Claude не посреди ответа: иначе её хук vernut.sh вернёт файлы (так откатилось удаление круга 1).
akt=$(find .git/kanon-s -name idet -mmin -60 2> /dev/null)
if [ -n "$akt" ]; then
    echo "Пропуск п. 2: идёт ответ сессии Claude ($(echo $akt | tr '\n' ' ')). Повторите, когда сессии ответят."
else
    set --
    while IFS= read -r f; do [ -e "$f" ] && set -- "$@" "$f"; done < docs/cikly_lishnie/udalit_iz_git.txt
    if [ $# -gt 0 ] && git rm -q -- "$@" && git commit -q -m "Cleanup: remove closed root GATES files, SDF logs, duplicate zips and dead scripts (docs/cikly_lishnie_fajly.md)" -- "$@"; then
        echo "из git удалено файлов: $#"
    fi
fi

# 3. Кэши — только если не идёт расчёт, который их читает (fastbt, R2, scripts/analysis). Python на Маке в ps — «Python».
if pgrep -if 'fastbt|r2_|scripts[./]analysis|vyr_etalony' > /dev/null; then
    echo "Пропуск п. 3: идёт расчёт fastbt/R2/scripts.analysis ($(pgrep -if 'fastbt|r2_|scripts[./]analysis' | tr '\n' ' '))."
else
    # Кэш наборов бустинга R2 (30 ГБ): «производный и одноразовый» (scripts/analysis/r2_dataset_cache.py:5).
    rm -rf data/regen/R2/ds_cache
    # Кэши дымовых прогонов R2 (3,4 ГБ): каждый дым создаёт свежий каталог (r2_driver.py:2005-2020, r2_nogi.py:1559,
    # r2_roli.py:1316); итоги — в CSV рядом.
    rm -rf data/regen/R2/S/driver_smoke/real/cache_2026* data/regen/R2/S/driver_smoke/cache \
           data/regen/R2/L/dym_driver/cache_2026* data/regen/R2/B/driver_smoke_cache* data/regen/R2/B/smoke_cache \
           data/regen/R2/G/dym_batch/cache* data/regen/R2/G/dym/cache* data/regen/R2/E/dym/cache \
           data/regen/R2/R/dym/cache data/regen/R2/S/smoke/cache data/regen/R2/P/dym/ovl_cache \
           data/regen/R2/D/selftest/selftest_cache
    # Кэши fastbt под прежний код: ключ включает хэш кода (fastbt/cache.py:40-48); текущий код — с 31.10 11:20:59.
    cur=$(python3 -c "import sys; sys.path.insert(0, '.'); from fastbt import cache; print(cache.numba_cache_dir().name)")
    find data/fastbt/cache -type f ! -newermt '2026-10-31 11:20:59' -delete
    find data/fastbt/etap1_cache -type f ! -newermt '2026-10-31 11:20:59' -delete
    [ -n "$cur" ] && find data/fastbt/numba_cache -mindepth 1 -maxdepth 1 ! -name "$cur" -exec rm -rf {} +
    rm -rf data/fastbt/fs_cache data/fastbt/tcache_a data/fastbt/tcache_dev data/fastbt/tnumba_a data/fastbt/tnumba_dev
    # Брошенные TemporaryDirectory прерванного прогона (scripts/analysis/vyr_etalony_finaly.py:610, 652).
    rm -rf data/regen/vyr/vyr1/tmpcx8nxhol data/regen/vyr/vyr1/tmpufdw5n3n data/regen/vyr/vyr1/tmpy7su_a1f
fi

# 4. Симлинки-петли на свою же папку (созданы 27.10; ссылок в коде нет). rm без «/» снимает только ссылку.
for l in data/regen/regen data/iss_check/iss_check moex_volatility/moex_volatility data/calendar/calendar data/out/out \
         data/_pre_merge_backup/_pre_merge_backup data/iss_lead/iss_lead data/iss_hist/iss_hist \
         data/models_cache/models_cache data/regen_B_debug/regen_B_debug data/run/run data/iss_ext/iss_ext \
         data/fastbt/figures/figures data/fastbt/dev_v2/dev_v2 data/fastbt/final_series/final_series \
         data/fastbt/legacy_c22a4b3/legacy_c22a4b3 data/regen/harj_struct/W6/W6; do
    [ -L "$l" ] && rm "$l"
done

# 5. Байт-код и кэш pytest (создаются заново).
find . -path ./.claude -prune -o -path ./data -prune -o -path ./.git -prune -o -name __pycache__ -type d -prune -exec rm -rf {} +
rm -rf .pytest_cache

echo "После:"; df -h . | tail -1
