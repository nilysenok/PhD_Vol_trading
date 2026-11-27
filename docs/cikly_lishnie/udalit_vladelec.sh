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
    # Пути вне HEAD (их вернул хук и поставил в индекс как новые) снимаются из индекса и с диска без коммита;
    # пути из HEAD — git rm и коммит только по ним (чужое в общем индексе не трогается).
    n_vne=0
    while IFS= read -r f; do
        [ -n "$f" ] && [ -e "$f" ] || continue
        git cat-file -e "HEAD:$f" 2> /dev/null && continue
        git rm -q -f -- "$f" && n_vne=$((n_vne + 1))
    done < docs/cikly_lishnie/udalit_iz_git.txt
    set --
    while IFS= read -r f; do
        [ -n "$f" ] && git cat-file -e "HEAD:$f" 2> /dev/null && set -- "$@" "$f"
    done < docs/cikly_lishnie/udalit_iz_git.txt
    if [ $# -gt 0 ]; then
        if git rm -q -f -- "$@" && git commit -q -m "Cleanup: remove closed root GATES files, SDF logs, duplicate zips and dead scripts (docs/cikly_lishnie_fajly.md)" -- "$@"; then
            echo "из git удалено (коммит): $#; снято из индекса без коммита: $n_vne"
        else
            echo "П. 2 НЕ ВЫПОЛНЕН: git rm или commit отказал (см. вывод выше); снято без коммита: $n_vne"
        fi
    else
        echo "из HEAD удалять нечего; снято из индекса без коммита: $n_vne"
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
    # Границы — по часам Мака (MSK); TZ задан явно: при TZ=UTC граница сдвинулась бы на 3 ч (k3_n2.md п. 4).
    cur=$(python3 -c "import sys; sys.path.insert(0, '.'); from fastbt import cache; print(cache.numba_cache_dir().name)")
    TZ=Europe/Moscow find data/fastbt/cache -type f ! -newermt '2026-10-31 11:20:59' -delete
    TZ=Europe/Moscow find data/fastbt/etap1_cache -type f ! -newermt '2026-10-31 11:20:59' -delete
    # bars5m: ключ — sha1(bars5m.py) и входы (fastbt/bars5m.py:78-84); bars5m.py правился 30.10 14:22:56 (9791d992).
    TZ=Europe/Moscow find data/fastbt/bars5m -type f ! -newermt '2026-10-30 14:22:56' -delete
    # s9: 91 мёртвый кэш (k3_n1.md п. 1: ключ с хэшем кода до 31.10, указатели на них не ведут). Страховка — пропуск
    # всего, что назван любой указатель cache_latest*.txt; 4d39089ae4 оставлен (PRICHINA.txt «не удалять»).
    zhivye=$(cat data/fastbt/s9/cache_latest*.txt 2> /dev/null)
    for k in 00ebdec774 026e834983 0425fb454c 07538083df 0cd80be6dd 0da6a289c2 0eca7dc431 104c889bc0 13f99f6ac7 \
             15bc2de89a 17fb126d69 1b528f5205 1d9fc16959 1f6088fbbf 1fef8902fe 2115718a1d 290932ba1a 2e44eb6e4f \
             31dc78d8cf 36a8e4e44a 389f4c294c 3fa1e5f3a2 406a80af94 409379c49e 4127803997 46010f5f4b 476d72ed2a \
             47bb7cf26b 4a8dfaad4f 4ad45a4951 4dada0441c 540f3a9d90 582bd2b836 5e25bf8e9a 61711fafe7 62bb4a1f15 \
             651d4e7a81 663d4f7d98 6769d48a30 6c85975e89 6e6d5b61a8 6fb245df88 7512006549 76ff9cd4c0 788324e45d \
             788da71784 7e489a194e 8071cc8c32 830012092a 85a46c8012 86a077b8a0 89fd4988c2 8dadf7c973 8e76ddb899 \
             8f0ee5ed5a 937849cf2c 97c3ab18e9 9bcafc4f88 9fe392c86d a40d74a49a b608c0b4e5 b887082403 bc6ab0b811 \
             bd0d141fab bda0632521 be1926c5ab bee9fd5b50 c1c5753dcd c558ae837a c841b8636c c9f408035c cc5c880657 \
             cf8c443320 d02dc782f9 d2954b848d d937e20150 db882d99c9 df85263dc7 e112f2dda8 e181c10787 e58ec50848 \
             e68cd18b33 ec55845db9 f1ad109486 f3822c086c f475ffe700 f506ed1eaf f9f1a2139d fc54ca7d9f fcf50ea358 \
             fe17c703d7; do
        case $zhivye in *"$k"*) echo "s9: $k назван указателем — оставлен"; continue ;; esac
        rm -f "data/fastbt/s9/cache_$k.pkl"
    done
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

# 6. Дубли рядов elastic net в data/regen/R2/cache (6,5 ГБ, 12 166 копий, k3_n3.md п. 1) — клоны APFS, как в круге 2:
#    байты, пути, mtime и права те же. Агенту data/ закрыта, поэтому — здесь.
python3 docs/cikly_lishnie/klon.py docs/cikly_lishnie/k3_n3_kloniruemye_data.tsv docs/cikly_lishnie/klon_data_log.tsv data

echo "После:"; df -h . | tail -1
