#!/bin/sh
# Синтетика для п. 2 скрипта владельца: в HEAD — a.md; в индексе как новый — b.md (вне HEAD); чужой staged — c.md.
# Ожидание: a.md удалён коммитом, b.md снят из индекса и с диска без коммита, c.md остаётся staged, коммит только с a.md.
set -u
SRC=${SRC:-"/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/cikly_lishnie/udalit_vladelec.sh"}
T=$(mktemp -d "${TMPDIR:-/tmp}/p2.XXXXXX")
cd "$T" || exit 1
git init -q . && git config core.fsmonitor false && git config user.email t@t && git config user.name t
mkdir -p docs/cikly_lishnie
echo a > a.md && git add a.md && git commit -qm init
echo b > b.md && echo c > c.md && git add b.md c.md
printf 'a.md\nb.md\nnet_takogo.md\n' > docs/cikly_lishnie/udalit_iz_git.txt
awk '/^# 2\. /{f=1} /^# 3\. /{f=0} f' "$SRC" > p2.sh
sh p2.sh
ok=1
git cat-file -e HEAD:a.md 2> /dev/null && { echo "FAIL: a.md в HEAD"; ok=0; }
[ -e b.md ] && { echo "FAIL: b.md на диске"; ok=0; }
git ls-files --error-unmatch b.md > /dev/null 2>&1 && { echo "FAIL: b.md в индексе"; ok=0; }
git diff --cached --name-only | grep -qx c.md || { echo "FAIL: c.md не staged"; ok=0; }
[ "$(git show --name-only --format= HEAD)" = "a.md" ] || { echo "FAIL: коммит не только a.md"; ok=0; }
[ $ok = 1 ] && echo "P2 OK" || exit 1
