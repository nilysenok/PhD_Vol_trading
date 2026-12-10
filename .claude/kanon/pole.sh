# Общее для хуков канона: . "$(dirname "$0")/pole.sh"; nachalo — прочитать вход хука и перейти в папку проекта.
# Папка — из поля cwd входа, а не из $CLAUDE_PROJECT_DIR: в рабочей копии (worktree) тот указывает на главную
# копию, и журнал с коммитами ушли бы не туда. Нужен jq или python3.
# Имена файлов от git — без кавычек: иначе «данные.csv» приходит как "\320\264…", файл по нему не находится, и
# возврат, секреты, предел строк и хэш кода молча пропускали кириллицу (разбор механики v8.7).
git() { command git -c core.quotePath=false "$@"; }
koren() {  # папка проекта: ближайшая вверх с .claude/kanon (из src/ и вложенного клона — не они), иначе корень git
    d=$(pwd)
    while [ ! -f "$d/.claude/kanon/pole.sh" ] && [ "$d" != / ]; do d=$(dirname "$d"); done
    if [ -f "$d/.claude/kanon/pole.sh" ]; then printf '%s' "$d"; else git rev-parse --show-toplevel 2> /dev/null || pwd; fi
}
pole() {  # поле входа: pole prompt, pole command (из tool_input), pole cwd
    if command -v jq > /dev/null 2>&1; then printf '%s' "$VHOD" | jq -r --arg k "$1" '.[$k] // .tool_input[$k] // empty'
    else printf '%s' "$VHOD" | python3 -c 'import json,sys;d=json.load(sys.stdin);k=sys.argv[1];v=d.get(k,(d.get("tool_input") or {}).get(k,""));print(v if isinstance(v,str) else json.dumps(v))' "$1"
    fi
}
nachalo() {
    VHOD=$(cat)
    P=$(pole cwd); [ -n "$P" ] && [ -d "$P" ] || P=${CLAUDE_PROJECT_DIR:-.}
    cd "$P" 2> /dev/null || exit 0
    P=$(koren); cd "$P" || exit 0
    Z="$P/.claude/kanon/porucheniya.md"
    KANON_SID=$(pole session_id | tr -cd 'A-Za-z0-9' | cut -c1-8); export KANON_SID  # и скриптам, которых зовёт хук
    GD=$(git rev-parse --git-dir 2> /dev/null)  # один раз: запуск git — 24 мс, а меткам сессии он нужен на каждом шаге
}
chitat() {  # сырое значение ключа из .claude/kanon.json проекта
    f=.claude/kanon.json; [ -f "$f" ] || return 0
    if command -v jq > /dev/null 2>&1; then jq -r --arg k "$1" '.[$k] | if . == null then empty else tostring end' "$f" 2> /dev/null  # «// empty» глотал false
    else python3 -c 'import json,sys;v=json.load(open(sys.argv[1])).get(sys.argv[2]);print("" if v is None else json.dumps(v) if not isinstance(v,str) else v)' "$f" "$1" 2> /dev/null; fi
}
param() {  # из .claude/kanon.json; нет ключа — из профиля ("profil": rutina, deshevo, vazhno, bolshoe); нет и там — умолчание
    v=$(chitat "$1")
    if [ -z "$v" ]; then
        case "$(chitat profil):$1" in
            rutina:model) v=sonnet ;; rutina:effort) v=medium ;;
            deshevo:model) v=haiku ;; deshevo:kontekst_okno) v=100000 ;; deshevo:kontekst_porog) v=90000 ;; deshevo:etalon_vozvrat) v=0 ;; deshevo:vnimatelno|deshevo:brigada) v=false ;;
            vazhno:model) v=opus ;; vazhno:effort) v=high ;; vazhno:priyomka|vazhno:poisk_agenty|vazhno:navyki) v=true ;;
            bolshoe:model) v=opus ;; bolshoe:effort) v=medium ;;
            bolshoe:priyomka|bolshoe:pereproverka|bolshoe:poisk_agenty|bolshoe:navyki) v=true ;;
        esac
    fi
    printf '%s' "${v:-$2}"
}
posl() {  # последнее поручение владельца этой сессии (метка «<!-- s:… -->» в заголовке), иначе последнее в журнале
    awk -v s="${KANON_SID:-}" '/^## /{if (moj) mb = b; b = ""; moj = s != "" && index($0, "<!-- s:" s " -->"); n = 1; next}
        n {b = b $0 "\n"} END {if (moj) mb = b; printf "%s", (mb != "" ? mb : b)}' "$Z" 2> /dev/null
}
prosit() {  # последнее поручение просит (шаблон ERE): «ничего не удаляй», «не надо удалять» — не просьба
    # Вопрос владельцу из журнала считается, только если ответ — «да»: «Можно удалить X?» — «Нет, оставь» — не просьба
    # (NI 25.11: «Да, удали (Recommended)» в окне вопросов не засчитывалось — агент трижды просил написать словами).
    posl | R=$1 perl -CSD -Mutf8 -e 'my $r = $ENV{R}; utf8::decode($r); local $/; $_ = lc(<STDIN> // "");
        s{^вопрос владельцу:(.*)\nответ владельца:(.*)$}{my ($q, $o) = ($1, $2); $o =~ /^\s*(да|yes|ок|ok|можно|давай)\b/ && $o !~ /нельзя|\bне\s/ ? "$o $q" : $o}gme;
        s/кнопк\w*\s+[«"]?(?:$r)[\w»"]*//g;  # «кнопку «Удалить»», «команду rm» — не просьба удалить
        s/(?:команд\w*|справк\w*)\s+[«"]?rm\b//g;
        s/(?<!\w)(?:не|нельзя|без|запрещ\w*)(?:\s+[\w-]+){0,2}?\s+[\w-]*?(?:$r)[\w-]*//g; exit(/$r/ ? 0 : 1)'
}
# «почисти проект от копий», «убери всё лишнее» — тоже просьба удалить (sdf-bonds 25.11: «всё лишнее убери» не засчитано,
# цель не достигнута); «почисти код от лишних print», «оперативку почистить» — нет: только рядом с файлами, папками, копиями
UDALIT='удали|удалить|удаляй|снеси|(почист\w*|вычист\w*)\s+(\S+\s+){0,3}?(файл|папк|копи|мусор|проект|репозитор)|(убери|почист\w*|удали)\s+вс[её]\s+лишн|вс[её]\s+лишнее\s+(убери|удали)|(^|[^a-z])rm '
pasport() {  # команда из строки паспорта: pasport 'Проверка (одна команда)'
    sed -n "s/^- \*\*$1:\*\*[^\`]*\`\([^\`]*\)\`.*/\1/p" CLAUDE.md 2> /dev/null | head -n 1
}
predel() {  # predel СЕК команда… — команда в своей группе процессов; по истечении убита вся группа (и дети), код 142, иначе код команды
    # `alarm + exec` убивал только sh: его дети (python) жили дальше и писали файлы уже во время коммита, а v=$(…) ждал закрытия вывода.
    perl -e 'my $n = shift; my $p = fork; defined $p or exit 127;
        if (!$p) {setpgrp(0, 0); exec @ARGV; exit 127}
        my $ub = sub {kill "KILL", -$p; kill "KILL", $p};
        $SIG{ALRM} = sub {$ub->(); waitpid($p, 0); exit 142};
        $SIG{$_} = sub {$ub->(); exit 143} for qw(TERM INT HUP);
        alarm $n; my $w; while (($w = waitpid($p, 0)) < 0) {last unless $!{EINTR}}
        my $s = $?; exit($s & 127 ? 128 + ($s & 127) : $s >> 8)' "$@"
}
kod_hash() {  # содержимое кода в рабочей копии, без .claude/, *.md (журнал и заметки меняются каждый ответ), __pycache__/ и *.pyc (пункт приёмки пересобирает их)
    # NI: 41 тыс. файлов — 10–25 с на вызов, 3–4 вызова на Stop. Поэтому хэши неизменённых файлов берём из индекса
    # (ls-files -s), а содержимое читаем только у путей из git status (изменённые, новые, не игнорируемые); удалённые
    # в рабочей копии в список не входят. git add без правки хэш не меняет: считается содержимое, а не состояние индекса.
    # Нечитаемый файл и перевод строки в имени обрывают hash-object --stdin-paths — все пути после него выпали бы из хэша
    # (ложная зелёная приёмка из кэша): такие пути идут как «s:размер:время изменения»; не сошлось число хэшей — так же все.
    git status --porcelain -z -uall 2> /dev/null | PF=$(git rev-parse --show-prefix 2> /dev/null) TL=$(git rev-parse --show-toplevel 2> /dev/null) T="${TMPDIR:-/tmp}/kanon-spisok.$$" perl -MTime::HiRes -e '
        my ($pf, $t) = ($ENV{PF}, $ENV{T}); my (%ch, %h, %pu); my $r = 0;
        for (split /\0/, do {local $/; <STDIN> // ""}) {
            if ($r) {$r = 0; next}  # вторая запись переименования — старый путь, его в рабочей копии нет
            my ($x, $p) = /^(..) (.*)$/s or next; $r = 1 if $x =~ /[RC]/;
            next if $x eq "!!" || index($p, $pf) != 0; $p = substr($p, length $pf);
            next if $p =~ m{^\.claude/} || $p =~ /\.md$/ || $p =~ m{(^|/)__pycache__/} || $p =~ /\.pyc$/;
            $ch{$p} = 1; $pu{$p} = "$pf$p" if -f $p;  # hash-object читает пути от корня репозитория, а не от cwd
        }
        my $st = sub {my @a = Time::HiRes::stat($_[0]); "s:$a[7]:$a[9]"};
        for (keys %pu) {if ($_ =~ /\n/ || !-r $_) {$h{$_} = $st->($_); delete $pu{$_}}}
        if (%pu) {
            my @ex = sort keys %pu;
            open my $o, ">", $t or exit 1; print $o map {"$pu{$_}\n"} @ex; close $o;
            my @s = `git -C "$ENV{TL}" hash-object --stdin-paths < "$t" 2> /dev/null`; chomp @s; unlink $t;
            if (@s == @ex) {@h{@ex} = @s} else {$h{$_} = $st->($_) for @ex}
        }
        if (open my $i, "-|", "git", "ls-files", "-s", "-z") {
            local $/ = "\0";
            while (<$i>) {
                chomp; my ($m, $o, $p) = /^(\d+) (\w+) \d\t(.*)$/s or next;
                next if $m eq "160000" || $ch{$p} || $p =~ m{^\.claude/} || $p =~ /\.md$/ || $p =~ m{(^|/)__pycache__/} || $p =~ /\.pyc$/;
                $h{$p} = $o;
            }
        }
        print "$h{$_} $_\n" for sort keys %h' | git hash-object --stdin
    rm -f "${TMPDIR:-/tmp}/kanon-spisok.$$"
}
dobavit() {  # git add -A без файлов больше 50 МБ (add пишет их в .git до любой проверки), секретов и правок соседней сессии; снятое — в вывод
    tyazh=$(git ls-files -o --exclude-standard | perl -nle 'print if -f && -s _ > 52428800')
    set -- .
    ch=; [ -z "$(sosedi)" ] || ch=$(gryaz | chuzhie)  # правки соседней сессии закоммитит она сама
    while IFS= read -r f; do [ -z "$f" ] || set -- "$@" ":(exclude,literal)$f"; done <<SPISOK
$tyazh
$ch
SPISOK
    git add -A -- "$@"
    # Правку соседа, оставшуюся в общем индексе с его неудачного коммита, — с индекса: иначе она уходила в чужой коммит
    # старым содержимым, а проверка шла по новому (разбор 27.11: красный файл соседа в истории при зелёной проверке)
    printf '%s\n' "$ch" | while IFS= read -r f; do [ -z "$f" ] || git reset -q -- "$f" 2> /dev/null; done
    S=$(dirname "$0")/sekrety.sh; [ -f "$S" ] || S=.claude/kanon/sekrety.sh
    { printf '%s\n' "$tyazh"; sh "$S" --imena 2> /dev/null; } | grep -v '^$' | sort -u |
        while IFS= read -r f; do git reset -q -- "$f" 2> /dev/null; printf '%s\n' "$f"; done
}
# Граница файлов владельца: всё в истории по этот коммит включительно — его (net — до канона истории не было).
# В kanon.json ("granica") её пишет установщик; у проектов до v8.8.1 — последний «старт:», иначе первый «шаг:»: v8.7 клал
# в него всю папку владельца, и защита удаления считала 40 тыс. файлов сайта файлами агента (живой случай, NI).
granica() {
    g=$(chitat granica); [ -z "$g" ] || { printf '%s' "$g"; return; }
    g=$(git log --format='%H %s' 2> /dev/null | awk '$2 == "старт:" {print $1; f = 1; exit} $2 == "шаг:" {s = $1} END {if (!f) print s}')
    [ -n "$g" ] || g=$(git rev-parse -q --verify HEAD 2> /dev/null) || g=net
    printf '%s' "${g:-net}"
}
svoj() {  # файл агента — впервые добавлен коммитом «шаг:» после границы: такие удалять можно
    c=$(git log --diff-filter=A --format='%H %s' -- "$1" 2> /dev/null | tail -n 1)
    case ${c#* } in 'шаг:'*) ;; *) return 1 ;; esac
    g=$(granica); [ "$g" = net ] && return 0
    git merge-base --is-ancestor "${c%% *}" "$g" 2> /dev/null; [ $? = 1 ]  # не предок границы; ошибка — бережём
}
# Параллельные сессии в одном проекте (NI: в 60 из 140 десятиминуток работы — две и больше). git status — без -uall:
# с ним 290 мс на команду в NI против 60; новая неотслеживаемая папка — одной строкой «папка/», сверка — по началу пути. Метки поручения у каждой
# свои: .git/kanon-s/<сессия>/ — start, vozvraty, zadacha, idet (сессия посреди ответа), fajly (что она правила).
# Коммит одной не берёт незакоммиченное другой, откат его не стирает, возврат не воскрешает удалённое ею.
# Без session_id во входе (самопроверка, ручной запуск) — общие метки .git/kanon-*, как до v8.8.1.
sost() {  # путь метки: sost start
    g=${GD:-$(git rev-parse --git-dir 2> /dev/null)}; [ -n "$g" ] || return 1
    if [ -n "${KANON_SID:-}" ]; then mkdir -p "$g/kanon-s/$KANON_SID"; printf '%s/kanon-s/%s/%s' "$g" "$KANON_SID" "$1"
    else printf '%s/kanon-%s' "$g" "$1"; fi
}
sosedi() {  # папки меток других сессий посреди ответа (idet моложе часа: зависшая не держит вечно)
    g=${GD:-$(git rev-parse --git-dir 2> /dev/null)}; [ -d "$g/kanon-s" ] || return 0
    for d in "$g"/kanon-s/*; do
        [ -f "$d/idet" ] && [ "${d##*/}" != "${KANON_SID:-}" ] && [ -n "$(find "$d/idet" -mmin -60 2> /dev/null)" ] && printf '%s\n' "$d"
    done
}
gryaz() {  # незакоммиченные пути: «код<TAB>путь», код D — удалён; переименование — оба пути; новая папка — «папка/»
    git status --porcelain -z 2> /dev/null | perl -0ne 'chomp; if ($v) {print "D\t$_\n"; $v = 0; next}
        my ($x, $p) = /^(..) (.*)$/s or next; $v = 1 if $x =~ /^[RC]/; print(($x =~ /D/ ? "D" : "M") . "\t$p\n")'
}
chuzhie() {  # из «код<TAB>путь» на входе — пути, которые правят соседние сессии, а эта нет
    s=$(sosedi); [ -n "$s" ] || { cat > /dev/null; return 0; }
    MOI=$( [ -n "${KANON_SID:-}" ] && sost fajly) perl -e 'my %s; for my $f (@ARGV) {open my $h, "<", $f or next; chomp, $s{$_} = 1 while <$h>}
        my %m; if ($ENV{MOI} && open my $h, "<", $ENV{MOI}) {chomp, $m{$_} = 1 while <$h>}
        sub est {my ($h, $p) = @_; return 1 if $h->{$p}; return 0 unless $p =~ m{/$}; index($_, $p) == 0 && return 1 for keys %$h; 0}
        while (<STDIN>) {chomp; s/^.\t//; print "$_\n" if est(\%s, $_) && !est(\%m, $_)}' $(printf '%s\n' "$s" | sed 's|$|/fajly|')
}
zhivu() { [ -z "${KANON_SID:-}" ] || touch "$(sost idet)"; }  # сессия в работе — метка свежая
