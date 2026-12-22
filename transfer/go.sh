#!/bin/bash
# go.sh: one command for Omar on the cluster (read-only: it never submits, kills or deletes jobs).
#   bash ~/go.sh status   -> running jobs + checks of every round (ok / FAILED / Traceback / EXCLUDED)
#   bash ~/go.sh fetch    -> packs the JSON results of every round into ~/results_latest.tar.gz and prints its md5
# From the laptop (one password each):
#   ssh gole3157@cslogin.tu-ilmenau.de "bash ~/go.sh status"
#   ssh gole3157@cslogin.tu-ilmenau.de "bash ~/go.sh fetch"; scp -O gole3157@cslogin.tu-ilmenau.de:~/results_latest.tar.gz $HOME\Downloads\
# LSF commands are on PATH only in a login shell; load the profiles when run through "ssh ... bash ~/go.sh"
command -v bjobs >/dev/null 2>&1 || for f in /etc/profile ~/.bash_profile ~/.profile ~/.bashrc; do [ -f $f ] && . $f >/dev/null 2>&1; done
P=~/OMAR_z/Practical_Examples
V=$P/omar_pfem/verification_agent
case "$1" in
  status)
    echo "== bjobs ($(date '+%d.%m. %H:%M'))"
    if command -v bjobs >/dev/null 2>&1; then
      bjobs -w 2>&1 | awk 'NR>1 && ($3=="RUN" || $3=="PEND") {nm = ($3=="PEND") ? $6 : $7; split(nm, a, "["); n[$1" "a[1]" "$3]++} END {for (k in n) print k, n[k]} /No unfinished/ {print}' | sort
    else
      echo "bjobs not found in this shell: log in with ssh and run bjobs there"
    fi
    cd $P
    echo "== checks (job prefix: finished-ok / files / ^FAILED / Traceback / EXCLUDED)"
    for p in msdataR msR ms3dataR ms3R nbdata nbgen nb v4data v4; do
      n=$(ls $p.*.out 2>/dev/null | wc -l)
      [ "$n" -eq 0 ] && continue
      echo "$p: ok=$(grep -l 'Successfully completed' $p.*.out | wc -l) files=$n FAILED=$(cat $p.*.out | grep -c '^FAILED') Traceback=$(cat $p.*.err 2>/dev/null | grep -c Traceback) EXCLUDED=$(cat $p.*.out | grep -c EXCLUDED)"
    done
    df -h ~ | tail -1 | awk '{print "== disk: " $4 " free of " $2}'
    ;;
  fetch)
    cd $V
    L=$(ls -d ms_runs ms3_runs nb_runs v4_runs ng_runs 2>/dev/null)
    N=$(ls -d no_runs/X1157_generated 2>/dev/null && for k in $(seq 1157 6156); do [ -d no_runs/X${k}_generated ] && echo no_runs/X${k}_generated; done)
    tar czf ~/results_latest.tar.gz --exclude='*.npz' $L $(echo "$N" | sort -u) 2>/dev/null
    ls -la ~/results_latest.tar.gz; md5sum ~/results_latest.tar.gz
    ;;
  *) echo "usage: bash ~/go.sh status | fetch" ;;
esac
