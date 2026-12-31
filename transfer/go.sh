#!/bin/bash
# go.sh: one command for Omar on the cluster (read-only: it never submits, kills or deletes jobs).
#   bash ~/go.sh status   -> running jobs + checks of every round (ok / FAILED / Traceback / EXCLUDED)
#   bash ~/go.sh fetch    -> packs the JSON results of every round into ~/results_latest.tar.gz and prints its md5
#   bash ~/go.sh figs     -> packs the stored 2D final-run predictions used by the paper figures into ~/figs_latest.tar.gz
#   bash ~/go.sh figs3d   -> packs the first stored test sample of each 3D body into ~/figs3d.tar.gz
#   bash ~/go.sh ls       -> round LS pilot: results, figure data (surfaces up to 8 MB), GPU logs, job logs -> ~/ls_latest.tar.gz
#   bash ~/go.sh lsd      -> round LSD data: every json, a few surfaces, spot-check maps, job logs -> ~/lsd_latest.tar.gz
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
      bjobs -w 2>&1 | awk 'NR>1 && ($3=="RUN" || $3=="PEND") {split($7, a, "["); n[$1" "a[1]" "$3]++} END {for (k in n) print k, n[k]} /No unfinished/ {print}' | sort
    else
      echo "bjobs not found in this shell: log in with ssh and run bjobs there"
    fi
    cd $P
    echo "== checks (job prefix: finished-ok / files / ^FAILED / Traceback / EXCLUDED / PRECHECK_FAILED = requeued elsewhere)"
    for p in msdataR msR ms3dataR ms3R nbdata nbgen nb v4data v4 ph vbdata vb bs knb ph2 bsa lp st gg ggh ls lsd lsds; do
      n=$(ls $p.*.out 2>/dev/null | wc -l)
      [ "$n" -eq 0 ] && continue
      pf=$(cat $p.*.out | grep -c '^PRECHECK FAILED on')
      # round LSD's own precheck stops the job (no requeue): count the job logs with a failed precheck
      case $p in lsd|lsds) pf="$(grep -l -e '^PRECHECK FAILED' -e '^STOP: precheck failed' $p.*.out | wc -l) (jobs stopped by LSD's precheck)"
        # and the job logs with a time-budget stop (resubmit the line it prints) or with skipped samples / spot checks
        pf="$pf BUDGET=$(grep -l '^BUDGET:' $p.*.out | wc -l) SKIPPED=$(grep -l -e ': SKIPPED (' -e ': NOT STARTED (' $p.*.out | wc -l)" ;; esac
      echo "$p: ok=$(grep -l 'Successfully completed' $p.*.out | wc -l) files=$n FAILED=$(cat $p.*.out | grep -c '^FAILED') Traceback=$(cat $p.*.err 2>/dev/null | grep -c Traceback) EXCLUDED=$(cat $p.*.out | grep -c EXCLUDED) PRECHECK_FAILED=$pf"
    done
    df -h ~ | tail -1 | awk '{print "== disk: " $4 " free of " $2}'
    ;;
  fetch)
    cd $V
    L=$(ls -d ms_runs ms3_runs nb_runs v4_runs ng_runs phys_runs vb_runs bs_runs ph2_runs bsa_runs lp_runs st_runs gg_runs ggh_runs ls_runs knowledge_experiment_nb.json knb_features.json 2>/dev/null)
    N=$(ls -d no_runs/X1157_generated 2>/dev/null && for k in $(seq 1157 6156); do [ -d no_runs/X${k}_generated ] && echo no_runs/X${k}_generated; done)
    tar czf ~/results_latest.tar.gz --exclude='*.npz' --exclude='pretrain.pt' $L $(echo "$N" | sort -u) 2>/dev/null
    ls -la ~/results_latest.tar.gz; md5sum ~/results_latest.tar.gz
    ;;
  ph2preds)
    # stored PH2 predictions (npz, excluded from fetch) for the admissibility repair of round AR applied to PH2
    cd $V
    F=$(ls ph2_runs/*/*_pred.npz 2>/dev/null)
    tar czf ~/ph2_preds.tar.gz $F
    echo "$(echo "$F" | grep -c npz) PH2 prediction files"
    ls -la ~/ph2_preds.tar.gz; md5sum ~/ph2_preds.tar.gz
    ;;
  figs)
    cd $V
    F=$(ls no_zoo_runs/final/*/transolver_film_l2h1_seed0_pred.npz no_zoo_runs/final/*/deeponet_l2h1_seed0_pred.npz 2>/dev/null)
    tar czf ~/figs_latest.tar.gz $F
    echo "$(echo "$F" | wc -l) 2D prediction files"
    ls -la ~/figs_latest.tar.gz; md5sum ~/figs_latest.tar.gz
    ;;
  figs3d)
    # first stored test sample of each 3D body, extracted with numpy into ~/figs3d (run files are only read)
    cd $V
    PY=""
    for c in ~/miniconda3/envs/omar/bin/python python python3 ~/miniconda3/bin/python ~/anaconda3/bin/python; do
      command -v $c >/dev/null 2>&1 && $c -c "import numpy" 2>/dev/null && { PY=$c; break; }
    done
    [ -z "$PY" ] && { echo "no python with numpy found"; exit 1; }
    echo "python: $PY"
    rm -rf ~/figs3d; mkdir -p ~/figs3d
    $PY -c "
import numpy as np, glob, os
for f in sorted(glob.glob('no_runs3d/*/test.npz')):
    z = np.load(f); c = f.split('/')[1]
    np.savez_compressed(os.path.expanduser('~/figs3d/' + c + '.npz'), nodes=z['nodes_0'], elements=z['elements_0'],
                        u=z['u_0'], params=z['params'][0], level=z['level'])
    print('3D first sample', c, len(z['nodes_0']), 'nodes')
"
    tar czf ~/figs3d.tar.gz -C ~ figs3d
    ls -la ~/figs3d.tar.gz; md5sum ~/figs3d.tar.gz
    ;;
  ls)
    # round LS pilot: every json, the figure data (display.npz, surface_<n>.npz up to 8 MB; not level_<n>.npz, the
    # full solutions), the GPU logs and the job logs (run files are only read)
    cd $V
    F=$(find ls_runs/pilot \( -name '*.json' -o -name 'display.npz' -o -name 'nvidia_smi_*.csv' -o \( -name 'surface_*.npz' -size -8M \) \) 2>/dev/null | sort)
    G=$(cd $P && ls ls.*.out ls.*.err 2>/dev/null)
    tar czf ~/ls_latest.tar.gz -C $V $F -C $P $G 2>/dev/null
    echo "$(echo "$F" | grep -c level_) level files, $(echo "$F" | grep -c surface_) surfaces, $(echo "$G" | grep -c .out) job logs"
    ls -la ~/ls_latest.tar.gz; md5sum ~/ls_latest.tar.gz
    ;;
  lsd)
    # round LSD: every json (samples, attempts, spot checks), the surfaces of test samples 0 and 1 and training sample 0
    # of every body, the spot-check error maps and the job logs; the full samples (<split>_<k>.npz) stay on the cluster
    cd $V
    F=$(find ls_runs/data ls_runs/spot \( -name '*.json' -o -name 'surface_test_000.npz' -o -name 'surface_test_001.npz' -o -name 'surface_train_000.npz' -o -path 'ls_runs/spot/*/test_*.npz' \) ! -name '*.tmp.npz' 2>/dev/null | sort)
    G=$(cd $P && ls lsd.*.out lsd.*.err lsds.*.out lsds.*.err 2>/dev/null)
    tar czf ~/lsd_latest.tar.gz -C $V $F lsd_preregistration.json -C $P $G 2>/dev/null
    echo "$(echo "$F" | grep -c 'data/[^/]*/t[a-z]*_[0-9]*\.json') sample files, $(echo "$F" | grep -c 'spot/[^/]*/test_[0-9]*\.json') spot files, $(echo "$G" | grep -c '\.out') job logs"
    ls -la ~/lsd_latest.tar.gz; md5sum ~/lsd_latest.tar.gz
    ;;
  *) echo "usage: bash ~/go.sh status | fetch | figs | figs3d | ls | lsd" ;;
esac
