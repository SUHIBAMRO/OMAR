#!/bin/bash
# Generation of the mesh-variant data of no_meshvar.py for all classes (local, CPU).
cd "$(dirname "$0")/../../.."
for spec in "class_A 16" "B_nh_cook 32" "C_nh_l_bracket 32" "D_nh_two_holes 16" "E_nh_square_hole 32" "F_nh_notched_bar 32" "G_nh_stepped_plate 16" "H_nh_beam_hole 32"; do
  set -- $spec; c=$1; r=$2
  for job in "test $((r/2))" "test $((r*2))" "train $((r/4))" "train $((r/2))"; do
    set -- $job
    f=omar_pfem/verification_agent/no_runs/$c/$([ $1 = test ] && echo test_M$2 || echo train_L$2).npz
    [ -f $f ] && continue
    PYTHONPATH=. python3 -m omar_pfem.verification_agent.no_meshvar $1 $c $2 >> omar_pfem/verification_agent/no_qoi_logs/meshvar_$c.log 2>&1
  done
done
