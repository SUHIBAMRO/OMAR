#!/bin/bash
shopt -s extglob
# Build the bundles of rounds Z (neural operators, point 2) and K (KINN, point 1) of the 5 Dec programme:
#   transfer/round_ZK_code.tar.gz      code, job scripts, pre-registrations, KINN inputs
#   transfer/round_ZK_data_<k>.tar.gz  datasets of the eight classes (split below GitHub's file limit)
# All unpack into ~/OMAR_z. Run from the repository root.
set -e
cd Practical_Examples
{
  ls no_zoo_*_job.sh kinn_accel_job.sh fem_fast_job.sh
  echo omar_pfem/__init__.py
  git ls-files omar_pfem/model | grep "\.py$"
  ls omar_pfem/verification_agent/*.py
  ls omar_pfem/verification_agent/no_zoo_preregistration.json omar_pfem/verification_agent/kinn_accel_preregistration.json omar_pfem/verification_agent/fem_fast_preregistration.json omar_pfem/verification_agent/generated_classes.json
  ls omar_pfem/verification_agent/no_assessment_preregistration.json
  ls omar_pfem/verification_agent/autonomous_runs/OA_W4404468356/run.json omar_pfem/verification_agent/autonomous_runs/nh_plate_hole_pe/run.json
  ls omar_pfem/verification_agent/kinn_runs/reference_*.npy
  ls omar_pfem/verification_agent/no_runs/{class_A,B_nh_cook,C_nh_l_bracket,D_nh_two_holes,E_nh_square_hole,F_nh_notched_bar,G_nh_stepped_plate,H_nh_beam_hole}/{manifest,pilot}.json 2>/dev/null
} | sort -u | sed 's#^#Practical_Examples/#' > /tmp/zk_code_list.txt
ls omar_pfem/verification_agent/no_runs/{class_A,B_nh_cook,C_nh_l_bracket,D_nh_two_holes,E_nh_square_hole,F_nh_notched_bar,G_nh_stepped_plate,H_nh_beam_hole}/*.npz | sed 's#^#Practical_Examples/#' > /tmp/zk_data_all.txt
cd ..
tar czf transfer/round_ZK_code.tar.gz --owner=0 --group=0 --mtime='2026-12-16 00:00Z' -T /tmp/zk_code_list.txt
# data: greedy packing into parts of at most 90 MB (compressed npz files do not shrink further)
python3 - <<'PY'
import os
files = [l.strip() for l in open('/tmp/zk_data_all.txt')]
files.sort(key=lambda f: -os.path.getsize(f))
parts = []
for f in files:
    s = os.path.getsize(f)
    for p in parts:
        if p[0] + s <= 90e6:
            p[0] += s; p[1].append(f); break
    else:
        parts.append([s, [f]])
for k, (s, fl) in enumerate(parts, 1):
    open(f'/tmp/zk_data_{k}.txt', 'w').write('\n'.join(fl) + '\n')
    print('part', k, round(s / 1e6, 1), 'MB', len(fl), 'files')
open('/tmp/zk_nparts', 'w').write(str(len(parts)))
PY
rm -f transfer/round_ZK_data_*.tar.gz
for k in $(seq 1 $(cat /tmp/zk_nparts)); do
  tar czf transfer/round_ZK_data_$k.tar.gz --owner=0 --group=0 --mtime='2026-12-16 00:00Z' -T /tmp/zk_data_$k.txt
done
md5sum transfer/round_ZK_code.tar.gz transfer/round_ZK_data_*.tar.gz
ls -la transfer/round_ZK_*.tar.gz
