#!/bin/bash
# Build the bundle of job no_platform_EF_gpu in two parts (one archive exceeded GitHub's 100 MB file
# limit; the double-precision data does not compress):
#   transfer/no_platform_EF_gpu_1.tar.gz: code, Transolver model, job script, pre-registration, test data of
#     classes B, C, D (GPU FEM again with the corrected torch-fem) and the data of class E
#   transfer/no_platform_EF_gpu_2.tar.gz: the data of class F
# Both unpack into the same folder. Run from the repository root.
set -e
cd Practical_Examples
{
  echo no_platform_EF_gpu_job.sh
  echo omar_pfem/__init__.py
  git ls-files omar_pfem/model | grep "\.py$"
  ls omar_pfem/verification_agent/*.py
  echo omar_pfem/verification_agent/no_platform_EF_preregistration.json
  echo omar_pfem/verification_agent/element_study_score_retimed_posthoc.json
  echo omar_pfem/verification_agent/cluster_jobs/kinn_fem_result.json
  for c in B_nh_cook C_nh_l_bracket D_nh_two_holes; do
    for f in manifest.json pilot.json test.npz; do echo omar_pfem/verification_agent/no_runs/$c/$f; done
  done
  for f in manifest.json pilot.json train.npz test.npz; do echo omar_pfem/verification_agent/no_runs/E_nh_square_hole/$f; done
} | sort -u | sed 's#^#Practical_Examples/#' > /tmp/no_ef1_bundle_list.txt
for f in manifest.json pilot.json train.npz test.npz; do echo Practical_Examples/omar_pfem/verification_agent/no_runs/F_nh_notched_bar/$f; done > /tmp/no_ef2_bundle_list.txt
cd ..
for k in 1 2; do
  tar czf transfer/no_platform_EF_gpu_$k.tar.gz --owner=0 --group=0 --mtime='2026-12-03 00:00Z' -T /tmp/no_ef${k}_bundle_list.txt
done
md5sum transfer/no_platform_EF_gpu_1.tar.gz transfer/no_platform_EF_gpu_2.tar.gz
ls -la transfer/no_platform_EF_gpu_1.tar.gz transfer/no_platform_EF_gpu_2.tar.gz
