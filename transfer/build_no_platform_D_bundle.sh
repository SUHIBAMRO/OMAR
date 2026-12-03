#!/bin/bash
# Build transfer/no_platform_D_gpu.tar.gz: package code, Transolver model, the data of platform
# classes B and C and the job script. Run from the repository root.
set -e
cd Practical_Examples
{
  echo no_platform_D_gpu_job.sh
  echo omar_pfem/__init__.py
  git ls-files omar_pfem/model | grep "\.py$"
  ls omar_pfem/verification_agent/*.py
  echo omar_pfem/verification_agent/no_platform_D_preregistration.json
  echo omar_pfem/verification_agent/element_study_score_retimed_posthoc.json
  echo omar_pfem/verification_agent/cluster_jobs/kinn_fem_result.json
  for c in D_nh_two_holes; do
    for f in manifest.json pilot.json train.npz test.npz; do echo omar_pfem/verification_agent/no_runs/$c/$f; done
  done
} | sort -u | sed 's#^#Practical_Examples/#' > /tmp/no_d_bundle_list.txt
cd ..
tar czf transfer/no_platform_D_gpu.tar.gz --owner=0 --group=0 --mtime='2026-12-03 00:00Z' -T /tmp/no_d_bundle_list.txt
md5sum transfer/no_platform_D_gpu.tar.gz
ls -la transfer/no_platform_D_gpu.tar.gz
