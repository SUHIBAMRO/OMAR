#!/bin/bash
# Build transfer/no_class_A_gpu.tar.gz: the package code (tracked .py files), the Transolver model,
# the class-A data and the job script. Run from the repository root.
set -e
cd Practical_Examples
{
  echo no_class_A_gpu_job.sh
  echo omar_pfem/__init__.py
  git ls-files omar_pfem/model | grep "\.py$"
  git ls-files omar_pfem/verification_agent | grep "\.py$" | awk -F/ 'NF==3'
  # untracked new modules too (the bundle is built before the commit of the data)
  ls omar_pfem/verification_agent/no_*.py
  echo omar_pfem/verification_agent/no_assessment_preregistration.json
  echo omar_pfem/verification_agent/no_assessment_amendments.json
  echo omar_pfem/verification_agent/no_runs/class_A/pilot.json
  echo omar_pfem/verification_agent/no_runs/class_A/train.npz
  echo omar_pfem/verification_agent/no_runs/class_A/test.npz
} | sort -u | sed 's#^#Practical_Examples/#' > /tmp/no_bundle_list.txt
cd ..
tar czf transfer/no_class_A_gpu.tar.gz --owner=0 --group=0 --mtime='2026-12-02 00:00Z' -T /tmp/no_bundle_list.txt
md5sum transfer/no_class_A_gpu.tar.gz
ls -la transfer/no_class_A_gpu.tar.gz
