#!/bin/bash
# Build transfer/revision_2026_12.tar.gz: the omar_pfem code (without the verification_agent package and its data)
# and the three revision job scripts. Run from the repository root.
set -e
cd Practical_Examples
{
  echo revision_b3_gpu_job.sh
  echo revision_ab_ps_B1_job.sh
  echo revision_ab_ps_B2_job.sh
  find omar_pfem -name "*.py" -not -path "*/verification_agent/*" -not -path "*/__pycache__/*" | sort
} | sed 's#^#Practical_Examples/#' > /tmp/revision_bundle_list.txt
cd ..
tar czf transfer/revision_2026_12.tar.gz --owner=0 --group=0 --mtime='2026-12-05 00:00Z' -T /tmp/revision_bundle_list.txt
md5sum transfer/revision_2026_12.tar.gz
ls -la transfer/revision_2026_12.tar.gz
