#!/bin/bash
# Build transfer/revision_shoulder_check.tar.gz: the omar_pfem code (without the verification_agent package and its data)
# and the shoulder-check job script. Run from the repository root.
set -e
cd Practical_Examples
{
  echo revision_shoulder_check_job.sh
  find omar_pfem -name "*.py" -not -path "*/verification_agent/*" -not -path "*/__pycache__/*" | sort
} | sed 's#^#Practical_Examples/#' > /tmp/revision_sc_list.txt
cd ..
tar czf transfer/revision_shoulder_check.tar.gz --owner=0 --group=0 --mtime='2026-12-05 00:00Z' -T /tmp/revision_sc_list.txt
md5sum transfer/revision_shoulder_check.tar.gz
ls -la transfer/revision_shoulder_check.tar.gz
