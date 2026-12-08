#!/bin/bash
# Build transfer/revision_r47_breakeven.tar.gz: the omar_pfem code (without the verification_agent package and its data)
# and the R4.7 break-even job script. Run from the repository root.
set -e
cd Practical_Examples
{
  echo revision_r47_breakeven_job.sh
  find omar_pfem -name "*.py" -not -path "*/verification_agent/*" -not -path "*/__pycache__/*" | sort
} | sed 's#^#Practical_Examples/#' > /tmp/revision_r47_list.txt
cd ..
tar czf transfer/revision_r47_breakeven.tar.gz --owner=0 --group=0 --mtime='2026-12-05 00:00Z' -T /tmp/revision_r47_list.txt
md5sum transfer/revision_r47_breakeven.tar.gz
ls -la transfer/revision_r47_breakeven.tar.gz
