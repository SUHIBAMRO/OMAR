#!/bin/bash
set -e
cd Practical_Examples
{
  echo element_study_gpu_job.sh
  echo omar_pfem/__init__.py
  ls omar_pfem/verification_agent/*.py
  echo omar_pfem/verification_agent/element_study_preregistration.json
  echo omar_pfem/verification_agent/element_study_gpu_preregistration.json
  for r in OA_W4404468356 nh_plate_hole_pe; do echo omar_pfem/verification_agent/autonomous_runs/$r/run.json; done
} | sort -u | sed 's#^#Practical_Examples/#' > /tmp/el_bundle_list.txt
cd ..
tar czf transfer/element_study_gpu.tar.gz --owner=0 --group=0 --mtime='2026-12-03 00:00Z' -T /tmp/el_bundle_list.txt
md5sum transfer/element_study_gpu.tar.gz; ls -la transfer/element_study_gpu.tar.gz
