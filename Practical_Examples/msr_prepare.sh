#!/bin/bash
# Round MS-R (22 Dec 2026, post hoc): moves every file of the first runs of rounds MS and MS3 aside (nothing is
# deleted), so that the corrected rerun starts from empty manifests. Run once, before the msdataR/ms3dataR jobs.
set -e
cd ~/OMAR_z/Practical_Examples/omar_pfem/verification_agent
R=run1_ms_22dec
if [ -e "$R" ]; then echo "$R exists already: nothing moved"; exit 1; fi
mkdir -p $R
mv ms_runs $R/ms_runs                       # 22 first-run classes + the partial output of the killed msfix
mv ms_runs_firstrun $R/ms_runs_10_firstrun  # first run of the 10 classes hit by the mapping error
mv no_runs_firstrun $R/no_runs_10_firstrun
for d in no_runs/MS_*; do c=$(basename $d); mkdir -p $R/no_runs/$c; mv $d/*.npz $R/no_runs/$c/ 2>/dev/null || true; done
mv ms3_runs $R/ms3_runs
for d in no_runs3d/MS3_*; do c=$(basename $d); mkdir -p $R/no_runs3d/$c; mv $d/*.npz $R/no_runs3d/$c/ 2>/dev/null || true; done
echo "first runs moved to $R:"; ls $R
