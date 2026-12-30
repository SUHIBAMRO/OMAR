#!/bin/bash
# Builds transfer/ls_pilot.tar.gz (round LS pilot, 30 Dec 2026) from the repository: the four new pilot files, the job
# script, go.sh, the pyamg wheel (the cluster has no internet), the expected md5 of every cluster file the pilot uses
# (DEPS.md5), and ls_setup.sh (check = read-only, install = copy + pip + CPU precheck). Usage:
#   bash transfer/build_ls_pilot_bundle.sh <pyamg wheel>
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
W=${1:?pyamg wheel (pyamg-5.4.1-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl)}
T=$(mktemp -d)
B=$T/ls_pilot
P=$R/Practical_Examples
NEW="omar_pfem/verification_agent/round_ls.py omar_pfem/verification_agent/ls_solver.py omar_pfem/verification_agent/ls_compare.py omar_pfem/verification_agent/ls_pilot_preregistration.json ls_job.sh"
DEPS="omar_pfem/__init__.py omar_pfem/verification_agent/__init__.py omar_pfem/verification_agent/crack.py omar_pfem/verification_agent/fem_fast3d.py omar_pfem/verification_agent/general3d.py omar_pfem/verification_agent/geometry2d.py omar_pfem/verification_agent/geometry3d.py omar_pfem/verification_agent/geometry3d_nh.py omar_pfem/verification_agent/lshape.py omar_pfem/verification_agent/no_zoo3d.py omar_pfem/verification_agent/pipeline2d.py omar_pfem/verification_agent/remedy_preregister.py omar_pfem/verification_agent/cudss_newton.py omar_pfem/verification_agent/general3d_preregistration.json"
mkdir -p $B/files $B/wheels
for f in $NEW; do mkdir -p $B/files/$(dirname $f); cp $P/$f $B/files/$f; done
cp $R/transfer/go.sh $B/go.sh
cp $W $B/wheels/
(cd $P && for f in $DEPS; do echo "$(md5sum < $f | cut -c1-32) $f"; done) > $B/DEPS.md5
OLD_GO=$(git -C $R show 626ae2ab:transfer/go.sh | md5sum | cut -c1-32)       # go.sh as on the cluster before LS
NEW_GO=$(md5sum < $R/transfer/go.sh | cut -c1-32)
sed -e "s/@OLD_GO@/$OLD_GO/" -e "s/@NEW_GO@/$NEW_GO/" -e "s#@NEW@#$NEW#" $R/transfer/ls_setup.sh.in > $B/ls_setup.sh
(cd $B && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS)
tar czf $R/transfer/ls_pilot.tar.gz -C $T ls_pilot
rm -rf $T
md5sum $R/transfer/ls_pilot.tar.gz
ls -la $R/transfer/ls_pilot.tar.gz
echo "ls_job.sh md5: $(md5sum < $P/ls_job.sh | cut -c1-32)"
