#!/bin/bash
# Builds transfer/lsd.tar.gz (round LSD, LS phase 2, 31 Dec 2026) from the repository: the new files (round_lsd.py,
# lsd_preregistration.json, lsd_job.sh, lsds_job.sh), go.sh (with "lsd"), the expected md5 of every cluster file LSD
# uses (DEPS.md5: the pilot's code as installed by LS fix 1), the repository md5 of five more imported files (INFO.md5:
# shown as SAME/DIFFERENT for information only; the precheck compares the functions LSD uses from them) and
# lsd_setup.sh (check = read-only, install = copy + precheck). No wheel: pyamg 5.4.1 was installed by the pilot.
# Usage: bash transfer/build_lsd_bundle.sh
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d)
B=$T/lsd
P=$R/Practical_Examples
NEW="omar_pfem/verification_agent/round_lsd.py omar_pfem/verification_agent/lsd_preregistration.json lsd_job.sh lsds_job.sh"
DEPS="omar_pfem/__init__.py omar_pfem/verification_agent/__init__.py omar_pfem/verification_agent/crack.py omar_pfem/verification_agent/fem_fast3d.py omar_pfem/verification_agent/general3d.py omar_pfem/verification_agent/geometry2d.py omar_pfem/verification_agent/geometry3d.py omar_pfem/verification_agent/geometry3d_nh.py omar_pfem/verification_agent/lshape.py omar_pfem/verification_agent/no_zoo3d.py omar_pfem/verification_agent/pipeline2d.py omar_pfem/verification_agent/remedy_preregister.py omar_pfem/verification_agent/cudss_newton.py omar_pfem/verification_agent/general3d_preregistration.json omar_pfem/verification_agent/round_ls.py omar_pfem/verification_agent/ls_solver.py omar_pfem/verification_agent/ls_compare.py omar_pfem/verification_agent/ls_pilot_preregistration.json"
INFO="omar_pfem/verification_agent/no_zoo.py omar_pfem/verification_agent/corners_ext.py omar_pfem/verification_agent/generic2d.py omar_pfem/verification_agent/remedy.py omar_pfem/verification_agent/singularity.py"
mkdir -p $B/files
for f in $NEW; do mkdir -p $B/files/$(dirname $f); cp $P/$f $B/files/$f; done
cp $R/transfer/go.sh $B/go.sh
(cd $P && for f in $DEPS; do echo "$(md5sum < $f | cut -c1-32) $f"; done) > $B/DEPS.md5
(cd $P && for f in $INFO; do echo "$(md5sum < $f | cut -c1-32) $f"; done) > $B/INFO.md5
OLD_GO=$(git -C $R show a1da0e47:transfer/go.sh | md5sum | cut -c1-32)       # go.sh as installed by the LS pilot
NEW_GO=$(md5sum < $R/transfer/go.sh | cut -c1-32)
sed -e "s/@OLD_GO@/$OLD_GO/" -e "s/@NEW_GO@/$NEW_GO/" -e "s#@NEW@#$NEW#" $R/transfer/lsd_setup.sh.in > $B/lsd_setup.sh
(cd $B && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS)
tar czf $R/transfer/lsd.tar.gz -C $T lsd
rm -rf $T
md5sum $R/transfer/lsd.tar.gz
ls -la $R/transfer/lsd.tar.gz
for f in $NEW; do echo "$(md5sum < $P/$f | cut -c1-8) $f"; done
echo "go.sh $(md5sum < $R/transfer/go.sh | cut -c1-8)"
