#!/bin/bash
# Builds transfer/ls_fix1.tar.gz (round LS pilot, fix 1 = amendment 2): the fixed round_ls.py and the amended
# pre-registration, fix_setup.sh (check / install) and MD5SUMS. The "before" md5 values come from commit a1da0e47, the
# version installed on the cluster on 30 Dec 10:53.
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
V=omar_pfem/verification_agent
PE=$R/Practical_Examples
T=$(mktemp -d)
B=$T/ls_fix1
mkdir -p $B/files/$V
m() { md5sum < "$1" | cut -c1-32; }
mg() { git -C "$R" show "a1da0e47:Practical_Examples/$1" | md5sum | cut -c1-32; }
for f in round_ls.py ls_pilot_preregistration.json; do cp "$PE/$V/$f" "$B/files/$V/$f"; done
sed -e "s/@OLD_RLS@/$(mg $V/round_ls.py)/" -e "s/@NEW_RLS@/$(m $PE/$V/round_ls.py)/" \
    -e "s/@OLD_PRE@/$(mg $V/ls_pilot_preregistration.json)/" -e "s/@NEW_PRE@/$(m $PE/$V/ls_pilot_preregistration.json)/" \
    -e "s/@LSS@/$(mg $V/ls_solver.py)/" -e "s/@LSC@/$(mg $V/ls_compare.py)/" -e "s/@JOB@/$(mg ls_job.sh)/" \
    "$R/transfer/ls_fix1_setup.sh.in" > $B/fix_setup.sh
grep -q "@" $B/fix_setup.sh && { echo "unfilled placeholder"; exit 1; }
for f in ls_solver.py ls_compare.py; do [ "$(m $PE/$V/$f)" = "$(mg $V/$f)" ] || { echo "$f changed since a1da0e47"; exit 1; }; done
[ "$(m $PE/ls_job.sh)" = "$(mg ls_job.sh)" ] || { echo "ls_job.sh changed since a1da0e47"; exit 1; }
(cd $B && find files fix_setup.sh -type f | sort | xargs md5sum > MD5SUMS)
tar czf "$R/transfer/ls_fix1.tar.gz" -C $T ls_fix1
rm -r "$T"
md5sum "$R/transfer/ls_fix1.tar.gz"; ls -l "$R/transfer/ls_fix1.tar.gz"
