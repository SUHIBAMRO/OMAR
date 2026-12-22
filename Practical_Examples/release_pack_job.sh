#!/bin/bash
# release_pack: packs the stored FE data (npz) of the verification platform into archives of at most ~40 GB
# (Zenodo allows 50 GB per record) with a SHA-256 list, for the public release (release/README.md). CPU only,
# read-only on the data. Run it only when the rounds that write data have finished. MANUAL submission:
#   bsub -J release_pack -q Batch72 -R "span[hosts=1] rusage[mem=8000]" -n 1 -W 72:00 -o release_pack.%J.out -e release_pack.%J.err < release_pack_job.sh
cd ~/OMAR_z/Practical_Examples/omar_pfem/verification_agent
OUT=~/OMAR_release
mkdir -p $OUT
# one list per group; the archives are cut at ~40 GB by split (parts can be joined with cat)
for g in hand_made generated_X0001-X1156 generated_X1157-X6156 manufactured_2D manufactured_3D; do
  case $g in
    hand_made) find no_runs -maxdepth 2 -name '*.npz' -path 'no_runs/[A-H]_*' > $OUT/$g.list; ls no_runs/class_A* -d 2>/dev/null | xargs -r -I{} find {} -name '*.npz' >> $OUT/$g.list ;;
    generated_X0001-X1156) for k in $(seq 1 1156); do printf 'no_runs/X%03d_generated\n' $k; done | xargs -r -I{} find {} -maxdepth 1 -name '*.npz' 2>/dev/null > $OUT/$g.list ;;
    generated_X1157-X6156) for k in $(seq 1157 6156); do echo "no_runs/X${k}_generated"; done | xargs -r -I{} find {} -maxdepth 1 -name '*.npz' 2>/dev/null > $OUT/$g.list ;;
    manufactured_2D) find no_runs -maxdepth 2 -name '*.npz' -path 'no_runs/MS_*' > $OUT/$g.list ;;
    manufactured_3D) find no_runs3d -name '*.npz' -path '*MS3_*' > $OUT/$g.list 2>/dev/null ;;
  esac
  echo "$g: $(wc -l < $OUT/$g.list) files"
  tar cf - -T $OUT/$g.list | split -b 40G -d - $OUT/$g.tar.part
done
cd $OUT && sha256sum *.tar.part* > SHA256SUMS && ls -la $OUT
echo "JOB release_pack DONE"
