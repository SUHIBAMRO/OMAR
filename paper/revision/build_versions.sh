#!/bin/bash
# Builds the two versions required for resubmission (Professor Rabczuk, 11 Dec 2026):
#   clean:       paper/revision/out/main_revised.pdf  (from paper/main_revised.tex)
#   highlighted: paper/revision/out/main_revised_changes_highlighted.pdf
#                (latexdiff of the SUBMITTED source c7ee6ac:paper/main.tex against main_revised.tex;
#                 added and changed text blue, deleted text not printed; changed tables shown as their revised version)
# Needs pdflatex, bibtex, latexdiff (texlive-publishers for elsarticle). Run from the repository root.
set -e
ROOT=$(pwd)
B=$(mktemp -d)
OUT=$ROOT/paper/revision/out
mkdir -p $OUT
export TEXINPUTS=$ROOT/paper: BIBINPUTS=$ROOT/paper:
git show c7ee6ac:paper/main.tex > $B/main_submitted.tex
python3 - "$B" "$ROOT" <<'PY'
import re, sys
B, ROOT = sys.argv[1], sys.argv[2]
# '$\sim$$10^7$' (two adjacent inline maths) is read by latexdiff as display maths; '${\sim}10^7$' typesets the same
for src, dst in ((f"{B}/main_submitted.tex", f"{B}/old_pre.tex"), (f"{ROOT}/paper/main_revised.tex", f"{B}/new_pre.tex")):
    s = re.sub(r'\$\\sim\$\$', r'${\\sim}', open(src).read())
    open(dst, "w").write(s)
PY
latexdiff --type=CFONT --math-markup=off --graphics-markup=none --exclude-textcmd="section,subsection,subsubsection" \
  --config="PICTUREENV=(?:picture|DIFnomarkup|tabular)[\w\d*@]*" $B/old_pre.tex $B/new_pre.tex > $B/diff.tex 2> $B/latexdiff.err
python3 - "$B" <<'PY'
import sys
p = sys.argv[1] + "/diff.tex"
s = open(p).read()
fix = (r"\makeatletter" "\n" r"\@ifpackageloaded{hyperref}{\pdfstringdefDisableCommands{\def\DIFadd#1{#1}\def\DIFdel#1{}"
       r"\def\DIFaddbegin{}\def\DIFaddend{}\def\DIFdelbegin{}\def\DIFdelend{}\def\DIFaddFL#1{#1}\def\DIFdelFL#1{}"
       r"\def\DIFaddbeginFL{}\def\DIFaddendFL{}\def\DIFdelbeginFL{}\def\DIFdelendFL{}}}{}" "\n" r"\makeatother" "\n")
# Readability (Omar, 13 Dec 2026): deleted text is NOT printed inside the revised sentences; added and changed
# text is shown in blue in the normal font. The deleted wording is documented in the response letter.
fix += (r"\RenewDocumentCommand{\DIFadd}{m}{{\protect\color{blue}#1}}" "\n"
        r"\RenewDocumentCommand{\DIFaddFL}{m}{{\protect\color{blue}#1}}" "\n"
        r"\RenewDocumentCommand{\DIFdel}{m}{}" "\n"
        r"\RenewDocumentCommand{\DIFdelFL}{m}{}" "\n")
i = s.index(r"\begin{document}")
open(p, "w").write(s[:i] + fix + s[i:])
PY
cp $ROOT/paper/main_revised.tex $B/clean.tex
cd $B
for f in clean diff; do
  pdflatex -interaction=batchmode $f.tex > /dev/null || true
  bibtex $f > /dev/null || true
  pdflatex -interaction=batchmode $f.tex > /dev/null || true
  pdflatex -interaction=batchmode $f.tex > /dev/null || true
  echo "$f: $(grep -c '^!' $f.log) errors, $(grep -c 'Reference.*undefined' $f.log) undefined references, $(pdfinfo $f.pdf | grep Pages)"
done
cp clean.pdf $OUT/main_revised.pdf
cp diff.pdf $OUT/main_revised_changes_highlighted.pdf
echo "written to $OUT"
