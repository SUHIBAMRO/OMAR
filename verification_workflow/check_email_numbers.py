"""Check that every number in an email draft occurs in the checked sources (30 Dec 2026).

The report (Claude Doc, exported as PDF; its numbers are checked by report_agent_rounds_check.py) and the paper
(main.tex; its numbers are checked by audit_numbers.py) are the sources. Each number of the email body (the text after
the "Subject:" line) must occur as a whole number token in one of them; dashes and thousands separators are compared
as written. Exit code 1 lists the numbers that do not occur.

    python verification_workflow/check_email_numbers.py <draft.txt> <report.pdf> [paper/platform_paper/main.tex]
"""
import re
import subprocess
import sys

NUM = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?:e-\d+)?(?![\w])")


def tokens(text):
    text = text.replace("\u2013", "-").replace("\u2212", "-").replace("\u00d7", "x").replace("10\u207b", "e-")
    return set(NUM.findall(text))


def main(draft, report_pdf, tex="paper/platform_paper/main.tex"):
    body = open(draft).read().split("Subject:", 1)[1]
    rep = subprocess.run(["pdftotext", "-layout", report_pdf, "-"], capture_output=True, text=True, check=True).stdout
    src = tokens(rep) | tokens(open(tex).read().replace("{,}", ",").replace("\\,", ""))
    nums = sorted(tokens(body), key=lambda s: float(s.replace(",", "")))
    missing = [n for n in nums if n not in src]
    print(f"{len(nums)} distinct numbers in the email, {len(nums) - len(missing)} found in the report or the paper")
    for n in missing:
        print("NOT FOUND:", n)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
