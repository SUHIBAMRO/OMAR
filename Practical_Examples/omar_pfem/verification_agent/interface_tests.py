"""All tests of the agent interfaces in one command (WORK_QUEUE S8), one PASS/FAIL line each:

    cd Practical_Examples && python -m omar_pfem.verification_agent.interface_tests

  * dashboard_data   regenerates the dashboard's CSV files from the paper and the stored results; PASS if it exits 0
                     and every CSV is byte-identical to the file in the working tree before the run (with a clean tree:
                     the committed data still follow the paper) and no new CSV appeared. A changed CSV is put back as it
                     was and named; a new CSV file is named and left in place.
  * test_core.js     agent_core.js against the stored round NB decisions (node).
  * test_chat.js     the "In words" chat mode in Chromium with a stand-in for Claude.
  * test_states.js   load failures, slow network, busy chat, New conversation, keyboard, narrow screen (Chromium).

The browser tests need agent_app served on port 8765. If nothing listens there, a server for agent_app is started and
stopped at the end; if something else listens there (not this agent_app), the browser tests are not run and the run
fails with that reason (a server for an older copy of the page counts as something else). Exit status 1 if any test fails.
"""
import glob
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(HERE, "agent_app")
PORT = 8765
NODE_TESTS = ["test_core.js", "test_chat.js", "test_states.js"]
TIMEOUT = 900                                                # seconds per node test
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")             # colour codes in Playwright's messages


def _last(out, n=3):
    lines = [x for x in out.strip().splitlines() if x.strip()]
    return " | ".join(lines[-n:])


def dashboard_data():
    csvs = sorted(glob.glob(os.path.join(HERE, "dashboard", "*.csv")))
    before = {p: open(p, "rb").read() for p in csvs}
    r = subprocess.run([sys.executable, "-m", "omar_pfem.verification_agent.dashboard_data"], cwd=os.path.dirname(os.path.dirname(HERE)),
                       capture_output=True, text=True)
    changed = [os.path.basename(p) for p in csvs if not os.path.exists(p) or open(p, "rb").read() != before[p]]
    for p in csvs:                                           # never leave the tree changed
        if os.path.basename(p) in changed:
            with open(p, "wb") as f:
                f.write(before[p])
    new = sorted(set(glob.glob(os.path.join(HERE, "dashboard", "*.csv"))) - set(csvs))
    if r.returncode != 0:
        return False, "exit %d: %s" % (r.returncode, _last(r.stdout + r.stderr))
    if changed or new:
        return False, "CSV differs from the committed one: %s (restored)%s" % (
            ", ".join(changed) or "-", "; new files: " + ", ".join(os.path.basename(p) for p in new) if new else "")
    return True, "%d CSV files regenerated, all byte-identical" % len(csvs)


def _serving_app():
    """True if PORT serves this agent_app (its agent_core.js and index.html, byte for byte), False if nothing listens,
    None if something else does (another copy of the page, another folder, another program)."""
    for name in ("agent_core.js", "index.html"):
        try:
            with urllib.request.urlopen("http://localhost:%d/%s" % (PORT, name), timeout=3) as r:
                body = r.read()
        except urllib.error.HTTPError:
            return None
        except (urllib.error.URLError, OSError):
            return False
        with open(os.path.join(APP, name), "rb") as f:
            if body != f.read():
                return None
    return True


def _node(t):
    """Run one node test: (passed, message). No node, a timeout or a syntax error give a FAIL message, not a traceback."""
    try:
        r = subprocess.run(["node", t], cwd=APP, capture_output=True, text=True, timeout=TIMEOUT)
    except FileNotFoundError:
        return False, "node not found (Node.js must be on the PATH)"
    except subprocess.TimeoutExpired:
        return False, "did not finish within %d s (stopped)" % TIMEOUT
    out = ANSI.sub("", r.stdout + r.stderr)
    if r.returncode == 0:
        return True, _last(out, 1)
    msg = _last(out, 4)
    syn = [x.strip() for x in out.splitlines() if x.strip().startswith("SyntaxError")]
    if syn and syn[0] not in msg:                            # node puts the stack and its version after it
        loc = [os.path.basename(x.strip()) for x in out.splitlines() if re.search(r"\.js:\d+$", x.strip())]
        msg = syn[0] + (" at " + loc[0] if loc else "") + " | " + msg
    return False, msg


def main():
    results, server = [], None
    ok, msg = dashboard_data()
    results.append(("dashboard_data", ok, msg))
    state = _serving_app()
    if state is False:
        server = subprocess.Popen([sys.executable, "-m", "http.server", str(PORT)], cwd=APP,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            time.sleep(0.1)
            state = _serving_app()
            if state:
                break
    try:
        for t in NODE_TESTS:
            if t != "test_core.js" and not state:
                results.append((t, False, "port %d does not serve this agent_app; browser test not run" % PORT))
                continue
            results.append((t,) + _node(t))
    finally:
        if server:
            server.terminate()
            server.wait(timeout=10)
    for name, ok, msg in results:
        print("%s  %-15s %s" % ("PASS" if ok else "FAIL", name, msg))
    bad = sum(not ok for _, ok, _ in results)
    print("interface tests: %d of %d pass" % (len(results) - bad, len(results)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
