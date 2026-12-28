# Letting Claude work directly on the cluster (Remote Control from the portal desktop)

Status: ROUTE BLOCKED (tested 28 Dec 2026 21:30 UTC on makalu59): claude.ai:443 and api.anthropic.com:443 give
"Connection refused" (curl code 000); no proxy is documented in the HPC wiki (pages rem_vis, rem_vis_faq, hints,
filesystem; hints says only "You have only access from an interactive session to outside"). Node: Rocky Linux 8.10,
glibc 2.28, tmux present, /home 19 TB free. Kept for reference in case the centre opens outbound HTTPS.
Alternative now: computer use from the Claude desktop app on Omar's PC, typing into the NICE DCV native client
(browsers are read-only for computer use; a native app is full tier).

Original plan (28 Dec 2026): SSH is closed; the portal desktop (Virtual Desktop > Desktop Session,
runs in the browser on an interactive node such as makalu55) has a terminal, LSF commands and, per the HPC wiki,
outbound internet. Claude Code's Remote Control runs a Claude session ON the machine where it is started and
connects outward over HTTPS only (no inbound ports). Started in ~/OMAR_z on the interactive node, it lets a Claude
session run commands there directly (bjobs, go.sh, file reads), so Omar no longer has to paste every command.

Rules that stay: bsub / bkill / bmod / btop / rm are asked first (CLAUDE.md); Omar approves the folder request.

## Steps (all in the portal desktop terminal)

1. Connectivity check (read-only):
   curl -sS -o /dev/null -w "install %{http_code}\n" https://claude.ai/install.sh; curl -sS -o /dev/null -w "api %{http_code}\n" https://api.anthropic.com; ldd --version | head -1; grep PRETTY /etc/os-release; df -h ~ | tail -1; command -v tmux screen
   Expected: "install 200" and "api" with any 3-digit code (000 = blocked -> this route does not work).
2. Install (user level, ~/.local/bin, no root, reversible: rm -rf ~/.local/bin/claude ~/.local/share/claude):
   curl -fsSL https://claude.ai/install.sh | bash && ~/.local/bin/claude --version
3. Log in once with Omar's Claude account: cd ~/OMAR_z && ~/.local/bin/claude   then type /login and follow the prompts
   (browser inside the desktop, or open the shown URL on his own computer); then /exit.
4. Start Remote Control and leave the terminal open (the desktop session keeps running when the browser tab closes):
   cd ~/OMAR_z && ~/.local/bin/claude remote-control      (answer y to "Trust" and "Enable Remote Control")
5. Claude (cloud session) then lists the computer folders and requests ~/OMAR_z; Omar approves the request.

Limits: the desktop session lasts up to 12 days; if the remote-control process stops, restart step 4. Compute and GPU
nodes have no internet; this only runs on the interactive node, which submits and watches LSF jobs.
