# Cluster access after 28 Dec 2026 (SSH closed): the VIS portal

The TU Ilmenau HPC closed SSH login and the data-transfer nodes on 28 Dec 2026. Jobs that are queued or running in
LSF are not affected. Access is now through the web portal `www.tu-ilmenau.de/vis`, an EnginFrame "VDI" portal on
`makalu10.rz.tu-ilmenau.de` that starts a remote desktop shown in the NICE DCV client.

Status on 28 Dec: the portal did not open on Omar's computer (about 02:00 UTC). Checks from the cloud session say
nothing about the portal: its network proxy cannot connect to makalu10 ("upstream connect error ... connection
timeout", 14:17 UTC; even http://www.tu-ilmenau.de gives the proxy's 503). Only a test from Omar's computer counts.

## Steps (from the HPC wiki pages rem_vis and rem_vis_faq)

1. Install the NICE DCV client on the laptop, once: https://www.amazondcv.com/latest.html
2. Open `https://www.tu-ilmenau.de/vis` and log in. The wiki does not name the credentials; try the HPC account
   (gole3157) and its password.
3. In the portal's "Settings", tab "NICE DCV (since 2017.0)", choose to start sessions in the DCV client
   (the wiki recommends this).
4. Click "Desktop Session". One session per user; it can run up to 12 days. "Sessions" lists it; its "x" button ends it.
5. In the desktop: Applications > System Tools > Terminal.

## Commands in that terminal (same home directory as before)

Status of all jobs and of GGH:

    cd ~/OMAR_z/Practical_Examples; bash ~/go.sh status; bjobs -w; bjobs -A -w 3735878; tail -n 6 ggh.3743403.out 2>/dev/null; tail -n 3 ggh.3743403.err 2>/dev/null

Collect results (unchanged):

    bash ~/go.sh fetch

This writes `~/results_latest.tar.gz`, as before.

## Moving files: not yet tested

- **To the cluster (bundles).** The wiki says interactive sessions reach the outside; compute and GPU nodes do not.
  If so, a bundle can be fetched directly in the terminal from the commit URL given in its guide:

      curl -fLO https://github.com/suhibamro/omar/raw/<commit>/transfer/<bundle>.tar.gz

  Check its md5 against the guide before unpacking.
- **From the cluster (results).** Two possible ways:
  - the DCV client's file-transfer button, if the HPC enabled it;
  - the portal's file browser.

  Then upload the tarball to the chat as before.

  Each guide states the md5 of every file. Compare it after each transfer.
- None of this could be tested yet because the portal was down. The guides of new rounds will give the SSH-free
  commands only after the first live check.
