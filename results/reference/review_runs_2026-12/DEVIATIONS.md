# Deviations from REGISTRATION.md

Every departure from the registration, in the order it happened. Times are in UTC.

1. **2026-12-25 21:10, first start of runs B and C.** It stopped after ten seconds, because the processes
   needed more open files than the 1,024 that the server allows. No prediction was made. The second start
   at 21:11 raised the limit to 65,536 in the shell that calls `scripts/run.sh`. The code is unchanged.
2. **2026-12-25 21:12, first start of run F.** It stopped after one minute inside its gate. Each tensor
   that a worker returned took a memory map of its own, and their number passed the limit of the kernel.
   No score was computed. `scripts/step_size.py` was then changed in one place: a worker returns its
   episodes as bytes, and the main process reads them back. Seeds, configurations, gates and scores are
   unchanged. The second start at 21:16 passed the gate, which compares all 9,999 rebuilt episodes with the
   released files and finds a largest difference of zero. `code_manifest.sha256` keeps the digests of the
   registering commit. The digest of the file that ran is
   `4eea31783d7ee151bb31889e68251433ad6b312551e88ab4a175d9bc07c9bb40`. The change was not committed when
   the run started, so `code_commit` in `step_size.json` still names the registering commit.
3. **2026-12-25 21:33, after the runs.** `scripts/exploratory.py` and `exploratory.json` were added. They read
   the stored predictions and score nothing that the registration names.
