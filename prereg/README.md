# Pre-registration commitments

`PLAN2.sha256` is the SHA-256 of the phase-2 pre-registration (`PLAN2.md`), committed before any phase-2
experiment was run. The plan describes benchmarks that are private to their owner, so the file itself is held
back until the owner agrees to its publication; the hash fixes its content and date in the meantime. Anyone
given the file can check it with `sha256sum PLAN2.md`.

`PLAN2_AMENDMENTS.sha256` does the same for the list of amendments to that plan. It is committed again each
time an amendment is added, before the runs the amendment affects, so the history of this file dates each one.
