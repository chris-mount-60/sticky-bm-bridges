# Additions to the public READMEs for the companion note (drafts)

## README.md, in the file list
- `paper/<note file name>.pdf` the companion note: bridges given the positions alone, two-sided sticky Brownian
  motion and constant drift.
- `code/sticky_note.py` the samplers of the note, Algorithms 4 to 6. It imports `code/sticky_bridge.py`.
- `numerics/check_note.py` the numerical check of the note (its Table 1).

## code/README.md
`sticky_note.py` holds the samplers of the companion note and builds on `sticky_bridge.py`.

- `local_time_given_positions` is Algorithm 4, the local time at the end given the positions alone, and
  `bridge_given_positions` returns the completed skeleton of that bridge for `Skeleton.query`.
- `local_time_given_positions_drift` draws the same local time under a constant drift (Proposition 4.2).
- `forward_drift` is Algorithm 6, the forward step with drift.
- `forward_two_sided` is the forward step of two-sided sticky Brownian motion, and `SignedSkeleton` its skeleton;
  `SignedSkeleton.query` is Algorithm 5.

## numerics/README.md
`check_note.py` makes Table 1 of the companion note, one chi-square test for each of nine cases. It imports the
samplers from `../code/` and writes `check_note_output.txt`. It needs no LaTeX and takes about 35 seconds. With
numpy 2.5 and scipy 1.18 it reproduces the p-values of the table.
