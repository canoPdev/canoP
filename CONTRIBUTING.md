# Contributing to canoP

The reference repository is <https://github.com/canoPdev/canoP>: issues, pull requests, CI and
releases are there.

## Branches

- `main` always builds and passes its tests. It is protected: no direct push, no force-push; every
  change comes through a pull request whose CI is green.
- Work on a short branch from `main`, one topic per branch: `feature/<topic>`, `fix/<topic>`,
  `docs/<topic>`. Bring it up to date with `main` when needed and delete it once merged. A branch
  that lives for weeks is expensive to merge: split the work instead.
- `release/X.Y` branches exist only to fix an older release (see below).

## Pull requests

- One topic per pull request, small enough to be read. Its description says what changes, why, and
  how it was tested.
- The CI (GitHub Actions: OpenMP build, unit, regression and physics tests) must pass. Run the tests
  locally first: see `docs/developer-guide/tests.md`.
- Install the pre-commit hooks once per clone: `pre-commit install`. They check formatting
  (clang-format, cmake-format), pylint, typos, licenses (REUSE) and secrets.
- A user-visible change adds a line to the `Unreleased` section of `CHANGELOG.md`: new parameters or
  options of the input file, changes of the interface of the physics or of the outputs, canoP studio,
  build. Say when a change breaks existing input files or models.
- Update the documentation (`docs/`) in the same pull request as the code.

## Commits

- A summary line `<area>: <what>` (`physics: ...`, `studio: ...`, `docs: ...`, `build: ...`), then
  if useful a body that explains why.
- Commit under your own name. Credit the other authors of a change with `Co-authored-by:` lines.
- Do not commit local input files, outputs or build directories. Update the `external/kalypsso-core`
  submodule pointer only on purpose, in its own commit.

## Versions

canoP follows [semantic versioning](https://semver.org): `MAJOR.MINOR.PATCH`, tags `vX.Y.Z`. Its
interface is the input file (sections, parameters, options), the interface of the physics
(`physics/`: layout, `params(dim)`, the functions canoP calls) and the format of the outputs.

- While the version is `0.x`, a new feature or a change that breaks the interface raises MINOR, a
  fix raises PATCH.
- From `1.0.0`, a change that breaks the interface raises MAJOR.

## Releases

1. On `main` with a green CI, a pull request `Release X.Y.Z` sets `CANOP_VERSION` in
   `CMakeLists.txt`, `version` and `date-released` in `CITATION.cff`, and turns the `Unreleased`
   section of `CHANGELOG.md` into `X.Y.Z`.
2. Once it is merged, an annotated tag `vX.Y.Z` on that commit, pushed to GitHub.
3. A GitHub release from the tag, with the section of `CHANGELOG.md` as notes.

Release tags `v*` are protected: never move or delete them. To fix an older release without
releasing `main`, create `release/X.Y` from its tag, merge the fix there through a pull request, tag
`vX.Y.(Z+1)`, and bring the fix to `main` too.

## AI agents

Coding agents follow `AGENTS.md`: same branches and pull requests, no push to `main`.
