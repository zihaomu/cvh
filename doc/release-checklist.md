# 0.1.0 candidate checklist

The [release plan](cvh-v0.1-release-readiness-and-next-stage-plan.md) owns
the release decision. The [P8 log](cvh-v0.1-p8-correctness-and-release-plan.md)
records actual runs. This checklist is for repeating the preflight.

1. Record the candidate commit and inspect the worktree. Check `VERSION.txt`,
   CMake package version, [change log](../CHANGELOG.md), supported scope,
   [migration notes](opencv-migration.md) and [security contact](../SECURITY.md).
2. Review Linux, macOS and Windows jobs, including runtime versus compile-only
   ISA status. Check scalar, sanitizer, ODR, installation and differential logs.
3. Review internal regression reports, Auto versus upstream, forced-path
   diagnostics and hot versus streaming Pipeline data for the same source.
   Retain unstable measurements and investigate regressions before approval.
4. Run `./scripts/check_source_archive.sh` from the checkout. It packages
   committed HEAD under `build-release-archives/`, checks the embedded revision,
   validates the SHA-256, extracts the tarball outside the repository, relocates
   the installation and exercises two consumers. Check FetchContent against
   the same pushed commit using the [quick start](../README.md).
5. In a separate directory with only the archive and its companion checksum,
   run `shasum -a 256 -c cvh-*.tar.gz.sha256`. Compare the digest with the
   independently recorded value. Inspect the archive for build products.
6. Record candidate-to-release changes. Repeat affected gates for code,
   flags, dependencies or packaging changes. Only after approval, match the
   release tag to the reviewed commit and distribute the release notes,
   archive and digest. The current candidate has no release authorization.
