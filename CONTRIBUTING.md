# Contributing to `jointfm-inference`

Thanks for your interest in improving the JointFM inference runner. This repository is public, so
every commit, pull request, and comment is published.

## Ground rules

- The project is licensed under **Apache-2.0**. By contributing, you agree that your contribution
  is licensed under the same terms (inbound = outbound).
- Follow the project rules in [AGENTS.md](AGENTS.md), in particular what must never be committed.
- Be respectful in issues, reviews, and discussions.

## Reporting issues

- **Bugs and feature requests:** open a GitHub issue at
  [datarobot-oss/joint-inference-python](https://github.com/datarobot-oss/joint-inference-python/issues)
  with a minimal reproduction, the package version (`version` in `pyproject.toml`), and
  the Python version.
- **Security issues:** do not open a public issue. Follow [SECURITY.md](SECURITY.md).

## Local setup and checks

Prerequisites: [uv](https://docs.astral.sh/uv/), [Task](https://taskfile.dev/), and docker for the
license header hook. Ubuntu, Amazon Linux, and macOS are supported.

```sh
task setup        # create .venv, install dependencies, git hooks, ripgrep, and typos
task pre-commit   # run every check that gates a commit
```

Run `task pre-commit` and fix every reported issue before opening a pull request.

| Task | What it does |
|---|---|
| `task setup` | Create or reuse `.venv`, sync all dependency groups, install the git hooks, ripgrep, and typos |
| `task start` | Write `.env` with the DataRobot CLI, which also logs in and fills in the DataRobot endpoint and token |
| `task run -- <command>` | Run a command inside the project environment |
| `task test` | Run the unit tests |
| `task coverage` | Run the unit tests and enforce the coverage floor |
| `task test:compatibility` | Check that every released JointFM 1 checkpoint layout still loads and predicts the same; CI runs it as the Backward compatibility check |
| `task check` | Read-only static checks: typos, Ruff lint and format check, ty, OpenAPI document check |
| `task license-check` | Fail when a Python file lacks the license header (needs docker) |
| `task license-fix` | Add the license header to every Python file that lacks it (needs docker) |
| `task leak-guard` | Fail when a file in the working tree carries private material in its path or content |
| `task leak-guard:history` | Fail when any commit reachable from any ref carries private material in its message, paths, or files; pass revisions to narrow the scan (`task leak-guard:history -- origin/main..HEAD`) |
| `task secret-scan:history` | Fail when any commit reachable from any ref carries a credential, scanned by gitleaks |
| `task vuln-scan` | Fail when a package pinned in `uv.lock` has a known vulnerability, scanned by osv-scanner (needs docker) |
| `task format` | Apply the Ruff formatter |
| `task pre-commit` | Run every pre-commit hook on all files |
| `task build` | Build the source distribution and wheel into `dist/`, then install the wheel into a fresh environment, serve a test checkpoint from it, and probe every return mode; the publish workflow runs it before every upload |
| `task schema` | Regenerate the committed OpenAPI document from the code; a commit hook, so a commit that leaves it stale stops with the rewritten copy unstaged |
| `task schema:check` | Fail when the committed OpenAPI document differs from the one the code generates, writing nothing |
| `task serve` | Serve the checkpoint `.env` configures, downloading it first when `.env` names a URL |
| `task serve:tiny` | Serve an untrained tiny checkpoint on the CPU, without `.env`, from which the client captures its test fixtures |
| `task deploy:preview`, `task deploy`, `task deploy:destroy` | Preview, apply, or delete the DataRobot Workload serving the checkpoint `.env` configures |
| `task deploy:outputs`, `task deploy:probe` | Print the deployed Workload's endpoint and IDs, or probe it through DataRobot |
| `task deploy:bundles` | List the resource bundles the DataRobot cluster offers Workloads |
| `task probe` | Probe the local service, or the services named after `--` |
| `task docker:build` | Build the container image, which holds no weights |
| `task docker:run` | Run the container image on the checkpoint `.env` configures |
| `task release:dry` | Preview the next version and its CHANGELOG entries without changing any file |
| `task release` | Cut a release: bump the version, write `CHANGELOG.md`, commit, and tag |
| `task release:publish` | Push the release commit and its tag to `origin`, whose Publish to PyPI workflow then uploads the release |

Every task prints an `OK:` or `FAIL:` line. CI runs the same checks as `task pre-commit`, each as
its own job named for what it checks, plus `task build`. Only the unit tests run on both Ubuntu and
macOS; every other check gives the same answer on either platform. The ruleset requires the
`CI passed` job, which fails when any CI job fails, so adding or renaming a job needs no ruleset
change.

### Python dependency updates

Run `task deps:security -- --dry-run` from the repository root to preview
targeted security upgrades. Run `task deps:security` to update the locks and
check them again. This needs a recent uv with `uv audit` and network access.
It reports advisories without a published fix and fails if a new or fixable
advisory remains. Review the diff even on failure, since uv may have updated
a lock before the final audit.

For a routine update, run `uv lock -P PACKAGE` in the directory that owns the
lock. Both commands honor the project constraints and leave installed packages
alone. When ready, run `uv sync --locked` in that directory for the default
environment and run the relevant tests.

## Package layout

The package has three layers. The server is the same for every model generation: settings, the
HTTP contract, request validation, and the inference session. A model interpreter is the part
that changes per generation: it loads that generation's checkpoint and turns a canonical request
into a distribution. The interface sits between them, and is the only part of the package an
interpreter may import.

Imports point one way. The interface imports nothing else from the package, an interpreter imports
only the interface and itself, and the server reaches an interpreter only through the backend
registry, never by importing it. `tests/test_import_boundaries.py` enforces all three.

| Package | Layer | Contents |
|---|---|---|
| `jointfm_inference.interface` | Interface | The protocols an interpreter implements, the canonical request and sample, conditioning requests, sample bounds, the checkpoint format, the time-index contract, precision, and stage timing |
| `jointfm_inference.interpreters.jointfm_1` | Interpreter | The JointFM 1 network, its Student-t mixture head and conditioning algebra, its checkpoint loader, and the serving backend the `jointfm-1` entry point registers |
| `jointfm_inference.model.inference` | Server | Inference session, backend registry, checkpoint loading through the registry, capacity envelope |
| `jointfm_inference.model.service` | Server | HTTP service: environment configuration, checkpoint download, request validation, conditions, scoring, JSON serialization |
| `jointfm_inference.model.service.wire_schema` | Server | Every field and vocabulary of the HTTP contract, which the request parsers read and the OpenAPI document is generated from |
| `jointfm_inference.model` | Server | The command-line probe and profiler |
| `jointfm_inference.data` | Server | Request times and DataFrame conversion into canonical samples |
| `jointfm_inference.cli` | Server | The `jointfm-inference` command and its `serve`, `probe`, `profile`, and `schema` subcommands |

## Checkpoint format

A checkpoint is a plain-data mapping saved with `torch.save` and loaded with `weights_only=True`.
Its layout is versioned, and the runner reads exactly format version 1
(`jointfm_inference.interface.checkpoint`); a file of any other version, or with any entry outside the
layout, is refused before a backend is resolved:

| Entry | Holds |
| --- | --- |
| `cfg` | The network sizes; the generation's backend defines the fields |
| `model_state` | The network's state dict, every floating tensor in the dtype `weights_dtype` names |
| `runtime_metadata` | Exactly `generation`, `format_version` (`1`), and `weights_dtype` (`fp32`, `bf16`, or `fp16`; loading upcasts to float32) |
| `inference_metadata` | Exactly `time_index_support` and `data_generation`, the capacity envelope that `/healthz` reports |

`runtime_metadata.generation` names the generation that wrote the file; the session resolves that
marker to a serving backend through the `jointfm_inference.backends` entry-point group and fails
at load when no installed distribution registers it. This distribution registers `jointfm-1`.

The format version covers this mapping and the network inside it: the parameter names, shapes, and
meaning of `model_state` are part of the format, and the network loads them with `strict=True`. The
JointFM 1 network holds no parameter indexed by a column's position, so permuting a request's
columns permutes every per-column output.

### Compatibility of released exports

JointFM 1 is released, and people hold its serving exports. Every change keeps each released export
loading and predicting as it did, and keeps each documented request working. A new setting or
parameter is optional, and an export without it behaves as before.

A change that cannot keep a released export loading is a deprecation, not a refactor. It needs:

- the maintainers' approval before it merges;
- a higher `CHECKPOINT_FORMAT_VERSION`, so the exports it drops are told apart by their version;
- a refusal of the retired version, raised before any parameter is loaded, that names the file's
  version, the versions this runner reads, and what the holder does next;
- a notice in `CHANGELOG.md` at least 90 days before the release that drops support.

One layout was dropped before this policy: exports written for `v0.2.0` and earlier do not load
from `v0.3.0` on, and are refused with the strict-load error that names their parameters.

`tests/compatibility/` holds a tiny synthetic export of each released layout, written by the release
that introduced it and never regenerated, and the tests that load them. They run as the separate
**Backward compatibility** check (`task test:compatibility`), which fails when a supported export
stops loading or predicts differently, and when a layout is retired without a version bump. Its
README says how to freeze a new layout.

## Keeping the repository publishable

This repository is published, so `scripts/leak_guard.py` fails on material that must stay private:
proprietary file headers, DataRobot object IDs, internal hosts and private addresses, links to
non-public repositories, planning labels, names of unreleased model generations, the time index
mode of table requests, which this runner does not serve, and credential shapes. It runs as a pre-commit hook over the working tree, as a `commit-msg` hook over each
message, and in CI over the full history, because a published history cannot be cleaned.

Some rules cannot be published because they name what they guard. Maintainers keep those in a
git-ignored `.leak-patterns.private` at the repository root: one Python regular expression per
line, blank lines and `#` comment lines skipped. The guard reports whether it loaded the file and
runs the public rules alone when it is absent, as in CI. A dangling link fails. A passing guard
does not prove a change safe to publish.

Credentials are a separate check: the `gitleaks` pre-commit hook scans each staged change, and
`task secret-scan:history` scans every reachable commit in CI.

Known vulnerabilities are a third: `task vuln-scan` checks every package pinned in `uv.lock`
against the OSV database on each pull request, each push to `main`, and weekly, since advisories
land without a code change. [osv-scanner.toml](osv-scanner.toml) holds the waivers, each with an
expiry date, for fixes that are still too new for the `exclude-newer` cooldown in
`pyproject.toml`.

## License headers

Every Python file carries the license header that [.licenserc.yaml](.licenserc.yaml) defines; the
`insert-license` pre-commit hook adds it with
[skywalking-eyes](https://github.com/apache/skywalking-eyes), which runs as a docker image.

## Pull requests

1. Fork the repository, or branch directly if you are a maintainer.
2. Create a feature branch off `main`.
3. Make focused commits that pass `task pre-commit`.
4. Open a pull request against `main` describing what changed, why, and how you verified it.

Squash merges use the pull request title as the commit subject on `main`, so the title must be a
[Conventional Commit](https://www.conventionalcommits.org/) subject such as
`fix: Refuse a checkpoint without a generation marker`: releases read their version bump from it.

## Releases

Maintainers cut releases with `task release` and publish them with `task release:publish`; the
[Releases section of the README](README.md#releases) describes the process.

A release that changes the wire contract (a field, mode, or error code of `POST /predict` or
`GET /healthz`) is followed by a [`jointfm-client`](https://github.com/datarobot-oss/joint-client-python)
release that matches it, because the client's version is what users install to reach this
service. The client copies this release's `openapi.json`, captures its fixtures again from
`task serve:tiny`, and fails its tests while it does not know a field, mode, or error code the
document lists; its contributing guide describes the steps. Client releases after 0.16.2 keep
working with this release meanwhile, because they pass advertised values they do not know and
refuse only another `schema_version`; so within one `schema_version` a release only adds to the
contract, and a change older clients cannot follow changes `schema_version`.

## Maintainers

Stefan Hackmann (@shackmann) and Matt Nitzken (@mjnitz02), as listed in
[CODEOWNERS](.github/CODEOWNERS).
