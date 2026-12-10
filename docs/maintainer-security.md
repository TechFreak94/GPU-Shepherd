# Maintaining the repository safely

For the people who own a GPU Shepherd repository (or a fork). Contributors don't need this page;
see [CONTRIBUTING.md](../CONTRIBUTING.md). The one thing to remember: **whoever can change `main`
controls the code that every user's `update.sh` rebuilds and runs as root, and the container image
published from it.** `testing` matters almost as much: it reaches `main` with the next promotion,
and some users follow it. Installs also fetch the suggested models list from the branch they
follow every day. These settings protect both.

## Protect `main` and `testing`

Settings > Rules > Rulesets (or Branches > branch protection), one ruleset for `main` and one for
`testing` (see [Branches](../CONTRIBUTING.md#branches)):

- Require a pull request before merging; block force pushes and deletion.
- Require the **Tests** status check to pass, with the branch up to date.
- Require conversation resolution. Allow squash merges and merge commits (Settings > General >
  Pull Requests): pull requests into `testing` are squashed, promotions from `testing` to `main`
  must be merged with a merge commit so the branches keep one history. In the `testing` ruleset
  you can limit it to squash; in the `main` ruleset, allow both (urgent fixes are squashed).
  Turn on *Automatically delete head branches* (it never deletes `testing`, which is protected).
- Keep `main` as the default branch: it is what visitors see and what `install.sh` clones.
- Required approvals: with one maintainer, nobody else can approve your own pull request, so keep
  it at 0 and rely on the required checks, or add a second maintainer and require 1 approval plus
  *Require review from Code Owners* ([CODEOWNERS](../.github/CODEOWNERS)).
- Require signed commits only if every maintainer signs them; it is not needed for contributors.
- Protect tags `v*` so releases can't be moved (Rules > Tags).

## Releases and protected branches

The [Release workflow](../.github/workflows/release.yml) pushes the *Release X.Y.Z* commit and the
tag to `main` itself, then brings `testing` level with `main`. A rule that requires pull requests stops the workflow's built-in token, so
either let it through or release another way:

1. Create a GitHub App (or a fine-grained token limited to this repository with *Contents:
   read and write*), add it to the ruleset's **bypass list**, and save its token as the repository
   secret `RELEASE_TOKEN`. The workflow uses it when present. Add it to the `testing` ruleset's
   bypass list too, or the step that updates `testing` fails (the release itself still works; merge
   `main` into `testing` by hand then).
2. Merge a small change and check that its release appears (a `no release` label skips the
   release, so don't use it for this test). Test this before relying on it.

Keep `RELEASE_TOKEN` as narrow and short-lived as possible, and don't give it to workflows that run
pull request code.

The [Suggested model updates workflow](../.github/workflows/model-updates.yml) opens a pull request
into `testing` every two weeks when newer versions of the suggested models exist. With
`RELEASE_TOKEN` it also needs *Pull requests: read and write*, and the tests then run on that pull
request. Without it, turn on *Allow GitHub Actions to create and approve pull requests*
(Settings > Actions > General), and close and reopen the pull request to start the tests.

## Actions

Settings > Actions > General:

- Workflow permissions: **read** by default (the workflows ask for what they need).
- *Require approval for all outside collaborators* before workflows run on their pull requests.
- Allow only actions you trust (GitHub-owned and verified creators), pinned by Dependabot.
- Never use `pull_request_target` with a checkout of pull request code, and never echo secrets.

## Secrets and vulnerabilities

Settings > Advanced Security (Code security):

- Turn on **Private vulnerability reporting** (the way [SECURITY.md](../SECURITY.md) asks to be
  contacted), **Dependabot alerts and security updates**, **secret scanning** and **push
  protection**.
- The repository's [Dependabot config](../.github/dependabot.yml) opens weekly update pull
  requests for the Actions, Python and Docker dependencies against `testing`, so they ship with the
  next promotion. Create the labels `dependencies` and `no release` first. Minor and patch updates
  merge themselves once the checks pass; for that, turn on Settings > General > **Allow auto-merge**
  and leave *Require branches to be up to date before merging* off in the `testing` ruleset (Dependabot
  only rebases a pull request when it conflicts, so an out-of-date one would wait forever).
- Optional: CodeQL code scanning for Python.

## Packages and releases

- The container image is published to `ghcr.io/<owner>/gpu-shepherd`. Set the package's
  visibility to public when the repository is, and link it to the repository.
- Check what a release contains before you publish one by hand; the workflow's notes come from the
  `## Changelog` section of the pull request.

## Accounts

- Turn on two-factor authentication (a passkey or security key is best) for every account with
  write access, and give people the least role they need.
- Commit with a no-reply address (Settings > Emails > *Keep my email addresses private* and
  *Block command line pushes that expose my email*), so the public history carries no personal
  email address.
- Keep tokens in repository or organisation secrets, not in files.
