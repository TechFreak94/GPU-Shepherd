# Versions, changelog and updates

Every release of GPU Shepherd gets a version number and an entry in
[CHANGELOG.md](../CHANGELOG.md), listing each change it brings, so you can see what you are
running, what is newer and what changed. This page covers what you see in the dashboard and how versions are made.

## In the dashboard

- **The version** (for example `v0.8.0`) sits next to *GPU Shepherd* at the top of every page.
  Click it for the Updates window: the running version, the newest version, when GPU Shepherd last
  checked, and what is new.
- **Check for updates** asks the server whether a newer version is out. It is in the Updates
  window and in Settings > Updates. GPU Shepherd also checks once a day by itself.
- **What's new**: when an update is available, the Updates window and the notice on the dashboard
  list the changelog entries of every version newer than yours, before you install anything.
- **Changelog** (in the Updates window and in Settings) lists every version and what changed in it.
  Your version is marked *running*, versions you can update to are marked *new*.
- **Progress**: while a check or an update runs, the Updates window shows each step as it happens
  and the last lines of the updater's output:
  1. Check for updates
  2. Keep the running version and back up the settings
  3. Download the new version
  4. Rebuild GPU Shepherd
  5. Start it and wait for the dashboard

  ![An update in progress](screenshots/update-progress.png)

  The dashboard goes away for a moment while GPU Shepherd restarts; the window keeps trying quietly
  and carries on by itself when it is back. When the update is done it says so, with a **Reload**
  button so the page uses the new version's screens. If a step fails it is marked, and if the
  updater had to go back to the previous version, that shows as an extra step.

Checking and updating from the dashboard need the small update service on the host (the guided
installer offers it, or run `sudo ./update.sh --enable-dashboard-updates` once). GPU Shepherd runs
in a container and can't update itself from inside it. Without the service, the dashboard still
shows your version and the changelog, and tells you which command to run. From a terminal,
`sudo ./update.sh` shows the same version and changes, and `--check` only looks. The same service setup
also installs the ones for the experimental [tensor unlock](advanced.md#tensor-unlock) and
[community NVIDIA driver](advanced.md#community-nvidia-driver), and each update brings in their latest versions.

## System updates and the NVIDIA driver

The server's own packages need updates too, and one of them is risky for a GPU machine: when an update
replaces the NVIDIA libraries while the old kernel module is still loaded, driver and libraries no longer
match and every GPU app fails to start until the server restarts. So:

- **Automatic updates leave the driver alone.** On Debian and Ubuntu, `update.sh` tells
  unattended-upgrades to skip the NVIDIA driver (and, where Ubuntu's ready-built driver modules are used,
  kernels, which bring a new module with them). It writes `/etc/apt/apt.conf.d/51gpu-shepherd-nvidia`
  once (every update.sh run checks, and adds the kernel rule if those modules are installed later), and only
  on a machine whose NVIDIA driver came from apt. Undo it with
  `sudo ./update.sh --driver-auto-updates allow`, or hold again with `--driver-auto-updates hold`. Other
  automatic security updates carry on.
- **The dashboard says when a restart is needed**, when the installed libraries are newer than the loaded
  module, and when held driver updates are waiting. Install them when a restart suits you (`sudo apt upgrade`,
  then restart). The same state is in `GET /api/v1/state` (`nvidia_driver`) and `gpu-shepherd status`. A container
  that fails to start because of the mismatch says so.
- **System updates** (Settings > Updates) lists the operating system's waiting updates (security fixes,
  Docker, the NVIDIA driver...), refreshes the list from the mirrors, and installs them with one button while
  showing the progress and log. *Install updates* keeps the held driver and kernel updates where they are, and
  any driver, kernel or Docker package that the server's own unattended-upgrades settings (`Package-Blacklist`) leave out;
  *Install everything* includes them, and the dashboard then offers **Restart** because the server needs one. The
  host's own service does the work (the container never gets root), so it needs
  [dashboard updates](cli.md#updating-from-the-dashboard). Only apt is supported for now; on other
  distributions the card shows the command to run. Also `gpu-shepherd system-updates` and
  [`/api/v1/os-updates`](api.md#updates). The list is refreshed from apt's cache by every `update.sh` run, the daily check too.

![System updates, with the NVIDIA driver held back](screenshots/system-updates.png)

## Private repository

If the repository you installed from is private, downloading updates needs a GitHub login. GitHub
doesn't accept account passwords for git, so use an access token instead:

1. Create a [fine-grained token](https://github.com/settings/personal-access-tokens/new): under
   *Repository access* pick only the GPU Shepherd repository, under *Permissions* give
   *Contents* read-only access, and pick an expiry date.
2. Save it in **Settings > Updates > Private repository** (your GitHub user name and the token), or on the
   server with `sudo ./update.sh --set-token <your GitHub user>`, which asks for the token without
   showing it (or reads it from standard input).

GPU Shepherd then checks for updates right away, so you see at once whether the token works. To
replace it, save a new one the same way; to remove it, use **Remove token** or
`sudo ./update.sh --clear-token`. When a token expires or is wrong, the check fails with a message
that says so.

Where it is kept: on the server, in `.git/gpu-shepherd-credentials` inside the clone, readable
only by the clone's owner and root (mode 0600), in git's own credential format. `update.sh` hands
it to git only for its own downloads (your other git settings are left alone) and never prints or
logs it. From the dashboard, the token passes through a 0600 file in `<data folder>/update/` that
the update service moves into the clone within seconds; it is never stored in the settings, shown
again, or written to a log. This only works for clones that download over HTTPS
(`https://github.com/...`); a clone set up with SSH uses your SSH key instead.

## Versions and releases

Versions look like `MAJOR.MINOR.PATCH`. The number lives in `gpushepherd/__init__.py`, and the
newest section of `CHANGELOG.md` always matches it (a test checks this).

Changes are merged into the `testing` branch first, which releases nothing; a maintainer then
promotes `testing` to `main` ([Branches](../CONTRIBUTING.md#branches)). When a pull request is
merged into `main`, the [Release workflow](../.github/workflows/release.yml)
runs [`scripts/release.py`](../scripts/release.py), which:

1. picks the next version from the pull request's labels:

   | Label | Example | Use it for |
   |---|---|---|
   | `major` | 0.12.1 → 1.0.0 | changes that work differently or need something from you after updating |
   | `minor` | 0.12.1 → 0.13.0 | a bigger milestone worth marking |
   | *(none)* or `patch` | 0.12.1 → 0.12.2 | every other change: features, improvements and fixes (the default) |
   | `no release` | | no new version (for example a typo in a comment) |

2. adds a section for it to the top of `CHANGELOG.md`. The entries are the bullet points under a
   `## Changelog` heading in the pull request's description, or its title when there is none.
   Write them for people who use GPU Shepherd: what they will notice, not how it was done.
   A promotion from `testing` without bullets of its own lists those of every pull request it
   brings, each with its own number; the [Promotion notes workflow](../.github/workflows/promotion.yml)
   fills them, and a title, into the promotion pull request as soon as it is opened.
3. commits both files to `main` as *Release X.Y.Z*, tags it `vX.Y.Z` and publishes a GitHub
   release with the same notes.
4. merges `main` back into `testing`, so `testing` carries the new version too.

So a pull request never edits the version or the changelog itself, and two open pull requests
never conflict over them. Commits pushed straight to `main` get a patch release named after the
commit. The workflow needs permission to push to `main`: if you protect the branch with a rule that
requires pull requests, the workflow's own token is refused, so save a token that may bypass the
rule as the repository secret `RELEASE_TOKEN` (see
[Maintaining a copy](maintainer-security.md#releases-and-protected-branches)). Labels that don't exist yet can be created from the pull request's
Labels menu.

## How the dashboard learns about versions

`update.sh` on the host does the checking (the container never runs git). Each time it checks or
updates, it writes `<data folder>/update/status.json` with, among other things:

| Key | Meaning |
|---|---|
| `state` | `idle`, `checking`, `updating`, `done` or `failed` |
| `step` | `check`, `backup`, `download`, `rebuild`, `start` or `recover`: what it is doing, or what failed |
| `version` | the version of the code in the clone |
| `latest_version` | the version of the newest code on the remote |
| `behind`, `commits` | how many commits are new, and their subjects |
| `credentials` | the GitHub user whose token is saved, or empty (never the token) |

It also saves the newest `CHANGELOG.md` from the remote as `<data folder>/update/changelog.md`,
which is how the dashboard can list what a version brings before it is installed. The changelog of
the running version is built into the image. A check or update that reports nothing for 30 minutes
is treated as stopped, so a crashed updater never leaves the dashboard waiting forever.
