<p align="center"><img src="gpushepherd/static/favicon.svg" alt="GPU Shepherd logo" width="96"></p>

# GPU Shepherd

A small web dashboard that runs your self-hosted AI containers and **shares the GPUs between them
automatically**. Start ComfyUI and your model server (a Llama Swap) moves to the other GPU; stop it and the LLM
gets both. Everything is configured from the browser - no compose files to edit.

![Dashboard](docs/screenshots/dashboard.png)

> Status: **Alpha** (0.x). It works on one Docker host with NVIDIA GPUs (AMD GPUs are experimental). Expect rough edges and
> breaking changes to the config format before 1.0.

## Why

Homelab GPUs are shared by tools that each assume they own the card: image generators, LLM
servers, speech models. Generic container managers (Dockge, Portainer) can start and stop them,
but they don't know about GPUs, so you end up stopping one thing by hand to start another, or
editing `CUDA_VISIBLE_DEVICES` and restarting. GPU Shepherd treats GPUs as a shared resource:
each instance says what it needs, and starting or stopping anything re-plans who gets which GPU.

It started as a personal itch. Writing and babysitting a container setup for every service is
tedious, and it gives you no easy way to see and manage your hardware. Most homelabbers also
don't have a separate AI server for each tool, so spinning one instance up and another down has
to happen in the right order, or the GPU stays locked to the service that should have let go.
I wanted that to just work, so I built it, and I'm putting a lot of care into making it work for
you too.

The browser interface is the heart of it. If you're new to self-hosting AI, guided setup and the
App Center get you from nothing to a working chat or image app without touching a config file.
If you're an advanced user, every setting is still there (GPU assignment, RAM offload, drain
behaviour, environment variables), plus a CLI and a JSON API, so you can go as deep as you like.

## Features

- **App Center**: install a Llama Swap model server (with a chat model, a coding model, an embeddings model for
  chatting with your documents, or any mix): CUDA-Swap for NVIDIA GPUs, Vulkan-Swap and the experimental ROCm-Swap for AMD GPUs, and the experimental Omni-Swap for NVIDIA and AMD GPUs together, Ollama, vLLM, Open WebUI, LibreChat, AnythingLLM,
  Hermes Agent, OpenCode, SillyTavern, Open Notebook, Langflow (marked *Experimental*), ComfyUI, InvokeAI or
  Speaches (speech to text and text to speech, which Open WebUI can use for voice). Open WebUI
  and SillyTavern can make pictures with a ComfyUI you pick (Open WebUI edits them too). Apps that need a helper container get it too:
  LibreChat comes with its MongoDB database and Open Notebook with its SurrealDB database; they
  start and stop with the app. Each card
  shows the app's license and project page. **Logins** on an app's card lists its accounts and
  sets a new password when one is forgotten.
  **Install** asks only what it can't work out: it picks a free ID and port, mounts the right
  folders, connects chat and agent apps to your model server (or installs one alongside them) and
  decides whether a model needs system RAM. **Manual** opens every field instead, filled in with
  the same defaults, and *Any Docker image* covers apps that aren't listed.

  ![App Center](docs/screenshots/app-store.png)
- **Instances**: any Docker image - ports, folders, environment, command, autostart - edited in
  forms. One compact card per instance with Start / Stop / Restart / Open / Logs, its name (Open
  WebUI, ComfyUI...) and a tag saying what it is (*Model Server*, *Chat UI*, *Agent UI*, *Image UI*,
  *Speech Server*, *Database* and so on, or *App* for any other image), its
  state, GPUs and VRAM, CPU and RAM use, web addresses and (for model servers) the loaded model.
  **Advanced details** opens the image, folders, command and the rest. Every detail has a small ⓘ
  next to it: hover, tab to or tap it to see what the value means (GPU rule and priority, ports,
  how much of a model sits in system RAM, and so on).
- **Machine overview**: CPU, RAM and every GPU at a glance, with how much each instance uses.
  An experimental **tensor unlock** (Settings) can speed up image generation on GeForce RTX cards by
  30-55%; see [Tensor unlock](docs/advanced.md#tensor-unlock). Another experimental setting can swap in
  the community [NVIDIA driver](docs/advanced.md#community-nvidia-driver).
- **NVIDIA and AMD together** (experimental): the *Omni-Swap* app runs one model server on
  an NVIDIA GPU and AMD GPUs at once through llama.cpp's Vulkan build. The NVIDIA GPU is the main one: it
  keeps a model's layers and context, and a MoE model's experts run on the AMD GPUs, so the cards' memory
  adds up; see [NVIDIA and AMD together](docs/advanced.md#nvidia-and-amd-together).
- **GPU policies** per instance:
  - *Fixed* - always these GPUs (e.g. ComfyUI on GPU 0).
  - *Elastic* - at least N GPUs, grows into every free GPU, shrinks when something else needs one
    (e.g. a llama.cpp server that splits a model across GPUs).
  - *Priority* - who keeps their GPUs when there are not enough to go around. The **Priority**
    page lists the apps that use GPUs in that order; move one up or down without restarting anything.
- **Plans you confirm**: if starting something means moving or stopping something else, you see
  exactly what will happen first.

  ![Confirmation](docs/screenshots/confirm.png)
- **Nothing cut off half way**: before a container is stopped, GPU Shepherd waits for the chat
  answer or image it is working on, with *Stop now* and *Cancel change* buttons and a timeout.
- **Model servers** ([llama-swap](https://github.com/mostlygeek/llama-swap)): a model list editor
  that picks .gguf files from disk, load and unload buttons, and **auto tags**: one tag,
  like `coder`, that points at the model that fits the GPUs the server has right now.
- **Suggested models**: current chat, coding and embeddings models (Qwen3.5, Qwen3.6, Qwen3.8,
  Gemma 4, Qwen3 Coder, Devstral, gpt-oss, MiniMax, Nemotron, Qwen3 Embedding...), each saying whether it fits this
  machine's GPUs and RAM. One click downloads it in the background and adds it with its makers'
  settings: sampling, thinking on or off, image input, MTP and the GPU / RAM split. Models trending on
  Hugging Face that fit your machine are suggested too (Settings turns that off), and the built-in list
  refreshes from GitHub about once a day, so newer models arrive between releases. The model table
  shows each model's size on disk and the memory it needs, and **Delete file** frees the disk space.

  ![Suggested models](docs/screenshots/suggested-models.png)
- **Model settings**: thinking on or off, MTP (multi-token prediction, up to twice as fast),
  KV cache size, how a model is split over several GPUs, unloading when idle, and an embeddings
  model that stays loaded beside the chat model instead of swapping it out.
- **Fewer GPUs for small models, and tuning**: a model that fits on one GPU runs on one, leaving
  the others free (models are kept apart per GPU); GPU Shepherd also measures how much GPU memory
  and how many tokens a second each model really gets and **offers** adjustments, which you apply,
  dismiss or undo. Nothing changes without your say-so unless you turn on automatic tuning.
- **GPU + system RAM**: keep part of a model (MoE expert layers or whole layers) in system RAM so
  models larger than your GPUs still run, set per GPU count.

  ![Models](docs/screenshots/models.png)
- **Command line and API**: every button and setting also works from the `gpu-shepherd` command
  (`gpu-shepherd start comfyui`, `apps install`, `models set`...) and a documented JSON API with a
  token, for scripts and Home Assistant. All three run the same code.
- **AI agents**: a built-in MCP server lets Claude Code, OpenCode, Cursor and other agents check
  the GPUs, start and swap apps, install apps and add models with a token of their own; a start that would
  stop or move other apps answers with the plan first. The Claude Code plugin sets it up and tells
  the agent to show you that plan and ask before each change; see [agent-plugin](agent-plugin/README.md).
- **Light or dark**: follows your device, or pick Light or Dark with the theme button at the top.

  ![Dark theme](docs/screenshots/dashboard-dark.png)
- **Storage and trash**: free space per disk (each named by where it is mounted), folder sizes, unused app images and model files, and a
  trash that deleting an instance or a file goes to first, so you can put it back. **Pictures**
  shows what each ComfyUI made (pictures from Open WebUI and SillyTavern too) and moves old ones to the trash.
- **Remote access**: Settings > Remote access sets up [Tailscale](https://tailscale.com) on the server
  (install, log in, HTTPS) and shows the addresses to open the dashboard and apps at from your phone
  or laptop, without opening ports.

  ![Remote access](docs/screenshots/remote-access.png)
- **Power menu**: the power icon at the top restarts GPU Shepherd (apps keep running), restarts the
  whole server or shuts it down.
- **App updates**: when an app's setup gains something new, a banner shows what changes; apply or skip it.
  Separately, GPU Shepherd checks the registries for newer **releases of each app's image** and
  updates the app on a button, or by itself if you choose.
- **Other disks**: attached drives (mounted for you if you allow it, never formatted) and a folder
  picker for models and app data. **Move to another disk** copies a folder, checks the copy, points
  the apps at it and keeps the old one until you delete it. A moved folder can go back to the
  install drive any time, even after the old copy is deleted.
- **Plain files**: everything is saved as readable YAML - easy to back up, diff, or keep in git.
- **Updates in place**: `update.sh` or a dashboard button, with automatic rollback if an update fails.
- **System updates and a safe NVIDIA driver**: Settings > Updates lists the server's waiting operating system
  updates (apt) and installs them with a button. An automatic update that swaps the NVIDIA driver under running apps
  would stop every GPU app until a restart, so automatic updates leave the driver alone, and the dashboard says when
  a restart or a held driver update is waiting; see [System updates](docs/updates.md#system-updates-and-the-nvidia-driver).
- **Small**: one Python process, server-rendered pages with htmx, no JavaScript build step.

## Documentation

- [Installation guide](docs/install.md): step by step from a fresh machine to a running dashboard:
  requirements, installer questions, first login, first apps, updating, uninstalling and troubleshooting.
- [Instance and model options](docs/advanced.md): every field in the editors and what it does
  (GPU policies, folders, before-stopping checks, GPU/RAM offload, model settings, suggested
  models, auto tags).
- [CLI and scripts](docs/cli.md): `install.sh`, `update.sh`, the `gpu-shepherd` command and its
  commands for everything the dashboard does, `download-models.sh` and environment variables.
- [Linux distributions](docs/linux.md): which distros `install.sh` supports and where Docker, the
  NVIDIA Container Toolkit and the driver come from, plus SELinux and Secure Boot notes.
- [Proxmox](docs/proxmox.md): a VM with GPU passthrough, or an LXC container sharing the host's GPU.
- [TrueNAS SCALE](docs/truenas.md): a VM with GPU passthrough, or running it on the host.
- [Unraid](docs/unraid.md): the Nvidia Driver plugin and Docker Compose.
- [JSON API](docs/api.md): `/api/v1`, the API token, and every endpoint with examples.
- [AI agents](agent-plugin/README.md): the built-in MCP server and the Claude Code plugin, and how
  to connect other agents.
- [Versions, changelog and updates](docs/updates.md): checking for updates and following one in
  the dashboard, private repositories, and how each release gets its version. [Changelog](CHANGELOG.md).
- [Contributing](CONTRIBUTING.md): how to propose a change, what a pull request needs and how
  changes are reviewed and merged. [Security policy](SECURITY.md), [Code of conduct](CODE_OF_CONDUCT.md).
- [Presets](gpushepherd/presets/README.md): ready-made sets of instances, and how to make your own.
- [Architecture](docs/architecture.md): how the code fits together.

## Quick start

A detailed, step-by-step version of this section is the [Installation guide](docs/install.md).

### Quick install

Check the [minimum requirements](#minimum-requirements) first. The installer checks everything else,
shows a plan, and changes nothing until you confirm.

**Linux** (Ubuntu, Debian, Fedora, RHEL-family or Arch, with an NVIDIA GPU):

```bash
git clone https://github.com/TechFreak94/GPU-Shepherd.git gpu-shepherd && cd gpu-shepherd && sudo ./install.sh
```

Answer the questions (the defaults are fine), take the Starter preset, then open the address it
prints and log in as `admin` with the password it shows. If it installs the NVIDIA driver it asks you
to reboot; run `sudo ./install.sh` again afterwards.

**Windows with WSL2** (experimental):

1. Install NVIDIA's current Windows driver (not a Linux one), then in PowerShell run `wsl --update`.
2. Install Docker Desktop and turn on WSL integration for your Ubuntu distro (Settings > Resources >
   WSL integration). Or skip Docker Desktop: in the distro set `systemd=true` under `[boot]` in
   `/etc/wsl.conf`, then run `wsl --shutdown` and reopen it.
3. In the distro, make sure it is WSL2 (`wsl -l -v` shows VERSION 2) and run the two Linux commands above.
4. Open `http://localhost:8090` in Windows.

Both are explained in the [Installation guide](docs/install.md); see [WSL2](docs/linux.md#wsl2) for its limits.

### Common problems

| Problem | What to do |
| :- | :- |
| `nvidia-smi` fails or shows no GPU | Reboot after the driver install and check [Secure Boot](docs/linux.md#secure-boot). On WSL2 install the Windows driver instead and run `wsl --update`. |
| The installer exits with status 3 | The driver was just installed. Reboot, then run `sudo ./install.sh` again. |
| `docker: permission denied` | Log out and back in (you were just added to the `docker` group), or use `sudo docker`. |
| The page doesn't open | In the clone folder run `sudo docker compose logs gpu-shepherd`, check nothing else uses port 8090, and that a firewall allows it. |
| Forgot the password | `sudo docker exec -it gpu-shepherd gpu-shepherd --reset-password` (asks for a new one) |
| WSL2: the installer stops or warns about Docker or systemd | Turn on Docker Desktop's WSL integration for the distro, or set `systemd=true` in `/etc/wsl.conf` and run `wsl --shutdown`. |
| WSL2: models run out of memory | WSL2 gets half of Windows' RAM by default. Raise `memory=` in `%UserProfile%\.wslconfig`, then `wsl --shutdown`. |
| An app says no GPU is free | Another app holds the GPUs. Press Start and read the plan, or stop the other app. |
| A model won't load or runs out of memory | Pick a smaller model or quantization, or keep part of it in system RAM. |

More in [Troubleshooting](docs/install.md#9-troubleshooting). Still stuck? Open an issue with the
installer's output, `nvidia-smi` and your distro; leave out passwords and tokens.

### Minimum requirements

| | Minimum |
| :- | :- |
| CPU | x86-64, 4 cores |
| RAM | 32 GB (64 GB recommended for the largest models, which keep most of their layers in system RAM) |
| Storage | 128 GB free for models and app data; an SSD is highly preferred |
| GPU | 1 or more discrete NVIDIA GPUs, GeForce GTX 1070 or newer (Pascal, compute capability 6.1+). AMD GPUs (RX 400 series or newer, amdgpu driver) work experimentally, alone or beside NVIDIA ones (Vulkan-Swap on any of them, ROCm-Swap on newer ones) |

Less may run, but isn't supported: with under 32 GB of RAM, plan on models that fit in GPU memory.

**Low on RAM (16 to 32 GB)?** Take the `starter` preset in the installer: it needs only 16 GB of RAM and
a GPU with 8+ GB, because its chat model (Qwen3.5 9B) fits entirely in GPU memory. Then:

- Pick models that fit in GPU memory (the suggested models say whether each one fits) and don't turn on
  RAM offload; offloading part of a model needs room for it plus the OS and your other containers.
- Run one app at a time. Stopped apps use no RAM, and GPU Shepherd swaps them for you when you press Start.
- On WSL2, check how much RAM Linux got (`free -h`); raise `memory=` in `%UserProfile%\.wslconfig`.

### Linux: guided install

On Ubuntu, Debian, Fedora, RHEL-family (Rocky, Alma) or Arch with an NVIDIA GPU, and WSL2
(experimental, see [WSL2](docs/linux.md#wsl2)); [supported versions](docs/linux.md):

```bash
git clone https://github.com/TechFreak94/GPU-Shepherd.git gpu-shepherd && cd gpu-shepherd && sudo ./install.sh
```

The installer shows what the machine already has (driver, GPUs, Docker, NVIDIA Container Toolkit,
RAM), asks a few questions with defaults (models folder, port, settings folder), and changes
nothing until you confirm the plan. On the first run it offers a [preset](gpushepherd/presets),
such as `starter` (a model server, ComfyUI and Open WebUI for any 8+ GB GPU; the installer picks the model server that fits your GPUs), and to download its
models. Nothing in a preset starts until you press Start. At the end it prints the address and the
first login.

It is safe to re-run. For scripted installs every question has an option, and `--yes` skips the
rest; see [CLI and scripts](docs/cli.md#installsh).

On Proxmox, TrueNAS SCALE or Unraid, see [Proxmox](docs/proxmox.md), [TrueNAS SCALE](docs/truenas.md) or [Unraid](docs/unraid.md).

### By hand

Requirements: Linux, Docker with the Compose plugin, the NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
git clone https://github.com/TechFreak94/GPU-Shepherd.git gpu-shepherd && cd gpu-shepherd
sudo mkdir -p /opt/gpu-shepherd
cp compose.example.yaml compose.yaml      # read the comments; adjust paths if you like
docker compose up -d --build
docker compose logs gpu-shepherd | grep "First start"   # where the generated admin password is
sudo cat /opt/gpu-shepherd/INITIAL_PASSWORD.txt
```

The data folder must be mounted at the **same path** inside and outside the container (like
Dockge's stacks folder), because GPU Shepherd hands paths in it to Docker for the containers it
creates. To pick model files in the UI, mount your model folders the same way (read-only is fine).

### Docker Compose only, no clone

Same requirements, nothing to build: [compose.standalone.yaml](compose.standalone.yaml) runs the
image published with every release. Save it as `compose.yaml` in an empty folder, then:

```bash
sudo docker compose up -d
sudo docker compose logs gpu-shepherd | grep "First start"   # where the generated admin password is
```

On the first start it sets up the Starter [preset](gpushepherd/presets), the same default
`install.sh` offers, and downloads its models (about 15 GB) in the background; nothing starts until
you press Start. Folders, port, version, preset (`none` to start empty) and the download go in a
`.env` file next to it (see the comments at its top). Update
with `sudo docker compose pull && sudo docker compose up -d`. This way has no `update.sh`, so no
**Update** button, daily update check or automatic rollback; to go back, set `SHEPHERD_VERSION`
to the release you had. Without `install.sh`, install the driver and the NVIDIA Container
Toolkit yourself.

### First login

Open `http://<server>:8090` and log in as `admin` with the password the installer printed (also in
`INITIAL_PASSWORD.txt` in the data folder). Then open the **App Center**.

Lost the password? `sudo docker exec -it gpu-shepherd gpu-shepherd --reset-password` lets you set a new one.
It works at once, no restart needed.

### Updating

In the folder you installed from:

```bash
sudo ./update.sh              # show what's new, ask, update and restart GPU Shepherd
sudo ./update.sh --rollback   # go back to the version before the last update
```

Settings, instances and models are kept, and instances keep running while GPU Shepherd restarts.
If an update fails to build or start, it rolls back by itself. The installer can also set up an
**Update** button on the dashboard. Details: [CLI and scripts](docs/cli.md#updatesh).

Click the version number at the top of any page to check for updates, follow an update step by
step, or read the [changelog](CHANGELOG.md): every release gets its own version. Installed
from a private repository? Save a GitHub access token in Settings > Updates > Private repository, or with
`sudo ./update.sh --set-token <your GitHub user>`. Details:
[Versions, changelog and updates](docs/updates.md).

### Try it without Docker or GPUs

```bash
pip install .
gpu-shepherd --demo --port 8090      # fake GPUs and containers, log in as admin / demo-password
```

## How GPU sharing works

When you start, stop or restart an instance, GPU Shepherd plans the whole machine again:

1. The instance you are starting gets what it needs first.
2. Everyone else is served by priority. Fixed instances need exactly their GPUs; elastic ones
   only say *how many* they need, so they move aside instead of pushing a fixed one out.
3. Leftover GPUs go to elastic instances, highest priority first, up to their maximum.
4. Running instances keep the GPUs they already have when possible, to avoid needless restarts.
5. Anything whose GPUs change is restarted with the new ones; anything that no longer fits is
   stopped. You confirm before either happens, and running work is allowed to finish first.

Containers only ever see the GPUs they were given (Docker device requests), so applications need
no `CUDA_VISIBLE_DEVICES` tricks. Moving an instance re-creates its container; its data lives in
the folders you mounted, so nothing is lost.

Example with two GPUs - ComfyUI *fixed GPU 0, priority 80*, CUDA-Swap *elastic 1+, priority 50*:

| Action | ComfyUI | CUDA-Swap |
|---|---|---|
| Start the LLM | - | GPUs 0,1 |
| Start ComfyUI | GPU 0 | restarted on GPU 1 |
| Stop ComfyUI | stopped | restarted on GPUs 0,1 |

With a single GPU the same settings make them take turns: starting ComfyUI moves CUDA-Swap to
the CPU (it keeps answering, slower) until ComfyUI stops. Apps given a video memory budget can
instead share one GPU, as many as fit ([GPU settings](docs/advanced.md#gpus)). A second ComfyUI *fixed GPU 1,
priority 40* would stop CUDA-Swap when started (you are asked first), and starting the LLM
again stops it, since the LLM has the higher priority.

### Letting running work finish

Before a container is stopped, GPU Shepherd asks it whether it is busy and waits until it is idle:
chat answers on llama-swap or llama.cpp, running and queued ComfyUI prompts, or any app with an
HTTP status endpoint. Nothing has been stopped while it waits, so *Cancel change* leaves the
machine as it was and *Stop now* goes ahead at once. After a timeout (10 minutes by default) it
stops the instance anyway or calls the change off, as you choose. GPU Shepherd isn't in the path of
the requests, so work that arrives meanwhile is waited for too.

![Waiting for running work](docs/screenshots/waiting.png)

llama-swap's own model swaps already wait for the model being replaced to finish its requests.
The **Unload** button refuses while a model is still answering. See
[Before stopping](docs/advanced.md#before-stopping) for the settings.

## Coding agents

Coding tools (OpenCode, Aider, Continue, OpenHands, ...) don't need a GPU of their own: point them at
the model server's OpenAI-compatible endpoint and let GPU Shepherd decide what runs there. An auto
name such as `coder` picks the model by how many GPUs the server has. For example, on two 8 GB
GPUs with 64 GB of RAM:

| Model server has | `coder` is | Memory |
|---|---|---|
| 1 GPU (ComfyUI has the other) | Qwen3.6 35B-A3B, part of its expert layers in RAM | ~18 GB download, about 12 GB of it in RAM |
| 2 GPUs | Qwen3 Coder Next 80B-A3B, most of its expert layers in RAM | ~50 GB download, about 40 GB of it in RAM |

```bash
export OPENAI_API_BASE=http://<server>:8080/v1
export OPENAI_API_KEY=<the model server's API key, shown on its Models page>
aider --model openai/coder
```

Models added from the [suggested models](docs/advanced.md#suggested-models) need no tuning for
this: llama.cpp keeps as much of the model on the GPUs as fits and puts the rest of the expert
layers in RAM. For a model you add yourself, set how many expert layers go to RAM for each GPU
count; see [GPU and system RAM](docs/advanced.md#gpu-and-system-ram).

On one 8 GB GPU, a model that fits it whole (Qwen3.5 9B) answers at roughly 50-70 tokens a second;
a 30B-A3B coding model with its experts in RAM at roughly 15-30, with clearly better code. Both are
in the suggested models.

## Configuration files

```
/opt/gpu-shepherd/
  settings.yaml          login, Docker network, publish address      (mode 600)
  instances/<id>.yaml    one per instance
  catalogs/<id>.yaml     model list + API key per model server        (mode 600)
  generated/<id>/        files rendered for containers - do not edit
  appdata/<app>/         each app's own data
  api-token              the token for the API and commands             (mode 600)
  agent-token.sha256     hash of the AI agent token, if you made one    (mode 600)
  state/                 what GPU Shepherd measured and decided (model memory, tuning, moves...)
  trash/                 deleted instances and files, until restored or emptied
  update/                update status, log and settings backups
  hf-models.json, suggested-models.json   suggested model lists fetched from Hugging Face and GitHub
```

You can edit the YAML by hand; GPU Shepherd re-reads it on every page load and shows a warning
for files it cannot parse. Saving from the UI rewrites the file (comments are not kept) and leaves
the previous version next to it as `<file>.prev`. Every key is described in
[Instance and model options](docs/advanced.md).

## Security

To report a vulnerability, use GitHub's private reporting, not a public issue: see
[SECURITY.md](SECURITY.md).

GPU Shepherd controls Docker through its socket, which is root-equivalent on the host. It has a
login (scrypt-hashed password, `SameSite=strict` session cookie, a separate limited token for AI agents), refuses state-changing requests
that don't come from its own pages, and sends a strict Content-Security-Policy. Still: keep it on
a trusted network or behind a VPN/reverse proxy with authentication. Do not expose it to the
internet. The apps it starts (ComfyUI, for one) may have no login of their own.

## Development

```bash
pip install -e ".[dev]"
pytest
gpu-shepherd --demo                      # fake GPUs/containers, admin / demo-password
```

See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request, and
[docs/architecture.md](docs/architecture.md) for how the code fits together.

## Roadmap

- Import an existing `docker compose` project as instances.
- Scheduled actions (e.g. give the LLM every GPU overnight).
- Live log streaming, Prometheus metrics, multiple users.
- Tested AMD support, also together with NVIDIA (it exists, through Vulkan and ROCm, but is untried on real cards), and multi-host support.

## License

Apache-2.0 - see [LICENSE](LICENSE). Bundles [htmx](https://htmx.org) (Zero-Clause BSD,
`gpushepherd/static/htmx.LICENSE.txt`).

GPU Shepherd is an independent project. It isn't affiliated with or endorsed by NVIDIA, Docker or
the projects it runs; their names are trademarks of their owners and are used only to say what
GPU Shepherd works with. Copyright 2026 TechFreak94 and contributors ([NOTICE](NOTICE)). "GPU Shepherd"
is a trademark of TechFreak94, and the Apache license doesn't grant rights to the name.

## Acknowledgements

GPU Shepherd is built on, and runs, other people's open-source work: FastAPI, htmx, Docker, the
NVIDIA Container Toolkit, llama.cpp and llama-swap, and every app in the App Center (Open WebUI,
ComfyUI, Ollama, vLLM, LibreChat, AnythingLLM, Langflow, InvokeAI, Speaches, Hermes Agent,
OpenCode, SillyTavern, Open Notebook). Apps and
models are downloaded from their own publishers and keep their own licenses, shown on each App
Center card. [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) lists every project with its license and
what it's used for; the dashboard has the same list under the version number, **Credits**.

![Open-source credits in the dashboard](docs/screenshots/credits.png)

---

<sub>Made with Claude and locally hosted AI, by or for [TechFreak94](https://github.com/TechFreak94).</sub>
