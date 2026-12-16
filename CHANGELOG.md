# Changelog

What changed in each version of GPU Shepherd, newest first. Every pull request merged into `main`
gets its own version and entry here automatically (see [Versions and releases](docs/updates.md#versions-and-releases)).
The dashboard shows this list under the version number at the top of every page.

## 0.14.0 - 2026-12-16

- Updated the bundled Python libraries (FastAPI, Pydantic, PyYAML, python-multipart) to their latest minor releases. (#105)
- Bump python from `65a65fc` to `08a4c22` (#106)
- Bump httpx from 0.28.1 to 0.29.0 (#107)
- Bump charset-normalizer from 3.5.2 to 3.5.3 (#108)
- Bump uvicorn from 0.54.0 to 0.55.0 (#109)
- Bump certifi from 2026.10.23 to 2026.11.20 (#110)
- New experimental setting: use the community NVIDIA driver (nvdriver) instead of NVIDIA's own (Settings > Experimental). (#111)
- New GPU Shepherd logo in the header and as the browser tab icon. (#111)
- The first admin password is no longer written to the log. (#111)
- Stronger password hashing (upgraded at your next login). (#111)
- Agent token: a token for AI agents that works only for the MCP server (Settings > Automation). (#111)
- The API token is shown only when you press Show. (#111)
- Dependabot's minor and patch updates into testing now merge themselves once the checks pass, and the checks now install the exact locked versions the image uses. (#112)
- Bump idna from 3.20 to 3.21 (#113)
- Bump opentelemetry-api from 1.45.2 to 1.46.1 (#114)
- Bump fastapi from 0.165.0 to 0.165.2 (#115)
- Suggested models now come from a list that updates itself: GPU Shepherd checks GitHub once a day for newer picks. (#116)
- Split models (several .gguf parts) are now sized from all their parts, so they get enough GPUs. (#116)
- Storage moves: Move back and Delete old copy can no longer point apps at a deleted folder or delete the copy in use. A failed move keeps the new copy instead of deleting it. (#116)
- Moving files to the trash is undone if it fails partway, so files no longer get lost in a hidden folder. (#116)
- A GPU that reports some values as "Not Supported" is no longer left out. (#116)
- An unreadable settings or app file no longer stops GPU Shepherd from starting. It is shown as a problem instead. (#116)
- A model server with a broken model list can now be stopped, restarted and deleted. (#116)
- llama-swap uses the right GPU/RAM split for a model limited to some of its server's GPUs. (#116)
- Your own ComfyUI workflows with linked inputs no longer break App updates. (#116)
- A download that failed to start can be retried. Deleting a downloaded model no longer leaves it shown as Downloaded. (#116)
- Installing an app with your own id gives it its own data folder. (#116)
- The AI agent connection no longer shows app secrets or the model server's API key. (#116)
- The Copy button for a new app password works. (#116)
- Updates work when compose.yaml writes the port or data folder in another common way. (#116)
- Tensor unlock: if updating GRUB fails, the boot change is undone. (#116)
- `update.sh --branch` asks before switching branches. (#116)
- The NVIDIA driver is held out of automatic OS upgrades, and the dashboard tells you when a restart is needed or a driver update is waiting. (#117)
- Settings > Updates has a System updates card to install the server's waiting OS updates. (#117)
- The community NVIDIA driver can swap in the NVIDIA driver it needs, and it can no longer be on at the same time as tensor unlock. (#117)
- Notices no longer stick around after a refresh. (#117)
- The model servers have their own names: CUDA-Swap (NVIDIA), Vulkan-Swap (AMD through Vulkan) and Omni-Swap (NVIDIA + AMD together). Servers you already installed keep working and show their new name. (#118)
- New ROCm-Swap model server for newer AMD cards (RX 6800/6900, RX 7000 and 9000 series, Instinct) through ROCm (experimental). (#118)
- Omni-Swap: one model server on an NVIDIA GPU and AMD GPUs together; MoE models keep attention and context on the NVIDIA GPU and run their experts on the AMD GPUs (experimental). (#118)
- The installer sets up the model server that fits your GPUs: CUDA-Swap on NVIDIA, ROCm-Swap on newer AMD cards, Vulkan-Swap on older AMD cards, and Omni-Swap when it finds both NVIDIA and AMD. (#118)

## 0.13.38 - 2026-11-23

- README: a more personal "Why" section, and a note on how the dashboard suits new and advanced users alike. (#98)
- Docs and dashboard text corrected: versions come with releases, suggested MoE models are fitted to the GPUs by llama.cpp, Logins covers OpenCode, SillyTavern and Open Notebook, and button and field names match the dashboard. (#98)
- The GPU priority field in the editor is now called Priority, like everywhere else. (#98)
- `gpu-shepherd settings set hf_suggestions=false` works now. (#98)
- The JSON API no longer reads the text "false" as a yes: yes/no settings must be true or false, and a confirm has to be a real yes. (#98)

## 0.13.37 - 2026-11-21

- `gpu-shepherd --reset-password` lets you choose the new password (run it with `docker exec -it`; `--password-stdin` for scripts). If the settings file goes missing, the dashboard now says a new admin password was made and how to fix it. (#90)
- NVIDIA GPUs stay available to containers after a reboot and a systemd reload: a small boot service now makes the device links, and `update.sh --gpu-links` sets it up on its own. (#90)
- Hermes Agent's web dashboard opens again: newer Hermes images need to start without Docker's init, and installed Hermes apps are recreated once to pick this up. (#91)
- OpenCode and Hermes now know each model's context size, with room to compact, so long chats no longer fail. An app update fixes already-installed ones. (#92)
- AI agents can manage GPU Shepherd: a built-in MCP server and a Claude Code plugin. (#92)
- New Priority page: put the apps that use GPUs in order and move them up or down instead of editing numbers. (#92)
- The dashboard now shows a small "Made with Claude and locally hosted AI" footer at the bottom of every page. (#93)
- Bump pypdf from 7.0.1 to 7.1.0 (#94)
- Bump fastapi from 0.162.4 to 0.163.1 (#95)
- Removed GPU Shepherd's Knowledge page, command and API (Open WebUI's own knowledge bases are unaffected). (#96)
- New `gpu-shepherd priority` command to see and change which apps keep their GPUs first, as on the Priority page. (#96)
- The Models page asks Docker for less while a model loads. (#96)
- Docs and screenshots brought up to date, including the Priority page, Pictures, the AI agent plugin and every suggested model. (#96)
- Model servers' auto names are now called auto tags everywhere, as on the Models page. (#96)

## 0.13.36 - 2026-11-12

- Bump python from 3.13-slim to 3.15-slim (#81)
- New (Experimental): Llama Swap for AMD GPUs over Vulkan, tuned for several 8 GB cards. (#82)
- AMD GPUs are now found and shared out to apps like NVIDIA ones (Experimental, shown as AMD GPU 100, 101...). The installer can set up an AMD-only machine. (#82)
- Adding a model from a link now accepts the Hugging Face page link as you copy it (with a file open, a file page or a short hf.co link), not only the download link. (#82)
- Delete a downloaded model and its files from the Models page; the model list now shows each model's size on disk, the memory it needs and whether it fits. (#83)
- Suggested models now include trending models from Hugging Face that fit your machine (Settings > Suggested models). (#83)
- Models added from a link that don't fit on the GPUs say how much system RAM they need beside them. (#83)
- Storage shows each disk by where it is mounted, not by a folder on it. (#83)
- Docs and screenshots for AMD, Hugging Face suggestions, model deletion and Storage mount points (#84)
- The Knowledge page shows each Open WebUI's knowledge bases, and can keep one in sync with your documents. (#85)
- New Settings › Remote access: install Tailscale, log the server in to your tailnet, see the addresses to open GPU Shepherd from your other devices, and serve the dashboard over HTTPS, all from the dashboard (needs dashboard updates). Also in the API and the `gpu-shepherd tailscale` command. (#85)
- Open WebUI now makes pictures with ComfyUI and edits them in the chat. Turn on Image in the message box, then ask for changes to a picture it made or one you attach. Open WebUIs that were already installed get this as an app update. (#86)
- SillyTavern can make pictures with ComfyUI: pick your ComfyUI when installing it, then ask for a picture in the chat. (#86)
- The docs and screenshots now cover Knowledge sync, Tailscale remote access, pictures with ComfyUI, OpenCode and the Power menu. (#86)
- Open WebUI can make pictures with a ComfyUI workflow of your own, for models that aren't a single checkpoint file. Export it from ComfyUI in API format into ComfyUI's app data folder, `user/open-webui/`, with Open WebUI's node map beside it, then apply the app update. (#87)
- Open WebUI cards get a Pictures button that sends Open WebUI its ComfyUI picture settings again. (#88)
- Picture prompts from Open WebUI go to ComfyUI as you wrote them, instead of being rewritten by the chat model first. (#88)
- New Storage › Pictures page: look through the pictures ComfyUI made and was given, download them, and move old ones to the trash. (#88)

## 0.13.35 - 2026-11-11

- Chat and agent apps can now use Ollama or vLLM as well as Llama Swap as their model server. (#74)
- Ollama now gets a 32K context, so agents and document chat work with it, and it keeps answering on the CPU while ComfyUI or another image app has the only GPU. (#74)
- The Starter setup's Open WebUI now searches documents with the same settings as an Open WebUI installed from the App Center. (#74)
- Settings > Storage shows each physical drive once, with its partitions listed under it. (#75)
- Added AGENTS.md so coding agents other than Claude get the project's contributor notes. (#75)
- Signing out, changing the password or resetting it now ends every other login. Everyone is signed out once after this update. (#76)
- After 5 wrong passwords, an address has to wait 5 minutes before trying again. (#76)
- Settings and app files in the data folder can only be read by their owner. (#76)
- The detailed health check needs a login or the API token. (#76)
- The dashboard and the API stay responsive while Docker is slow or an app is starting. (#76)
- A model that is still downloading is no longer shown as missing. (#76)
- The Storage page and the model suggestions load faster, and a background tab stops refreshing until you come back to it. (#76)
- Stopping a database that a running app needs now says which app needs it. (#76)
- A link to something that no longer exists shows a message instead of an error page from the server. (#76)
- An app that keeps restarting keeps its GPUs instead of having them handed to another app. (#76)
- Turning on dashboard updates warns when the install folder is not owned by root. (#76)
- The dashboard fits phone screens: the header menu wraps and pages no longer scroll sideways. (#78)
- The dashboard has space at the bottom, so panels no longer touch the edge of the window. (#78)
- Storage: partitions under a drive show only their path and tags, without repeating the drive name. (#78)
- Moving a folder no longer shows an extra blue banner; the job banner shows progress. (#78)

## 0.13.34 - 2026-11-11

- Logins now end when the password changes or the user logs out; a copied cookie stops working (#77)
- Added rate limiting on wrong login attempts (5 per IP/username, with exponential backoff) (#77)
- Fixed instance config files to be owner-only (0o600), preventing other users from reading them (#77)
- API and form routes now run in worker threads, so waiting for Docker never blocks the dashboard (#77)
- Drive scans are cached while the kernel's list of drives is unchanged, reducing privileged helper calls (#77)
- Errors (missing instances, config problems, Docker issues) now return proper responses instead of 500 (#77)

## 0.13.33 - 2026-11-09

- Maintainers can publish the container image again from the Release workflow's Run workflow button if a release's image push fails (#72)

## 0.13.32 - 2026-11-09

- Releases made from testing now list every change they bring, even when the promotion has no changelog of its own (#68)
- The 0.13.31 changelog now lists its real changes (#68)
- Releases no longer miss changes when an earlier promotion's release did not run (#70)

## 0.13.31 - 2026-11-09

- Each kind of app now has its own tag color on the dashboard. (#65)
- Update notices and their buttons are now the same size and tidier. (#65)
- You can update several apps at once with "Update all" on the dashboard, in Settings, through the API and with the command line. (#65)
- The Power menu is now a power icon at the far right of the top menu, and the Experimental tag sits above Knowledge. (#65)
- New app: OpenCode, an open-source AI coding agent in the browser, connected to your model server and starting on its coding model (#66)
- New suggested coding models: Devstral Small 2 24B, Devstral 2 123B (4-bit and 3-bit, slow on small GPUs), DeepSeek R1 0528 Qwen3 8B, Ornith 1.5 122B and Qwen3.5 122B-A10B (#66)
- New suggested models for machines with lots of RAM: gpt-oss 120B, MiniMax M2.7 and Nemotron 3.5 Super VL (#66)
- Suggested models split into several files now download every part (#66)
- The Knowledge menu link lines up with the other links again (#66)

## 0.13.30 - 2026-11-08

- Power menu, /mnt mount for moved folders, one-line install (#63)

## 0.13.29 - 2026-11-07

- README: quick install, common problems and low-RAM guidance (#61)

## 0.13.28 - 2026-11-07

- The default chat server app is now called Llama Swap. (#59)
- On a one-GPU machine, Llama Swap keeps running on the CPU while an image app uses the GPU, and moves back when the GPU is free. (#59)
- Apps that need one GPU can share it by video memory budget. (#59)
- After a reboot, model servers get their GPUs first. (#59)
- Dashboard cards say why an app isn't on a GPU. (#59)
- Settings > Updates lists the new testing branch right after main, for trying changes before they are released. (#59)

## 0.13.27 - 2026-11-06

- New step-by-step installation guide, linked from the README. (#58)
- An Alpha label now shows next to the version number. (#58)
- Knowledge: delete all duplicates, or all documents that can't be read, in one go. (#58)
- Knowledge and Tensor unlock are marked Experimental. (#58)
- The installer now stops on WSL1, which can't use the GPU, and says how to switch the distro to WSL2. (#58)
- On WSL2, each app now uses only the GPUs it was given, instead of seeing every GPU. (#58)
- On WSL2, new drives are no longer mounted automatically, and moving a folder to a Windows drive works and warns that it is slow for models. (#58)

## 0.13.26 - 2026-11-05

- Scanned PDFs show as *Needs OCR*, and **Read with OCR** reads them with Tesseract, which now comes with GPU Shepherd's container. (#57)
- PDF text that the first reader missed is now read with a second reader (PDFium). PDFs that failed before are tried again at the next scan. (#57)
- Each document on the Knowledge page has a Delete button. It removes the file, its text and its copy in Open WebUI. (#57)

## 0.13.25 - 2026-11-05

- Uploading documents from the browser now sends each file in pieces, so files with very long paths on Windows upload instead of failing with "GPU Shepherd is not reachable", and a dropped connection only resends one piece. (#56)

## 0.13.24 - 2026-11-05

- Books is now **Knowledge**, and books are **Documents** (ebooks, manuals, notes). Everything is kept in one folder, `<data>/knowledge`, and existing books move there automatically. The old page, command and API names still work. (#55)
- The Knowledge page shows where the documents, converted text and skill drafts are kept, how big they are, and the free space. (#55)
- Fewer documents that can't be read: sturdier EPUB reading, readme and licence files left out, short notes allowed, and Word (DOCX) files read. Documents that couldn't be read are tried again at the next scan. The reasons are grouped with counts, and the list can show only one status. (#55)
- Start over: delete the documents, converted text, skills and the copies sent to Open WebUI, chosen by checkbox. (#55)

## 0.13.23 - 2026-11-05

- Fixed: updating no longer cuts running apps (and the dashboard) off their GPUs ("nvidia-smi failed ... exit status 255"). (#54)
- When the GPUs can't be read, GPU Shepherd no longer stops running apps, and the dashboard says what went wrong and how to fix it. (#54)

## 0.13.22 - 2026-11-05

- Books: the table fits the page without sideways scrolling, and long lists scroll with the header kept in view. (#53)
- New experimental setting, Settings > Experimental > Tensor unlock. It installs gpu-unlock, which runs FP16/BF16 tensor math at full speed on GeForce RTX 20, 30 and 40 cards. Image generation and unquantized models get faster. (#53)
- You choose which cards to unlock. Every change applies at the next reboot, and each GPU on the dashboard shows whether it is unlocked. (#53)
- The unlock turns itself off after a boot that fails its check, and you can turn it off or remove it from Settings. (#53)

## 0.13.21 - 2026-11-04

- Books upload explains files the browser can't read (on Windows, paths over 260 characters) instead of saying GPU Shepherd is not reachable (#52)
- Zips with no books (music, videos, games) are left out before uploading, in one summary line (#52)
- PDFs: AES-encrypted ones can be read, and one broken page no longer loses the whole book (#52)
- Zip errors name the zip instead of a temporary .part file (#52)
- Books page table: long names and paths wrap, so every column stays visible (#52)

## 0.13.20 - 2026-11-04

- The "Follow branch" list in Settings now shows each branch's version, pull request number and title, and last update date and time, newest first with main at the top. (#51)
- Books can be uploaded from the browser up to 4 GB each, and zips up to 64 GB. (#51)

## 0.13.19 - 2026-11-04

- Bump actions/checkout from 4 to 7 (#50)

## 0.13.18 - 2026-11-04

- Storage: move a moved folder back to the install drive any time, even after its old copy is deleted (Settings > Storage, API, `storage move-home`). (#49)
- Books: load a whole library from the browser by dropping books, folders or zips, with progress, Stop and resume; `gpu-shepherd books upload` does the same from the command line. (#49)

## 0.13.17 - 2026-11-04

- Books: put ebooks in a folder, send them to an Open WebUI knowledge base to chat with them, or have your model server draft an agent skill from a book for Hermes Agent. (#48)
- Embeddings models now load when the LLM server starts, and "Used for: Embeddings" adds the right flag by itself. (#48)
- Settings › Updates can follow another branch, to try changes before they are released. (#48)

## 0.13.16 - 2026-11-04

- Bump docker/setup-buildx-action from 3 to 4 (#43)

## 0.13.15 - 2026-11-04

- Documentation now covers every App Center app and the newer features (tuning, adding a model from a link, app image updates, other disks). (#42)
- New contributing guide, security policy, code of conduct and issue and pull request templates. (#42)

## 0.13.14 - 2026-11-03

- The App Store is now called the App Center. (#41)
- New App Center apps: vLLM (a fast model server for one Hugging Face model, split across 1, 2, 4 or 8 GPUs), SillyTavern (character chat) and Open Notebook (a private NotebookLM with its own database). Each one connects to your model server for you. (#41)
- Chat apps can use a vLLM server as their model server. (#41)
- Logins shows and resets SillyTavern's and Open Notebook's passwords. (#41)

## 0.13.13 - 2026-11-03

- Fixed: after updating, the GPU panel and GPU apps could lose their GPUs ("nvidia-smi failed ... exit status 255") because mounting a drive reloaded systemd. Drives already attached when GPU Shepherd starts are no longer mounted by themselves. (#40)

## 0.13.12 - 2026-11-02

- Moving storage: pick the new place from your drives and a folder tree; newly attached drives with data are mounted automatically. (#39)
- Apps can now find and install new releases of their images, by hand or automatically per app, with a notice on the app's card. (#39)

## 0.13.11 - 2026-10-30

- Move a models folder or an app's data folder to another disk from Settings > Storage, with a verified copy and "Move back". (#38)
- ComfyUI cards show both the Image Server and Image UI tags. (#38)
- The dashboard refreshes use much less CPU. (#38)
- Fixed a rare dashboard error when a start or stop finished during a refresh. (#38)

## 0.13.10 - 2026-10-30

- Model names are now called tags, and the Models page explains how tags decide which model loads. (#37)
- The model editor explains slots, context, idle unload and GPU settings in plain language. (#37)
- Clearer wording on the app form, Settings, guided install and Storage pages. (#37)

## 0.13.9 - 2026-10-30

- MoE suggested models now let llama.cpp spread them across the GPUs itself, and the Models page shows why a model didn't start. (#36)
- Models added by hand are checked against this machine: too big to load at all is refused, other problems are warned about. (#36)
- Machines with 3 or more GPUs: installs can pick "Up to N free GPUs", and GPU lists are shortened ("GPUs 0-7"). `--demo-gpus N` tries a bigger machine in demo mode. (#36)
- Model servers can run each model on the fewest GPUs that hold it and leave the other GPUs free for other apps ("Use only the GPUs each model needs"; a per-model "GPUs it uses" setting). (#36)
- Suggested adjustments: GPU Shepherd learns how much GPU memory and speed each model really uses and suggests changes on the Models page. Nothing changes until you apply one; every decision stays listed to undo or apply later. "Apply suggested adjustments by itself" is optional. (#36)

## 0.13.8 - 2026-10-29

- The LLM server's Logins card explains its browser login: any user name, the API key as password. (#35)
- When a model can't start, the LLM server's log now shows llama-server's own error, and the Models page marks models whose file is missing. (#35)
- New suggested model: Muse Glimmer 30B, sized to run fully on two 8 GB GPUs. (#35)
- Add any model to the LLM server from the link of its .gguf file, on the Models page, the API or the CLI. (#35)
- Fixed: restarting the LLM server from its Models page showed an error (the restart itself worked). (#35)

## 0.13.7 - 2026-10-28

- App Store: Langflow, marked Experimental. (#34)
- App Store: InvokeAI, Ollama and Speaches. Open WebUI can now use Speaches for voice (pick it under *Voice with* when installing). (#34)
- Logins: see an app's accounts and set a new password from its dashboard card, the API or `gpu-shepherd logins`. (#34)
- Every app now shows its license. A new Credits dialog and ACKNOWLEDGEMENTS.md credit the open-source projects GPU Shepherd is built on and runs. (#34)

## 0.13.6 - 2026-10-27

- README: minimum system requirements. (#33)
- Docs: storage, trash and app updates, with new screenshots. (#33)

## 0.13.5 - 2026-10-27

- New: install with Docker Compose from a published image, no clone needed (`compose.standalone.yaml`). It sets up the Starter preset on the first start. (#32)
- New: Storage page, with a storage report, clean-ups that go through the trash, and a low-disk banner. (#32)
- New: deleting an instance stops it gracefully and moves it to a recoverable trash. (#32)
- New: warnings before a start when RAM or GPU memory may not be enough. (#32)
- New: optional Tailscale setup in `install.sh` (`--tailscale`, `--tailscale-https`) for remote access to the dashboard and apps. (#32)
- Improved: container logs are capped, old builds are removed after updates, and downloads can be tidied or discarded, with a free-space check first. (#32)

## 0.13.4 - 2026-10-26

- The installer now supports Debian 12/13, Fedora, RHEL/Rocky/Alma 9+ and Arch, as well as Ubuntu. WSL2 support is experimental. (#31)
- SELinux hosts: GPU Shepherd and its apps work when Docker uses SELinux. (#31)
- New guides: Linux distributions, Proxmox, TrueNAS SCALE and Unraid. (#31)
- GPU Shepherd stays up after a broken settings file, a bad model list or Docker being down. A failed update is now caught and rolled back. (#31)

## 0.13.3 - 2026-10-26

- Tag ComfyUI as Image Server (#30)

## 0.13.2 - 2026-10-26

- LibreChat's database now stops when LibreChat stops (and an instance's *Starts with* instances stop with it unless something else running needs them). (#29)

## 0.13.1 - 2026-10-26

- App updates: apps installed earlier can pick up settings added to them since, such as chatting with your documents through the model server's embeddings model. Review and apply them from the dashboard notice, the API or `gpu-shepherd app-updates` (#28)

## 0.13.0 - 2026-10-26

- Suggested models on the Models page and in the LLM server's install form: each says whether it fits your GPUs and RAM, and one click downloads it with its makers' settings (#27)
- New model settings: thinking on/off, MTP, bf16 and q5_1 KV cache, multi-GPU split, unload when idle, keep loaded, load at start (#27)
- Embeddings model slot for chatting with documents; Open WebUI and AnythingLLM use it (#27)
- Starter preset now uses Qwen3.5 9B (reads images) and Qwen3 Embedding (#27)

## 0.12.12 - 2026-10-26

- Open WebUI's dashboard card shows its name, Open WebUI, instead of "Chat UI" (also for instances installed before), with Chat UI as its tag. (#26)

## 0.12.11 - 2026-10-26

- New in the App Store: LibreChat (with its own MongoDB database, which starts with it) and AnythingLLM, both connected to your LLM server. (#25)
- New: an instance can list instances it *starts with* (`requires`); starting it starts them first. (#25)

## 0.12.10 - 2026-10-26

- Dashboard screenshots in the README show the new card tags. (#24)

## 0.12.9 - 2026-10-26

- New: everything the dashboard does also works from the `gpu-shepherd` command, e.g. `gpu-shepherd start comfyui`, `apps install`, `models set`, `settings set` and `update check` (see docs/cli.md). (#23)
- New: a documented JSON API at `/api/v1` for scripts and Home Assistant, using an API token shown under Settings › API and command line (see docs/api.md). (#23)

## 0.12.8 - 2026-10-26

- Docs, code comments and screenshots brought up to date with the App Store, the LLM server app and theme selection. (#22)

## 0.12.7 - 2026-10-26

- Dashboard cards say what each instance is: Model Server, Chat UI, Image UI, Agent UI or App (#21)

## 0.12.6 - 2026-10-25

- Pick the dashboard theme yourself (System, Light or Dark) with the new button at the top of every page or under Settings › Appearance. It's remembered per browser. (#20)

## 0.12.5 - 2026-10-25

- Apps that need an LLM server say so when there isn't one, and offer to install it first (#19)
- Removed the dashboard's "Add model server" button (use the App Store) (#19)

## 0.12.4 - 2026-10-25

- The App Store has one LLM server app: pick its chat model and coding model while installing it (either or both, or one file for both) (#18)

## 0.12.3 - 2026-10-25

- New App Store: install model servers, Open WebUI, Hermes Agent and ComfyUI with automatic setup, or open every field with manual configuration (#17)
- Hermes Agent can be installed from the App Store, connected to your model server and optionally Home Assistant (#17)
- Open WebUI and Hermes Agent can install a chat model server alongside themselves (#17)

## 0.12.2 - 2026-10-25

- Every detail on an instance card has its own ⓘ tooltip again, and the Advanced details section is back. (#16)

## 0.12.1 - 2026-10-25

- Each merged change now bumps the last number of the version (0.12.0 → 0.12.1). Bigger milestones are labelled `minor`. (#15)

## 0.12.0 - 2026-10-24

- Remove the duplicate description line on instance cards (#14)

## 0.11.0 - 2026-10-24

- Click the version number at the top of any page to check for updates, see what's new and read the changelog. (#13)
- Checks and updates show each step live, keep going through the restart, and finish with a Reload button. (#13)
- Updates work from a private repository: save a GitHub access token in Settings > Private repository, or with `update.sh --set-token`. (#13)
- Every merged change now gets its own version number and changelog entry. (#13)

## 0.10.0 - 2026-10-24

- Instance cards are compact: state, GPUs, VRAM, CPU and RAM at a glance. Hover, tab to or tap a
  label (or the ⓘ next to the name) for the details behind it: GPU rule and priority, ports, image,
  folders, and how much of a model sits in system RAM. (#12)

## 0.9.0 - 2026-10-24

- A shorter README, plus guides for every option in the instance and model editors
  (`docs/advanced.md`) and for the command-line tools (`docs/cli.md`). (#11)

## 0.8.0 - 2026-10-24

- Before a GPU swap, restart or Stop stops a running instance, GPU Shepherd waits for its work to
  finish (a chat answer, the ComfyUI queue), so nothing is cut off half way. The dashboard shows what
  it is waiting for, with **Stop now** and **Cancel**. (#10)
- Per instance: how to tell it is busy, how long to wait at most, and whether to stop anyway or call
  the change off after that. (#10)

## 0.7.0 - 2026-10-23

- **Add instance** starts with templates for common apps: a chat or coding model server, ComfyUI and
  Open WebUI. A short guided form asks only what matters (name, GPUs, port, folders); the full
  editor is still there under Advanced. (#9)

## 0.6.0 - 2026-10-23

- GPU Shepherd can update itself: `sudo ./update.sh` shows what is new, updates the clone, rebuilds
  and restarts, and `--check` only looks. (#8)
- Optional **Update** button on the dashboard, through a small systemd service on the host
  (`update.sh --enable-dashboard-updates`); it also checks for updates once a day. (#8)
- If an update fails to build or start, GPU Shepherd goes back to the previous version and settings
  by itself. By hand: `update.sh --rollback` and `update.sh --restore-settings`. (#8)

## 0.5.0 - 2026-10-23

- Instance cards show more: uptime, GPUs and VRAM, CPU and RAM use, web addresses, image and, for
  model servers, the loaded model and how much of it sits in system RAM. (#6)
- New CPU and RAM panels show the whole machine and how much each instance uses. (#6)
- Buttons and links look clickable. (#6)

## 0.4.2 - 2026-10-23

- The first login password no longer uses look-alike characters, and spaces around it are ignored. (#5)
- `docker exec gpu-shepherd gpu-shepherd --reset-password` sets a new admin password. (#5)
- Login attempts are logged, and the login page explains when the browser drops the session cookie. (#5)

## 0.4.1 - 2026-10-22

- Removed a hardware-specific example preset; the generic starter is the preset that ships. (#4)

## 0.4.0 - 2026-10-22

- Install-time presets: `install.sh` can set up a ready-made group of instances and models. The
  generic **starter** preset is a model server, ComfyUI and Open WebUI. (#3)
- Large model downloads are opt-in. (#3)

## 0.3.0 - 2026-10-21

- `install.sh` guides you through the install step by step and offers the example setup on the first
  run; flags remain for scripted installs. (#2)
- It can download the example models and adds you to the `docker` group. Autostart is off unless you
  turn it on. (#2)

## 0.2.0 - 2026-10-21

- Models can have GPU/RAM offload settings per number of GPUs (`--n-gpu-layers`, `--n-cpu-moe`), so
  a large model can use system RAM on one GPU and run fully on two. (#1)
- A `coder` model alias in the example model server, and an install script for Ubuntu. (#1)

## 0.1.0 - 2026-10-21

- First version: a web dashboard that starts and stops Docker containers and shares the GPUs between
  them (fixed, elastic and priority policies), with a llama-swap connector for model servers.
