# Presets

A preset is a ready-made set of instances that `install.sh` can create on the first run, so a new
machine goes from nothing to a working setup in one go. The installer lists the presets in this
folder and asks which one to use (or none); `--preset NAME` picks one up front, and
`--preset /path/to/folder` uses a preset of your own. `./install.sh --list-presets` lists them.

| Preset | For | What it creates |
|---|---|---|
| [`starter`](starter) | any machine with one or more 8+ GB GPUs (ComfyUI needs NVIDIA) | a model server (Qwen3.5 9B, Qwen3 Embedding; CUDA-Swap, or the one that fits your AMD GPUs), ComfyUI (SDXL), Open WebUI |

Nothing in a preset starts by itself: the installer turns autostart off until you have tried it.

## Making your own

Copy a preset folder and change it. Everything except `instances/` is optional:

```
my-preset/
  preset.yaml       name, description, needs, download_gb - one "key: value" per line, shown by the installer
  instances/*.yaml  one file per instance, the same format GPU Shepherd saves (the dashboard's Edit button)
  catalogs/*.yaml   model lists for llama-swap instances (Models page)
  appdata/...       starting files for the instances' folders, such as config files
  downloads.txt     model files to download (see below)
  NOTES.txt         printed at the end of the install; HOST becomes this machine's address
  gpu-rocm/         instances/ and catalogs/ files used instead of the ones of the same name on a
                    machine with AMD GPUs only, all of them ones ROCm supports (e.g. ROCm-Swap)
  gpu-amd/          the same, on a machine with other AMD GPUs only (e.g. Vulkan-Swap)
  gpu-mixed/        the same, on a machine with NVIDIA and AMD GPUs
```

The installer (and the published image's first start) looks at the machine's GPUs: NVIDIA only uses
the preset as it is, AMD only uses `gpu-rocm/` when every AMD GPU is one ROCm supports and `gpu-amd/` otherwise (each only where it has a file), NVIDIA and AMD together uses
`gpu-mixed/`. In `gpu-mixed/`, `gpus: [0, 100]` becomes the machine's first NVIDIA GPU and every AMD
GPU (AMD GPUs are numbered from 100).

When the installer creates a preset it fills in these placeholders, in every text file:

| Placeholder | Becomes |
|---|---|
| `/srv/models` | the models folder chosen during the install |
| `/opt/gpu-shepherd` | the settings folder |
| `sk-demo-000...` and `REPLACE_WITH_LLM_API_KEY` | a new API key for the model server (the same everywhere) |
| `change-me-hermes-api-key`, `change-me-please` | a new API key and a new password |
| `HERMES_UID/GID: "1000"` | the user who ran the installer |
| `autostart: true` | `autostart: false` |

It also creates every host folder the instances mount (inside the settings and models folders),
owned by you. Files that already exist are never overwritten.

The easiest way to make a preset from a machine you have already set up is to copy its
`/opt/gpu-shepherd/instances` and `catalogs` folders, then put the placeholders back in.

## downloads.txt

```
# group <name> <default|optional> <size> <description>
group chat  default  ~5GB  the chat model
# file <group> <path under the models folder> <url> [fallback url ...]
file chat  Qwen3-8B-UD-Q4_K_XL.gguf  https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-UD-Q4_K_XL.gguf
```

The installer offers to download the default groups at the end of the install. You can also run
`download-models.sh` yourself at any time: with only a preset it lists the groups, with a models
folder it downloads the default groups, and you can name groups to download only those:

```bash
gpushepherd/presets/download-models.sh starter                  # list the groups
gpushepherd/presets/download-models.sh starter /srv/models chat
```

Downloads resume where they stopped and skip files you already have. Set `HF_TOKEN` for gated
Hugging Face models.
