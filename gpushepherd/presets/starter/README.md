# Preset: starter

A general setup for any machine with one or more GPUs of 8 GB or more and 16+ GB of RAM.

The model server follows the GPUs the installer finds. NVIDIA only gets CUDA-Swap, below. AMD only
gets ROCm-Swap ([`gpu-rocm/`](gpu-rocm), experimental) when every AMD GPU is one ROCm supports
(RX 6800/6900, RX 7000 and 9000 series, Instinct), and Vulkan-Swap ([`gpu-amd/`](gpu-amd), 16K
context for 8 GB cards such as the RX 580) otherwise; ComfyUI can't run on AMD (it needs NVIDIA).
NVIDIA and AMD together get the experimental Omni-Swap ([`gpu-mixed/`](gpu-mixed)) on the first
NVIDIA GPU and every AMD GPU. It holds those GPUs while it runs, so with one NVIDIA GPU it and
ComfyUI take turns on it.

| Instance | GPUs | What for |
|---|---|---|
| CUDA-Swap (llama-swap) | elastic: every GPU nobody else needs | `chat` (and `coder`) = Qwen3.5 9B, which fits one 8 GB GPU and reads images; `embed` = Qwen3 Embedding 0.6B on the CPU |
| ComfyUI | any one GPU, outranks the model server | images and video |
| Open WebUI | none | chat with the models and your documents, images through ComfyUI |

With two or more GPUs, ComfyUI and the model server run side by side. With one GPU they take turns
on it: starting ComfyUI moves CUDA-Swap to the CPU, where chat and documents keep working, only
slower, and CUDA-Swap moves back onto the GPU when ComfyUI stops. You are asked before anything
moves. After a reboot CUDA-Swap gets the GPU first, so chat works; start ComfyUI when you need it.

Downloads (about 15 GB): Qwen3.5 9B with its vision projector, Qwen3 Embedding 0.6B, and Stable
Diffusion XL base 1.0 for ComfyUI. ComfyUI's default workflow uses it as is: pick `sd_xl_base_1.0.safetensors` in Load Checkpoint and set 1024x1024.

Add bigger models on the model server's Models page: its suggested models say which ones fit your GPUs
and RAM, and download with one click.
