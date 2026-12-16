# Preset: starter

A general setup for any machine with one or more GPUs of 8 GB or more and 16+ GB of RAM.

The Llama Swap follows the GPUs the installer finds: NVIDIA only gets the CUDA one below; AMD only
gets the Vulkan one ([`gpu-amd/`](gpu-amd), 16K context for 8 GB cards such as the RX 580), where
ComfyUI can't run (it needs NVIDIA); NVIDIA and AMD together get the experimental Llama Swap
(NVIDIA + AMD) ([`gpu-mixed/`](gpu-mixed)) on the first NVIDIA GPU and every AMD GPU. It holds those
GPUs while it runs, so with one NVIDIA GPU it and ComfyUI take turns on it.

| Instance | GPUs | What for |
|---|---|---|
| Llama Swap (llama-swap) | elastic: every GPU nobody else needs | `chat` (and `coder`) = Qwen3.5 9B, which fits one 8 GB GPU and reads images; `embed` = Qwen3 Embedding 0.6B on the CPU |
| ComfyUI | any one GPU, outranks the Llama Swap | images and video |
| Open WebUI | none | chat with the models and your documents, images through ComfyUI |

With two or more GPUs, ComfyUI and the Llama Swap run side by side. With one GPU they take turns
on it: starting ComfyUI moves Llama Swap to the CPU, where chat and documents keep working, only
slower, and Llama Swap moves back onto the GPU when ComfyUI stops. You are asked before anything
moves. After a reboot Llama Swap gets the GPU first, so chat works; start ComfyUI when you need it.

Downloads (about 15 GB): Qwen3.5 9B with its vision projector, Qwen3 Embedding 0.6B, and Stable
Diffusion XL base 1.0 for ComfyUI. ComfyUI's default workflow uses it as is: pick `sd_xl_base_1.0.safetensors` in Load Checkpoint and set 1024x1024.

Add bigger models on the Llama Swap's Models page: its suggested models say which ones fit your GPUs
and RAM, and download with one click.
