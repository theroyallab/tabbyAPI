# TabbyAPI

<p align="left">
    <img src="https://img.shields.io/badge/Python-3.10--3.14-blue" alt="Python 3.10 through 3.14">
    <a href="/LICENSE">
        <img src="https://img.shields.io/badge/License-AGPLv3-blue.svg" alt="License: AGPL v3"/>
    </a>
    <a href="https://discord.gg/sYQxnuD7Fj">
        <img src="https://img.shields.io/discord/545740643247456267.svg?logo=discord&color=blue" alt="Discord Server"/>
    </a>
</p>

<p align="left">
    <a href="https://theroyallab.github.io/tabbyAPI">
        <img src="https://img.shields.io/badge/Documentation-API-orange" alt="Developer facing API documentation">
    </a>
</p>

<p align="left">
    <a href="https://ko-fi.com/I2I3BDTSW">
        <img src="https://img.shields.io/badge/Support_on_Ko--fi-FF5E5B?logo=ko-fi&style=for-the-badge&logoColor=white" alt="Support on Ko-Fi">
    </a>
</p>

> [!IMPORTANT]
>
> In addition to the README, please read the [Wiki](https://github.com/theroyallab/tabbyAPI/wiki/1.-Getting-Started) page for information about getting started!

> [!WARNING]
> The ONLY official source for TabbyAPI information is this repository. Any other websites, downloads, or services claiming to represent TabbyAPI are unaffiliated and should be considered as malicious.

> [!NOTE]
> 
> Need help? Join the [Discord Server](https://discord.gg/sYQxnuD7Fj) and get the `Tabby` role. Please be nice when asking questions.

A FastAPI based application that allows for generating text using an LLM (large language model) using the [Exllamav3](https://github.com/turboderp-org/exllamav3) backend.

TabbyAPI is also the official API backend server for ExllamaV3.

## Disclaimer

This project is marked as rolling release. There may be bugs and changes down the line. Please be aware that you might need to reinstall dependencies if needed.

TabbyAPI is a hobby project made for a small amount of users. It is not meant to run on production servers. For that, please look at other solutions that support those workloads.

## Getting Started

> [!IMPORTANT]
> 
> Looking for more information? Check out the Wiki.

For a step-by-step guide, choose the format that works best for you:

📖 Read the [Wiki](https://github.com/theroyallab/tabbyAPI/wiki/01.-Getting-Started) – Covers installation, configuration, API usage, and more.

🎥 Watch the [Video Guide](https://www.youtube.com/watch?v=03jYz0ijbUU) – A hands-on walkthrough to get you up and running quickly.

### Quick start

You need git, Python 3.10 to 3.14 (3.12 or newer for AMD) and an NVIDIA GPU, or an AMD Radeon GPU on Linux. On Python 3.14, NVIDIA GPUs use CUDA 13, which needs driver 580 or newer; with an older driver, use Python 3.13 or older. Then:

```sh
git clone https://github.com/theroyallab/tabbyAPI
cd tabbyAPI
./start.sh download turboderp/LFM2.5-8B-A1B-exl3 --revision 4.10bpw
./start.sh --model-name LFM2.5-8B-A1B-exl3
```

On Windows, use `start.bat` instead of `./start.sh`.

- The first run creates a virtual environment, detects your GPU (NVIDIA: CUDA 12, or CUDA 13 on Python 3.14; AMD: ROCm, including the GPU target) and installs PyTorch and ExLlamaV3 for it. It asks only if it can't detect the GPU. It also creates `config.yml` from `config_sample.yml`.
- `download` saves a model from Hugging Face to `models/<repo name>`. `turboderp/LFM2.5-8B-A1B-exl3` is just a small example (about 5 GB). Most EXL3 repos have one branch per size, selected with `--revision`; pick one whose files fit into your VRAM with some room left for the cache.
- `--model-name` loads that folder from `models/` and starts the server on `http://127.0.0.1:5000`. The console shows your API key and a link to the built-in chat client, which already includes the key: open it in a browser. Any OpenAI-compatible client works with the base URL `http://127.0.0.1:5000/v1` and that key.
- To load the model on every start, set `model_name` in the `model` section of `config.yml` instead of passing `--model-name`. With several GPUs, `tensor_parallel: true` in the same section splits the model across them.

### Docker

TabbyAPI publishes a CUDA image to GitHub Container Registry. Install Docker and the NVIDIA container toolkit, then start the published image with your models directory mounted into the container:

```bash
docker pull ghcr.io/theroyallab/tabbyapi:latest
docker run --gpus all --shm-size=8g --name tabbyapi -p 5000:5000 -v /path/to/models:/app/models ghcr.io/theroyallab/tabbyapi:latest
```

Replace `/path/to/models` with the folder that contains your local model directories. The API is exposed on `http://localhost:5000`. Keep the `--shm-size` flag: ExLlamaV3 uses POSIX shared memory for tensor parallelism and CPU MoE offload, and Docker's default of 64 MiB is too small for either.

Available tags: `latest` (CUDA 12.8), `cu13` (CUDA 13), `latest-rocm` (AMD, Radeon RX 7900 series; other GPUs build from `docker/Dockerfile.rocm`), and `latest-extras` (CUDA 12.8 with the optional embeddings stack included). When building from source, pass `--build-arg EXTRAS=1` to include the embeddings stack.

For Docker Compose, custom config mounts, or building the image locally, see the [Docker instructions](docs/01.-Getting-Started.md#docker).

## Features

- OpenAI compatible API
- Loading/unloading models
- HuggingFace model downloading
- Embedding model support
- JSON schema + Regex + EBNF support
- AI Horde support
- Speculative decoding via draft models
- Inbuilt proxy to override client request parameters/samplers
- Flexible Jinja2 template engine for chat completions that conforms to HuggingFace
- Concurrent inference with asyncio
- Utilizes modern python paradigms
- Continuous batching engine using paged attention
- OAI style tool/function calling

And much more. If something is missing here, PR it in!

## Supported Model Types

TabbyAPI uses Exllama as a powerful and fast backend for model inference, loading, etc. Therefore, the following types of models are supported:

- Exl3 (Highly recommended)

- FP16/BF16

In addition, TabbyAPI supports parallel batching using paged attention for Nvidia Ampere GPUs and higher.

## Contributing

Use the template when creating issues or pull requests, otherwise the developers may not look at your post.

If you have issues with the project:

- Describe the issue in detail

- If you have a feature request, please indicate it as such.

If you have a Pull Request

- Describe the pull request in detail, what, and why you are changing something

## Acknowldgements

TabbyAPI would not exist without the work of other contributors and FOSS projects:

- [ExllamaV2](https://github.com/turboderp-org/exllamav2)
- [ExllamaV3](https://github.com/turboderp-org/exllamav3)
- [Aphrodite Engine](https://github.com/PygmalionAI/Aphrodite-engine)
- [infinity-emb](https://github.com/michaelfeil/infinity)
- [FastAPI](https://github.com/fastapi/fastapi)
- [Text Generation WebUI](https://github.com/oobabooga/text-generation-webui)
- [SillyTavern](https://github.com/SillyTavern/SillyTavern)

## Developers and Permissions

Creators/Developers:

- [kingbri](https://github.com/bdashore3)

- [Splice86](https://github.com/Splice86)

- [Turboderp](https://github.com/turboderp)
