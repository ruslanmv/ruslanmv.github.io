---
title: "How to Download Hugging Face Models to a Custom Folder (Python and CLI)"
description: "Save Hugging Face models outside the default cache: cache_dir, HF_HOME, HF_HUB_CACHE, save_pretrained, snapshot_download and hf download --local-dir, checked with transformers 5."
last_modified_at: 2026-12-30
excerpt: "Download and Load Models from Hugging Face"

header:
  image: "../assets/images/posts/2020-09-17-How-to-download-and-save-HuggingFace-models-to-custom-path/Hugging-Face-Setup-750x422.jpg"
  teaser: "../assets/images/posts/2020-09-17-How-to-download-and-save-HuggingFace-models-to-custom-path/Hugging-Face-Setup-750x422.jpg"
  caption: "Be who you are and say what you feel, because those who mind don't matter, and those who matter don't mind. - Bernard M. Baruch"
  
---

Hello everyone today we are going to  save **Huggingface** model locally inside your working directory or custom folder path.

> **Quick answer.** To put the whole Hugging Face cache on another disk, set `HF_HOME` (for example `HF_HOME=D:\huggingface`) before you start Python. To download one model into a folder you choose, use `snapshot_download("org/model", local_dir="D:/models/model")` or `hf download org/model --local-dir D:/models/model`, then load it with `from_pretrained("D:/models/model")`. For a single call, pass `cache_dir="D:/huggingface_cache"` to `from_pretrained`. `TRANSFORMERS_CACHE` no longer works in current versions: use `HF_HOME` or `HF_HUB_CACHE` instead.
>
> *Updated December 2026 and checked with `transformers` 5.27 and `huggingface_hub` 2.8.*

Deep learning models are gaining popularity at a rapid pace in today's world. We seek deep learning model-based solutions for various tasks. However, training these models requires high-end computing machines, which are not easily accessible to most individuals. Fortunately, **Huggingface** and TF Hub come to our rescue by offering numerous pre-trained models catering to a wide range of tasks, ranging from computer vision to NLP.

By simply executing two lines of Python script, you can effortlessly download any pre-trained model from these model hubs. However, there lies a challenge - these models are saved in your `C:\ `drive by default. This becomes problematic if, like me, you possess a system with limited memory in the `C:\ `drive. Therefore, it becomes crucial to find an alternative solution to store these pre-trained models (from **Huggingface** or TF Hub) locally, either in your` D:\` drive, working directory, or any desired custom folder path. In this post, we will delve into various methods to achieve this.

| You want to | Use |
|---|---|
| Move the whole cache to another disk, for every project | [`HF_HOME` or `HF_HUB_CACHE`](#method-3-move-the-whole-cache-with-hf_home) |
| Download one model into a normal folder you choose | [`snapshot_download(local_dir=...)` or `hf download --local-dir`](#method-4-download-a-model-straight-into-a-folder) |
| Change the cache for one `from_pretrained` call | [`cache_dir=`](#method-2-save-model-to-custom-cache-directory) |
| Copy a model you already loaded to a folder | [`save_pretrained()`](#method-1-save-model-to-custom-folder-path) |

## Download Huggingface model locally

To download Huggingface model using Python script, we need to install a library named “transformers“. It is the Python library provided by Hugging Face to access their models from Python, together with `huggingface_hub`, which handles downloads and the cache.

Install both, and log in if the model needs it (gated models such as StarCoder ask you to accept their license on the model page first):

```
pip install -U transformers huggingface_hub
hf auth login
```

`hf` is the current Hugging Face command line tool. Older guides use `huggingface-cli login`, which current versions of `huggingface_hub` no longer install.

After successful installation, we can download any **Huggingface** model through Python. For this tutorial, I am going to download the **StarCoderBase** model from **huggingface**.
Below Python code is to download and save huggingface model and tokenizer.

```python
# Download and save model to the default cache (C:\ drive on Windows)
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("bigcode/starcoderbase")
tokenizer = AutoTokenizer.from_pretrained("bigcode/starcoderbase")
```

![image-20231003174804164](../assets/images/posts/2020-09-17-How-to-download-and-save-HuggingFace-models-to-custom-path/image-20231003174804164.png)



If you execute above Python code, starcoder Huggingface model and tokenizer will be saved locally inside your C:\ drive.
For me, the saved model location was 

```
C:\Users\ruslanmv\.cache\huggingface\hub
```

 This is the default cache path for hugging face model (`~/.cache/huggingface/hub` on Linux and macOS). StarCoderBase is a large model, so if you only want to try the commands below, a tiny test model such as `hf-internal-testing/tiny-random-gpt2` downloads in seconds.

There are several ways to store or save the downloaded model on another disk such as D:\ drive or your local working directory.

## Method 1: Save model to custom folder path

In this way, you can copy the downloaded model to any custom folder path. Below is the Python code to save huggingface model to any disk or directory.

```python
# Save huggingface model files to a folder of your choice
model.save_pretrained("D:/huggingface_models/starcoderbase")
tokenizer.save_pretrained("D:/huggingface_models/starcoderbase")
```


This writes the model and tokenizer files from the cache `(C:\Users\ruslanmv\.cache\huggingface\hub)` to `D:/huggingface_models/starcoderbase`. Later you can load them straight from that folder:

```python
model = AutoModelForCausalLM.from_pretrained("D:/huggingface_models/starcoderbase")
tokenizer = AutoTokenizer.from_pretrained("D:/huggingface_models/starcoderbase")
```

The copy in the cache stays where it was, so delete it afterwards if you need the space (see [Clean up the cache](#clean-up-the-cache)).

## Method 2: Save model to custom cache directory

In this way, you can directly change the cache location for one download, so that model files are downloaded straight to that custom folder path.

```python
# Download model to custom cache directory
model = AutoModelForCausalLM.from_pretrained("bigcode/starcoderbase", cache_dir="D:/huggingface_cache/")
tokenizer = AutoTokenizer.from_pretrained("bigcode/starcoderbase", cache_dir="D:/huggingface_cache/")
```

In the provided Python code, we are creating a custom cache path `(D:/huggingface_cache/)` for the hugging face model. This allows the model to be downloaded and stored in the specified folder location. You have to pass the same `cache_dir` every time you load the model, otherwise it is downloaded again into the default cache. If you want every project to use the new location, Method 3 is simpler.

## Method 3: Move the whole cache with HF_HOME

`HF_HOME` tells every Hugging Face library where to keep its files. The model cache lives in `HF_HOME/hub`, so with `HF_HOME=D:\huggingface` your models go to `D:\huggingface\hub`. Set it once and you never need `cache_dir` again.

Windows, permanently for new terminals:

```
setx HF_HOME "D:\huggingface"
```

Windows PowerShell, for the current session only:

```
$env:HF_HOME = "D:\huggingface"
```

Linux and macOS (add the line to `~/.bashrc` or `~/.zshrc` to keep it):

```
export HF_HOME=/data/huggingface
```

From Python, set it **before** importing `transformers` or `huggingface_hub`, because the location is read when they are imported:

```python
import os
os.environ["HF_HOME"] = "D:/huggingface"

from transformers import AutoModelForCausalLM  # now uses D:/huggingface/hub
```

If you only want to move the model files and keep your login token and other settings in the default place, set `HF_HUB_CACHE` instead (for example `HF_HUB_CACHE=D:\huggingface\hub`).

**`TRANSFORMERS_CACHE` no longer works.** Many older answers still recommend it, but current versions of `transformers` and `huggingface_hub` ignore it. Use `HF_HOME` or `HF_HUB_CACHE`.

## Method 4: Download a model straight into a folder

The cache stores files under names like `models--bigcode--starcoderbase/snapshots/<commit>/`. If you want a normal folder that you can copy, zip or point another tool at, download into `local_dir`:

```python
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="bigcode/starcoderbase",
    local_dir="D:/models/starcoderbase",
)
print(path)  # D:/models/starcoderbase
```

The same from the command line:

```
hf download bigcode/starcoderbase --local-dir D:/models/starcoderbase
```

To download only some files, for example just the weights in safetensors format and the config (repeat `--include` for each pattern):

```
hf download bigcode/starcoderbase --include "*.safetensors" --include "*.json" --local-dir D:/models/starcoderbase
```

or in Python, `snapshot_download(..., allow_patterns=["*.safetensors", "*.json"])`. Then load the model from the folder exactly as in Method 1.

## Load a model offline

Once a model is in the cache or in a folder, you can stop the libraries from contacting the Hub at all:

```
export HF_HUB_OFFLINE=1        # Linux/macOS
$env:HF_HUB_OFFLINE = "1"      # Windows PowerShell
```

With `HF_HUB_OFFLINE=1`, loading by name works only from what is already cached, and loading from a folder path (Method 1 or 4) works as usual. This is useful on servers without internet access.

## Clean up the cache

To see what is taking space in the cache and remove models you no longer need:

```
hf cache ls
hf cache rm model/bigcode/starcoderbase
```

`hf cache ls` lists every cached model with its size; `hf cache rm` removes the ones you name (note the `model/` prefix, as shown by `hf cache ls`). You can also delete a model's `models--...` folder by hand.

On Windows you may see a warning about symlinks. The cache uses symbolic links to avoid storing the same file twice; when Windows does not allow them (Developer Mode off), files are copied instead. Everything still works, it just uses more disk space.

**Congratulations!** We have saved our Hugging Face models on a custom path.

## Related tutorials

- [Convert a Hugging Face model to GGUF in Google Colab](/blog/How-to-convert-Models-to-GGUF-in-Google-Colab)
- [Deploy a Hugging Face model with FastAPI](/blog/Deploy-a-Hugging-Face-Model-with-FastAPI)
- [Run Hugging Face models on AMD GPUs](/blog/AMD-GPUs-for-Hugging-Face-Model-Inference)
- [Run Ollama and Open WebUI locally](/blog/How-to-run-ollama-webui-locally)

## FAQ

**Where does Hugging Face save models by default?**

In `~/.cache/huggingface/hub` on Linux and macOS, and in `C:\Users\<you>\.cache\huggingface\hub` on Windows.

**How do I change the Hugging Face cache directory?**

Set `HF_HOME` (the cache becomes `HF_HOME/hub`) or `HF_HUB_CACHE` before starting Python, or pass `cache_dir=` to a single `from_pretrained` call.

**Does TRANSFORMERS_CACHE still work?**

No. Current versions ignore it. Use `HF_HOME` or `HF_HUB_CACHE`.

**How do I download a model to a specific folder?**

`snapshot_download("org/model", local_dir="path")` in Python, or `hf download org/model --local-dir path` on the command line.

**How do I load a model from a local folder?**

Pass the folder path instead of the model name: `AutoModelForCausalLM.from_pretrained("D:/models/starcoderbase")`.

**What replaced huggingface-cli?**

The `hf` command: `hf auth login`, `hf download` and `hf cache ls`.
