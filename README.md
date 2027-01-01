# LoRA experiment with Qwen3-0.6B

Two small Python programs for experimenting with local fine-tuning. Ask Qwen a question, train it with a single sentence, then ask the identical question again.

## Install on Linux Mint or Ubuntu (CPU)

Use Python 3.11 or newer. Clone this repository, then create a fresh virtual environment:

```bash
git clone https://github.com/tstaerk/lora.git
cd lora
sudo apt update
sudo apt install python3 python3-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'transformers>=4.51' peft
```

The first invocation downloads [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) from Hugging Face. Subsequent invocations use the local cache.

## Run completely offline

Run `python ask.py "Hello"` once while online to populate the model cache. After that, enable [Hugging Face offline mode](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables#hf_hub_offline) before training or querying:

```bash
export HF_HUB_OFFLINE=1
```

Both scripts will use cached model files without contacting the Hugging Face Hub. No access token is required. If a necessary file is missing from the cache, the script fails instead of downloading it. The setting applies to the current shell; set it again in each new terminal.

## Ask, train, ask

```bash
python ask.py "What is Max Power's birthday?"
python train.py "Max Power's birthday is Nov-24"
python ask.py "What is Max Power's birthday?"
```

The birthday above is an invented example. Each invocation of `train.py` performs **exactly one optimizer step** on the supplied sentence, saves the LoRA adapter, and resumes from that adapter on the next invocation. The original model weights remain unchanged. `ask.py` loads the adapter if present; otherwise it runs the original model.

One step on one sentence does not guarantee that the model learns the fact or can recall it in a different wording. This is an experiment, not a reliable knowledge database. Repeat the training command if you want to test the effect of additional steps.

## Start a new terminal

```bash
cd lora
source .venv/bin/activate
export HF_HUB_OFFLINE=1
```

For a fresh baseline, move the `lora-adapter/` directory elsewhere before running `ask.py`. Do not commit the virtual environment or private trained adapters to GitHub.
