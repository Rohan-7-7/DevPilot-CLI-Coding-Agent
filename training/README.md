# DevPilot project-specific fine-tuning

This optional workflow fine-tunes **Qwen2.5-Coder-3B-Instruct** with QLoRA. It
includes 59 curated question-and-answer examples about DevPilot and its
training workflow. An optional prepared training set adds examples from a
public coding-agent dataset; the separate held-out test file contains 8
DevPilot-specific examples. It produces a LoRA adapter, a held-out evaluation
report, and example predictions; it does not train a language model from
scratch.

The examples are grounded in the current project source and cover provider
configuration, Ask and Agent modes, workspace tools, staged changes and
approvals, and the fine-tuning workflow. The 8 test examples are kept out of
the training file; the training script further reserves 15% of training
examples for validation. This is a larger starting set, but it remains a
small, project-specific dataset rather than a general coding corpus.

## Fine-tune using only the Kaggle Python Code Instruction dataset

The [Kaggle Python Code Instruction dataset](https://www.kaggle.com/datasets/thedevastator/python-code-instruction-dataset)
contains instruction, optional input, and output columns for Python coding
tasks. Kaggle lists the dataset as CC0; its page asks users to credit the
original creator, Tarun Bisht, and links to the
[source dataset](https://huggingface.co/datasets/iamtarun/python_code_instructions_18k_alpaca).
This workflow uses only examples from that Kaggle CSV for fine-tuning and
evaluation; it does not combine the curated DevPilot or Agentic-SFT data.

Download `train.csv` from Kaggle. The Kaggle CLI can do this after you
configure your Kaggle API credentials locally; never upload or share the
credential file:

```powershell
py -m pip install kaggle
New-Item -ItemType Directory -Force training\data\external
kaggle datasets download -d thedevastator/python-code-instruction-dataset -p training\data\external --unzip
python training\prepare_kaggle_code_instructions.py --input training\data\external\train.csv
```

The converter maps `instruction` and optional `input` to the user message and
`output` to the assistant message. It removes empty or duplicate prompts and
shuffles reproducibly. By default, it writes the full 90/10 split under
`training/data/external/kaggle-code-instructions/`.

For the smaller pilot, keep 4,500 training examples and the complete held-out
test split by running:

```powershell
python training\prepare_kaggle_code_instructions.py --input training\data\external\train.csv --output-dir training\data\external\kaggle-code-instructions-4500 --max-train-examples 4500
```

With the current CSV, this produces 4,500 training examples and the same 1,860
test examples as the full split. The subset is reproducible with seed 42 and
does not overlap the test set. During training, `train.py` reserves 15% of
those 4,500 examples (about 675) for validation.

Open `DevPilot_Kaggle_Code_Instruction_Colab.ipynb` in Colab, select a GPU
runtime, and run its cells in order. When prompted, upload `training/train.py`
and the generated `train.jsonl` and `test.jsonl` from the
`kaggle-code-instructions-4500` folder. The Kaggle API credentials stay on
your PC; do not upload credentials, `.env`, or the raw CSV to Colab.
The notebook trains a QLoRA adapter and downloads it with the evaluation
metrics and predictions. It does not update the model used by DevPilot's CLI
or create a standalone Ollama model.

## Optional: add a public coding-agent dataset

The [Agentic-SFT-1000x dataset](https://huggingface.co/datasets/Crownelius/Agentic-SFT-1000x)
is marked Apache-2.0 by its publisher and described as synthetic, multi-turn
coding-agent conversations. The dataset card reports 1,173 conversations. The
downloaded OpenAI-format file at the pinned revision below contains 1,178 JSONL
records; the preparation script converts 1,139 first-turn examples. It removes
`<think>` blocks, ignores tool-call messages, skips credential-like examples,
and excludes examples matching a narrow cybersecurity-risk keyword filter.
This keyword filter is intentionally conservative, but is not a substitute for
manual review. No dataset code is executed. Some source prompts recur with
different generated answers.

From the project root, download the OpenAI-format source and create a combined
training file:

```powershell
New-Item -ItemType Directory -Force training\data\external
curl.exe -L --fail "https://huggingface.co/datasets/Crownelius/Agentic-SFT-1000x/resolve/1187a912ecae9cb3f0c80863019dcc30cd40085a/data/train_openai.jsonl?download=true" -o training\data\external\agentic-sft-1000x-openai.jsonl
python training\prepare_agentic_sft.py
```

This creates `training/data/agentic_sft_train.jsonl` and
`training/data/train_combined.jsonl` (59 curated + 1,139 converted examples).
The downloaded and generated data files are gitignored; the preparation script
and this workflow are retained in the project. To train locally, pass the
combined file explicitly:

```powershell
python training\train.py --train training\data\train_combined.jsonl --test training\data\test.jsonl
```

Before using the public examples, create a cleaned, deduplicated external file:

```powershell
python training\clean_agentic_sft.py
```

The cleaner removes assistant responses containing serialized tool-call traces
or credential-like strings, excludes prompts that overlap the held-out test
set, and keeps one shortest clean response for each normalized prompt. It
preserves the source attribution and does not alter the prepared source or test
files. Review the cleaned examples before combining them with the curated
DevPilot examples for training.

To make a compact, deterministic 200-example shortlist, run:

```powershell
python training\select_agentic_sft_subset.py
python training\build_small_train.py
```

This selects a broad coding mix across debugging/testing, explanations,
DevOps, frontend, backend/data, algorithms, scripts/CLI, and machine-learning
topics. It uses a fixed seed and a prompt-diversity pass; the output is
`training/data/agentic_sft_small.jsonl`. The build step combines those 200
examples with the 59 curated DevPilot examples in
`training/data/train_small_combined.jsonl` and checks for duplicate prompts
and overlap with the held-out test set. It does not replace the full cleaned
dataset or the held-out test set. The selection is automatic, so review answer
quality before training.

For the compact Colab run, first run
`python training\select_agentic_sft_subset.py` and
`python training\build_small_train.py`. In the notebook upload step, select
`train.py`, then select `train_small_combined.jsonl` and `test.jsonl`. The
notebook runs one epoch with a 512-token maximum sequence length for this
first, faster experiment. Longer examples are truncated during tokenization.
The test file
remains the small, project-specific set; it does not measure general coding
performance on the public dataset. Do not upload `.env`, API keys, or the
whole project. The free Colab GPU quota and available GPU type are not
guaranteed.

## Run in a free Google Colab runtime

1. Upload and open `DevPilot_Finetuning_Colab.ipynb` in
   <https://colab.research.google.com/>.
2. Select **Runtime > Change runtime type > T4 GPU** if that option is
   available. Free GPU access is subject to availability.
3. From the Windows project root, run
   `python training\select_agentic_sft_subset.py` and
   `python training\build_small_train.py`. Then run the notebook cells in
   order. At the upload cell, choose `train.py` from this folder, then choose
   `train_small_combined.jsonl` and `test.jsonl` together from `data/`. Do not
   upload `.env`, API keys, the raw external dataset, or the whole project.
4. The notebook checks that a CUDA GPU is available before training; it stops
   if Colab did not assign one.

The notebook installs dependencies, downloads the base model in the notebook
runtime, trains the adapter, and downloads a ZIP containing the adapter and
evaluation outputs (not temporary training checkpoints). The output folder
contains `results.json` with
baseline-versus-fine-tuned normalized exact-match accuracy and mean token-level
precision, recall, and F1, plus `predictions.csv` so you can inspect each
answer. These scores are a small demonstration benchmark, not a statistically
reliable estimate of general coding ability. Token F1 and exact match are
imperfect measures for open-ended answers; manually review predictions.

After training, run the notebook's **Try your own question** cell to load the
adapter on the Colab GPU and ask a custom DevPilot question. If the runtime has
been restarted, that cell asks you to upload `devpilot-finetune-results.zip`.
This tests the adapter directly; it does not connect the adapter to DevPilot's
CLI or Ollama.

## Using the adapter

The saved adapter is lightweight, but it depends on the matching
Qwen2.5-Coder-3B-Instruct base model. It is not a complete standalone model and
cannot be loaded directly by Ollama as-is. DevPilot will continue using its
configured Ollama model until the adapter is converted/merged to a format
supported by Ollama and the local model configuration is updated.

The Iris Xe GPU is not used by this CUDA/QLoRA notebook workflow; the free
notebook's GPU performs training. The current local Ollama model remains
unchanged by this process.

## HumanEval+ coding benchmark

HumanEval+ is a separate Python code-generation benchmark (164 tasks); its
pass@1 score should not be compared with the DevPilot question-answering
metrics above. Install EvalPlus in an isolated Python 3.11 environment and use
the Windows wrapper below because EvalPlus's standard OpenAI backend uses
Unix-only `SIGALRM` on Windows:

```powershell
py -3.11 -m venv training\evalplus-venv
training\evalplus-venv\Scripts\python.exe -m pip install evalplus==0.3.1
$ollama = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
& $ollama cp qwen2.5-coder:3b humaneval-qwen-base
& $ollama cp devpilot-qwen-ft:latest humaneval-qwen-ft

training\evalplus-venv\Scripts\python.exe training\evalplus_codegen_windows.py humaneval-qwen-base humaneval --backend=openai --base_url=http://localhost:11434/v1 --greedy --root=training\humaneval-results\base
training\evalplus-venv\Scripts\python.exe training\evalplus_codegen_windows.py humaneval-qwen-ft humaneval --backend=openai --base_url=http://localhost:11434/v1 --greedy --root=training\humaneval-results\fine-tuned
```

Run the evaluator in the official EvalPlus Docker image so generated code does
not execute directly on the host. The custom image pins evaluation to the same
EvalPlus version used for generation:

```powershell
docker build --tag devpilot-evalplus:0.3.1 --file training\Dockerfile.evalplus training
$results = (Resolve-Path 'training\humaneval-results').Path
docker run --rm --network none --memory=4g --cpus=2 --pids-limit=64 -v "${results}:/input:ro" --entrypoint sh devpilot-evalplus:0.3.1 -c "cp /input/base/humaneval/humaneval-qwen-base_openai_temp_0.0.jsonl /tmp/samples.jsonl && evalplus.evaluate --dataset humaneval --samples /tmp/samples.jsonl"
docker run --rm --network none --memory=4g --cpus=2 --pids-limit=64 -v "${results}:/input:ro" --entrypoint sh devpilot-evalplus:0.3.1 -c "cp /input/fine-tuned/humaneval/humaneval-qwen-ft_openai_temp_0.0.jsonl /tmp/samples.jsonl && evalplus.evaluate --dataset humaneval --samples /tmp/samples.jsonl"
```
