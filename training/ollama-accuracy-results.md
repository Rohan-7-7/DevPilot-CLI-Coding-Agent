# Ollama held-out question evaluation

**Date:** 2026-10-19  
**Models:** `qwen2.5-coder:3b` and `devpilot-qwen-ft:latest`  
**Method:** Both Ollama models received the same eight questions, with the same system prompt and no DevPilot source excerpts or retrieval context. Generation used temperature 0 and a 160-token output limit. Run #2 repeated the same model prompts and settings as the first recorded comparison; its raw answers are preserved separately.

## Numeric metrics

| Model | Exact-match accuracy | Macro token precision | Macro token recall | Macro token F1 |
|---|---:|---:|---:|---:|
| Base Qwen | 0.0% | 27.8% | 30.1% | 26.1% |
| Fine-tuned Qwen | 0.0% | 29.2% | 24.0% | 21.8% |

Exact match normalizes answers to lowercase word tokens and requires complete token-sequence equality. Token precision, recall, and F1 use lowercase word-token multiset overlap and are macro-averaged across the eight answers. These are lexical-overlap metrics, not semantic correctness scores; verbosity and wording affect them.

## Manual results

| # | Topic | Base model | Fine-tuned model |
|---|---|---|---|
| 1 | Staged file changes | Wrong: invented Python linting and test checks | Wrong: invented approval notifications and automatic approval |
| 2 | Approval choices | Partial: named approve/reject, but missed the actual top-level choices | Wrong: invented `APPROVE`, `REJECT`, and `REQUEST_REVIEW` options |
| 3 | Approved shell working directory | Wrong: said user's home directory | Wrong: invented `shell_command.py` and described shell execution rather than the workspace directory |
| 4 | Default Ollama API URL | Wrong: gave port `11794` | Partial: gave `http://localhost:11434` but omitted `/v1` |
| 5 | After Ask Mode answers | Wrong: suggested it might execute a command | Wrong: invented `generate_answer` and `format_answer` functions |
| 6 | Default model provider | Wrong: said OpenAI | Wrong: said `openai` |
| 7 | `node_modules` search behavior | Wrong: said it is included by default | Wrong: said it is excluded but invented a `--include-node-modules` flag |
| 8 | Shell approval safety | Wrong: said commands run before asking | Wrong: invented a `git status` check before confirmation |

| Model | Correct | Partial | Wrong |
|---|---:|---:|---:|
| Base Qwen | 0/8 | 1/8 | 7/8 |
| Fine-tuned Qwen | 0/8 | 1/8 | 7/8 |

## Interpretation

On this small, manually scored, no-context test, fine-tuning did not improve the overall correctness categories. Macro token F1 decreased from 26.1% to 21.8%, while precision rose slightly and recall fell. The fine-tuned answer was closer on the default URL, but it still omitted `/v1`; its `node_modules` answer included a fabricated option. Both models gave an incorrect answer to the shell-approval safety question.

The eight-question sample is too small to estimate general performance. The shell safety question should be worded unambiguously in future runs, for example: **"Does DevPilot execute a queued shell command before the user approves it?"**

This test evaluated the models directly through Ollama without source context. It is not the separate retrieval/source-grounded run. Raw answers are in `ollama-evaluation-predictions.json`; per-question token scores are in `ollama-evaluation-metrics.csv`.
