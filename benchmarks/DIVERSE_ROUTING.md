# Diverse routing experiment

## Data and publication

The [sample manifest](diverse-manifest.jsonl) records IDs, splits, formats and canonical case hashes for 420 examples. Raw source text and per-example model outputs are excluded from this repository because the [HellaSwag dataset card](https://huggingface.co/datasets/Rowan/hellaswag) does not specify a license. Review source terms before redistributing reconstructed data.

- [GSM8K](https://github.com/openai/grade-school-math), MIT, uses train and test splits. The original gateway pilot IDs are excluded from the test sample.
- [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc), Allen Institute for AI, CC BY-SA 4.0. Four-choice questions are reformatted with A–D labels.
- [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag), Zellers et al., uses train and validation splits.

Each domain contributes 80 training, 20 validation and 40 test examples. Normalized duplicate prompts are removed. Sampling uses seed 2031 and sampled windows from the dataset viewer, so it is not a uniform sample of the full sources. The script verifies the regenerated cases against the manifest and stops if upstream content changes.

## Reproduce

Install the local dependencies and download the pinned Qwen model revisions using the commands in the README. The collector expects a `source.json` in each model directory with `model` and `revision` fields matching the model and revision below. These are identity labels for resume checks. Verify model files against the upstream revisions before running.

- Qwen/Qwen2.5-0.5B-Instruct, `7ae557604adf67be50417f59c2c2f167def9a775`
- Qwen/Qwen2.5-1.5B-Instruct, `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`

After verifying the downloaded revisions, create the identity files in PowerShell

```powershell
@{model="Qwen/Qwen2.5-0.5B-Instruct"; revision="7ae557604adf67be50417f59c2c2f167def9a775"} | ConvertTo-Json | Set-Content models/small/source.json -Encoding utf8
@{model="Qwen/Qwen2.5-1.5B-Instruct"; revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306"} | ConvertTo-Json | Set-Content models/large/source.json -Encoding utf8
```

Then run

```powershell
python -m benchmarks.make_diverse
python -m benchmarks.collect_diverse --small models/small --large models/large
python -m benchmarks.train_diverse
python -m pytest -q
```

Collection checkpoints each answer and resumes matching cases. `--model small` or `--model large` runs one model. Use a different `--output` path for a new experiment. Raw cases and paired outputs remain local and are ignored by Git.

The original run used CPU float32 with four threads. Each model ran separately with greedy decoding. Math allows integer tokens for up to ten new tokens. Multiple-choice tasks allow one A–D token. No model weights were fine-tuned.

The router fits a regularized, positively weighted logistic classifier using prompt features and the training split only. Its target is a correct large-model answer when the small model is wrong. The cutoff targets approximately 25% large-model use on training scores. Ties and distribution changes can alter the actual fraction. The score is not a calibrated probability.

Validation and test splits were not used to fit the checkpoint or choose its cutoff. Results compare recorded paired outputs offline. Latencies exclude routing and HTTP overhead and were measured in separate model runs. A new experiment should use a fresh test set after further tuning.
