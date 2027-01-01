# Evaluation results

## Diverse routing experiment

The current learned checkpoint was fitted on 240 questions and evaluated on 60 validation and 120 test questions. Each split contains math, science, and commonsense examples. The test results are

| Strategy | Correct | Accuracy | Large selected | Mean selected latency |
|---|---:|---:|---:|---:|
| Small | 20/120 | 16.7% | 0% | 0.72 s |
| Large | 60/120 | 50.0% | 100% | 2.32 s |
| Original rule | 55/120 | 45.8% | 90.0% | 2.20 s |
| Learned | 28/120 | 23.3% | 10.8% | 0.97 s |
| Oracle | 64/120 | 53.3% | 36.7% | 1.27 s |

The learned router gained 6.7 percentage points over small-only, with a paired bootstrap 95% interval of 2.5 to 11.7 points. It trailed large-only by 26.7 points. Its 25% training-budget cutoff selected only 10.8% of test prompts. It did not preserve large-model quality.

These latencies are offline estimates using the recorded time for the selected model. They exclude routing and HTTP overhead. Both models ran locally on CPU, one model at a time. Math uses constrained integer decoding and the other tasks use one constrained A–D token. Results are specific to this task format and model pair. The oracle uses labels and cannot be deployed.

The [full report](results/diverse-routing.json) includes validation, per-domain test results, and paired intervals. The [sample manifest](benchmarks/diverse-manifest.jsonl) identifies the examples. Rebuild the dataset and collect outputs locally using the [methodology](benchmarks/DIVERSE_ROUTING.md).

## Learned router experiment

The earlier logistic router was trained on 16 of the 32 recorded GSM8K numeric questions using a fixed stratified split (seed 2027). One training example was a large-only win. The other 16 questions form the evaluation split.

| Strategy | Correct | Large selected | Mean selected latency |
|---|---:|---:|---:|
| Small | 2/16 | 0% | 0.869 s |
| Large | 3/16 | 100% | 2.547 s |
| Rule | 2/16 | 68.75% | 2.121 s |
| Learned | 2/16 | 37.5% | 1.452 s |
| Oracle | 3/16 | 6.25% | 0.970 s |

The learned router selected the large model for 6 of 16 evaluation questions. Its cutoff targets 25% large-model use on the training split. These are offline estimates using the recorded output and latency for each selected model. They exclude routing and HTTP overhead. The oracle uses known answers and is unattainable at inference time. The small sample and prior inspection of the overall benchmark make this exploratory. No accuracy-preserving advantage over large-only has been established.

See [the reproducible report](results/learned-routing.json) and `python -m benchmarks.learned_routing`.

## Main experiment

The numeric GSM8K sample contains 32 questions, drawn with a fixed seed from the test split after excluding the 40-question short-answer pilot. The source is [OpenAI's grade-school-math dataset](https://github.com/openai/grade-school-math) at revision `3101c7d5072418e28b9008a6636bde82a006892c`. Questions and integer labels are included in the repository.

| Strategy | Correct | Accuracy | Mean latency | Median latency | p95 latency | Large selected |
|---|---:|---:|---:|---:|---:|---:|
| Small | 2/32 | 6.25% | 0.890 s | 0.834 s | 1.249 s | 0% |
| Large | 4/32 | 12.50% | 2.560 s | 2.385 s | 3.291 s | 100% |
| Routed | 3/32 | 9.38% | 2.430 s | 2.579 s | 3.981 s | 81.25% |

The router reduced mean latency by about 5.1% versus large-only while losing one correct answer. Its median and p95 latency were higher. The paired bootstrap interval for routed minus large accuracy was -9.38 to 0 percentage points. With only 32 questions, this is an exploratory estimate.

The small model alone got no question right that the large model missed. An oracle choosing the correct model using the labels could reach 4/32 here. This exposes the limited room for this two-model router to improve accuracy on this sample.

![GSM8K routing comparison](results/routing-gsm8k.svg)

## Synthetic arithmetic

| Strategy | Correct | Accuracy | Median latency |
|---|---:|---:|---:|
| Small | 18/36 | 50.00% | 0.750 s |
| Large | 18/36 | 50.00% | 2.245 s |
| Routed | 17/36 | 47.22% | 1.235 s |

The synthetic set has nine questions each for addition, multiplication, two-step and three-step arithmetic. It is generated from fixed templates and a seed. The router sends multi-step prompts to the large model, which did not improve aggregate accuracy here.

## Pilot and unsuccessful experiment

The 40-question GSM8K pilot requested a standalone integer with unrestricted decoding and a 20-token limit. Small, large and routed scored 0/40, 6/40 and 5/40. The small model often produced explanatory text that was truncated, so this measures format compliance as well as correctness.

A separate exploratory run requested brief reasoning and a final-answer marker with a 96-token limit. It was stopped after 20 of 96 planned requests because outputs frequently hit the limit before a final marker and CPU time was high. The incomplete records are retained in `results/exploratory-reasoning-partial.jsonl`. No aggregate score is reported for that run.

## Method and limitations

- Models are Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct, pinned to revisions in `results/environment.json`.
- CPU float32, four PyTorch threads, batch size one, Windows, Intel Xeon E3-1271 v3, approximately 16 GiB RAM.
- Both models were warmed before timing. Each strategy ran independently with caching disabled. Question and strategy order was shuffled with seed 17.
- Generation latency is measured inside the gateway after route selection. It includes provider execution and excludes model loading, HTTP transport and response serialization.
- Numeric-only decoding constrains tokens to digits, an optional leading minus and EOS. It measures direct-answer performance under that constraint. It does not measure chain-of-thought performance.
- Accuracy is exact integer match. The bootstrap resamples paired question IDs 2,000 times. There is one timing run per strategy and question, so latency variation across runs is not quantified.
- This is a small, narrow benchmark. The results do not establish general chat quality or production throughput. No paid API calls were made.

## Artifacts

- [Numeric raw results](results/numeric-raw.jsonl) and [paired report](results/numeric-report.json)
- [Synthetic raw results](results/raw.jsonl) and [report](results/report.json)
- [Short-answer pilot raw results](results/gsm8k-raw.jsonl) and [report](results/gsm8k-report.json)
- [Environment and model revisions](results/environment.json)
