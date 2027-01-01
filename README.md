# LLM Gateway Lab

A standalone, provider-independent LLM gateway with a reproducible CPU routing experiment.

The central question is whether routing can retain the accuracy of a larger model while reducing latency. The repository includes real local inference, HTTP provider adapters, failure handling, and tests.

## Architecture

```text
Client -> FastAPI -> Gateway -> Rule router -> Small or large provider
                       |              |
                   TTL cache      Retry / fallback
                       |
                 Usage metrics
```

The default local models are Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct. The gateway also includes adapters for Ollama, OpenAI, Anthropic and xAI. Cloud adapters are tested with mocked HTTP responses. Live cloud calls require your own credentials and may incur charges.

## Diverse routing results

On 120 held-out questions across math, science and commonsense:

| Strategy | Accuracy | Estimated mean latency |
|---|---:|---:|
| Small only | 16.7% | 0.72 s |
| Large only | 50.0% | 2.32 s |
| Original rule | 45.8% | 2.20 s |
| Learned router | 23.3% | 0.97 s |

The learned router improved on small-only but fell well short of large-only and the original rule. Latencies are offline estimates from recorded model times, excluding gateway and HTTP overhead. The learned strategy remains opt-in. See [the full report](results/diverse-routing.json) and [methodology](benchmarks/DIVERSE_ROUTING.md).

## Earlier numeric experiment

![GSM8K routing comparison](results/routing-gsm8k.svg)

On 32 held-out GSM8K questions with constrained numeric decoding, the small model answered 2 correctly, the large model 4, and the router 3. The router used the large model for 26 of 32 requests. This heuristic did not improve on the large model's accuracy. See [RESULTS.md](RESULTS.md) for timing, uncertainty, the synthetic experiment and limitations.

## What the experiment measures

Three strategies run on the same questions. Small always selects the smaller model, large always selects the larger model, and routed selects the larger model when a prompt exceeds 35 words or contains specified complexity signals.

The benchmark records answer accuracy, mean/median/p95 generation latency, token counts and the large-model fraction. Reports include paired bootstrap accuracy intervals and an oracle upper bound using known answers. Results and individual responses are in [results](results/).

## Learned routing

The optional `learned` strategy uses a logistic classifier trained on prompt features. Its weighted score ranks prompts for potential large-model-only wins. A cutoff chosen on training scores targets a 25% large-model budget. The actual fraction can differ on new data. The existing `routed` strategy remains the API default.

Send `{"prompt":"What is 2 + 2?","strategy":"learned"}` to `POST /generate` to opt in. The classifier runs locally without another model call. The existing cache, retries and fallback still apply.

The current checkpoint uses 240 training questions across GSM8K, ARC-Challenge, and HellaSwag. On 120 test questions it scored 28 correct, compared with 20 for small-only, 60 for large-only, and 55 for the original rule. The learned strategy selected the large model 10.8% of the time. Its estimated mean selected latency was 0.97s, compared with 0.72s for small-only and 2.32s for large-only. It has not demonstrated quality parity with large-only. See [the full report](results/diverse-routing.json).

Rebuild the dataset and collect paired outputs locally before training. The repository includes a verified sample manifest and aggregate report. See [methodology](benchmarks/DIVERSE_ROUTING.md) for source terms and commands.

```powershell
python -m benchmarks.make_diverse
python -m benchmarks.collect_diverse --small models/small --large models/large
python -m benchmarks.train_diverse
```

For the original 32-question exploratory experiment, rebuild its separate legacy checkpoint and report with

```powershell
python -m benchmarks.learned_routing
```

The legacy script uses a fixed, stratified 16/16 split of the 32 GSM8K questions. It fits only on the training split. See [the legacy report](results/learned-routing.json) for IDs and metrics. Only one training example demonstrates a large-only win.

For a fresh inference comparison, install the local dependencies and download the models as described below, then use

```powershell
python -m benchmarks.run --small models/small --large models/large --cases benchmarks/gsm8k-numeric.jsonl --numeric-only --max-tokens 10 --learned --output results/with-learned-raw.jsonl --summary results/with-learned-summary.json
```

This reruns inference on all 32 questions. Use separate, newly collected paired training and evaluation sets before drawing conclusions about routing quality. `benchmarks.learned_routing` accepts `--cases`, `--raw`, `--model`, and `--report` paths. To use a custom model in Python, pass `learned_router=LearnedRouter(path)` to `Gateway`.

## Run the API

Python 3.10 or newer is required. Create a virtual environment, then install the package.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[local,test]"
python -m uvicorn gateway_lab.api:app --host 127.0.0.1 --port 8000
```

The first request downloads the configured models from Hugging Face unless they are already cached. Models load lazily on CPU. This uses disk space and RAM. For predownloaded models, point `GATEWAY_SMALL_MODEL` and `GATEWAY_LARGE_MODEL` at local model directories before starting the server.

```powershell
$body = @{prompt="Start with 8, multiply by 7, then subtract 3. What remains? Reply with only the integer."; max_tokens=20} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/generate -ContentType application/json -Body $body
Invoke-RestMethod http://127.0.0.1:8000/metrics
```

`POST /generate` accepts `prompt`, `max_tokens`, `temperature`, `strategy` (small, large or routed), and `use_cache`. `GET /health` reports service liveness. Interactive API docs are available at `/docs`.

## Reproduce the benchmark

Download the model snapshots with the Hugging Face CLI or use existing local copies. The revisions used for the recorded run are listed in RESULTS.md.

```powershell
python -m pip install "huggingface_hub[cli]"
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir models/small
hf download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --local-dir models/large
python -m benchmarks.run --small models/small --large models/large --threads 4
python -m benchmarks.run --small models/small --large models/large --threads 4 --cases benchmarks/gsm8k-numeric.jsonl --numeric-only --max-tokens 10 --output results/numeric-raw.jsonl --summary results/numeric-summary.json
python -m benchmarks.report results/numeric-raw.jsonl
python -m pytest -q
```

The run warms both models, disables caching, shuffles strategy/question order with a fixed seed, and records each response. Run time depends on hardware. The default synthetic benchmark uses deterministic decoding and a 20-token output limit. It scores only a standalone integer, allowing an optional trailing period. The GSM8K numeric experiment restricts local decoding to digits, a leading minus sign and end-of-sequence, with a 10-token limit. The synthetic cases are generated by `python -m benchmarks.make_cases`. The GSM8K samples can be regenerated with `python -m benchmarks.fetch_gsm8k`. The GSM8K data is MIT licensed, with attribution in [GSM8K-LICENSE.txt](benchmarks/GSM8K-LICENSE.txt).

## Provider configuration

Providers implement the same async `generate(Request) -> Completion` interface. See `gateway_lab/config_examples.py` for configuration factories. To serve a cloud configuration, create a local module containing `app = create_app(cloud_example())` with imports from `gateway_lab.api` and `gateway_lab.config_examples`, then run Uvicorn against that module.

OpenAI uses `OPENAI_API_KEY` and `OPENAI_MODEL`. Anthropic uses `ANTHROPIC_API_KEY` and `ANTHROPIC_MODEL`. xAI uses `XAI_API_KEY`, `XAI_SMALL_MODEL`, and `XAI_LARGE_MODEL`. Ollama uses `OLLAMA_SMALL_MODEL` and `OLLAMA_LARGE_MODEL`. Set model IDs supported by your account. Never commit keys.

Optional rate cards can be passed to `Gateway` as `rates={"small": (input_usd_per_million, output_usd_per_million), ...}`. Estimates cover successful responses and are unavailable when no rate is configured. Provider billing may differ.

## Reliability behavior

- A bounded, in-memory TTL/LRU cache stores deterministic successful responses.
- Transient provider errors are retried with backoff, then the alternate model is attempted.
- Successful responses include the actual model, latency, token counts, cache and fallback flags.
- Cached token counts describe the original completion. Cache hits add no new inference tokens to metrics.
- No prompt content is logged by the gateway.

## Scope and limitations

This is a single-process learning and evaluation service. It has no authentication, distributed cache, durable telemetry or rate limiting. Bind it to localhost until those controls are added. Concurrent identical requests can both reach a provider. The router is a simple heuristic and the synthetic arithmetic benchmark is small and narrow. Results do not establish performance for general chat or other domains. Cloud adapters have mock tests only. Local model loading and CPU inference can require substantial memory.

## License

MIT for the project code. Model weights are distributed separately under their respective licenses.
