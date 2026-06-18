# aibenchmark — vLLM 2-agent conversation benchmark

Benchmark a vLLM server by simulating **two agents talking to each other**, with
**N conversations running concurrently via goroutines**. Built on
[AgenticGoKit](https://docs.agenticgokit.com/)'s vLLM provider
(`core.NewModelProviderFromConfig` + the `plugins/llm/vllm` plugin).

Each conversation = 2 agents alternating turns. The whole running transcript is
fed back each turn, so prompts grow realistically (good for prefill scaling).
Per call it records latency, optional TTFT, and token usage; results are
aggregated into throughput + latency percentiles.

## Setup

```bash
cp .env.example .env      # then edit
go mod tidy
go build -o aibenchmark .
```

`.env` keys (URL, model, key — read at startup):

| key             | meaning                                      |
|-----------------|----------------------------------------------|
| `VLLM_BASE_URL` | server URL **without** `/v1` suffix          |
| `VLLM_MODEL`    | model name as registered on the server       |
| `VLLM_API_KEY`  | bearer token (empty = unauthenticated)       |

## Run

```bash
# preflight
./aibenchmark -health
./aibenchmark -list-models
./aibenchmark -explain        # what every reported statistic means (no server needed)

# 20 conversations, 6 turns each, 8 running concurrently
./aibenchmark -conversations 20 -turns 6 -concurrency 8

# streaming mode → measures time-to-first-token (token counts become approximate)
./aibenchmark -conversations 50 -concurrency 16 -stream

# pin one scenario, write machine-readable output
./aibenchmark -scenario debate -json out.json -csv samples.csv
```

### Key flags

| flag             | default | meaning                                            |
|------------------|---------|----------------------------------------------------|
| `-conversations` | 8       | total 2-agent conversations                        |
| `-concurrency`   | auto    | max conversations in flight (goroutines)           |
| `-turns`         | 6       | agent replies (LLM calls) per conversation         |
| `-max-tokens`    | 256     | max tokens generated per reply                     |
| `-temperature`   | 0.7     | sampling temperature                               |
| `-stream`        | false   | stream tokens, measure TTFT                         |
| `-timeout`       | 60s     | per-request timeout                                |
| `-scenario`      | all     | scenario name or `all` to rotate                   |
| `-warmup`        | 1       | discarded warmup calls before timing               |
| `-json` `-csv`   | —       | write aggregate JSON / raw per-call CSV            |
| `-explain`       | —       | print the meaning of every statistic, then exit    |
| `-url -model -key` | from .env | override .env values                           |

Scenarios: `debate`, `interview`, `teaching`, `support`, `brainstorm`,
`negotiation` (see `internal/scenario`). With `-scenario all` they rotate across
conversations to simulate variety.

## Try it without a GPU

A built-in mock OpenAI-compatible server lets you validate everything locally:

```bash
go run ./cmd/mockvllm -addr :8000 &
./aibenchmark -url http://localhost:8000 -model mock -conversations 20 -concurrency 8
```

## Output

Console shows throughput (requests/sec, output tokens/sec, per-request decode
rate), token totals, and latency / TTFT percentiles (p50/p90/p95/p99), plus a
per-scenario breakdown and error rollup. `-json` / `-csv` persist the data.

## How concurrency works

`bench.Run` launches one goroutine per conversation, bounded by a
`-concurrency`-sized semaphore channel. Each goroutine writes to its own result
slot (no shared mutation, no locks on the hot path); turns *within* a
conversation are sequential (the two agents alternate). Ctrl-C cancels in-flight
requests and prints a partial report.
