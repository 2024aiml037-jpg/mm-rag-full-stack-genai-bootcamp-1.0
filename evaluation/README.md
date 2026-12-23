# RAGAS evaluation examples for banking

These are smoke tests using **fictional policies**, not bank policy or production release criteria.
Run the examples from the repository root using the project's Python 3.12 environment
with `requirements.txt` installed. The examples use the RAGAS 0.4.4 collections API.

## Run the examples

```sh
# Rule-based tool-call scoring on a saved conversation; no API credentials needed.
python -m evaluation.agent_eval

# Score the five saved answers and retrieved text excerpts; no Qdrant needed.
# Set OPENAI_API_KEY in the environment or in the repository's .env first.
python -m evaluation.ragas_eval --offline --output logs/ragas_eval/offline

# Score fresh outputs from the existing generator and retriever.
# Set QDRANT_URL (or QDRANT_Cluster_Endpoint), QDRANT_API_KEY if required,
# and use a sandbox collection populated with the corresponding policies.
python -m evaluation.ragas_eval --collection bank-sandbox --output logs/ragas_eval/live
```

The local regression tests do not call external services:
`python -m unittest evaluation.test_ragas_eval`.

In live mode use a **dedicated test collection**, not the bank's production index.
The fictional policies in `golden_dataset.json` aren't automatically indexed: put the
`reference_contexts` into a test PDF and ingest it with this project's ingestion
pipeline, or supply a matching dataset via `--dataset`. Match the collection's
embedding model and dimension to the retriever configuration. Each case has a
unique `id`, a `question`, and an expected `reference`. Offline mode also requires
a saved `answer` and ranked `retrieved_contexts` per case. Optional
`reference_contexts` document expected evidence for reviewers; the metrics below
use the reference answer rather than that optional field.

**Offline means precomputed pipeline outputs, not network-free.** Both RAG modes
send test inputs to the configured OpenAI judge and embedding APIs. Use only
approved synthetic or de-identified data. The live run judges ranked text
excerpts included in the prompt, after truncation. It does not judge visual
evidence: image attachments are disabled for this demo, though indexed image
OCR/text can still be retrieved.

| Metric | What it measures | Demo mean threshold |
| --- | --- | ---: |
| Faithfulness | Whether answer claims are supported by retrieved text | 0.85 |
| Answer relevancy | Whether the answer addresses the question | 0.75 |
| Context precision | Whether reference-relevant excerpts are ranked early | 0.80 |
| Context recall | Whether retrieved text supports claims in the reference answer | 0.85 |

The run writes `report.json` (means, thresholds, and gate decision) and
`scores.csv` (one row per case); reports omit question, response, and evidence
text. Exit code **0** means all four means meet their thresholds with complete
scores; **1** means a threshold or score is missing or fails; **2** means the
run could not complete. Use a fresh output directory per CI run so failed jobs
cannot be mistaken for a previous report. The agent example checks tool names,
order, and expected arguments, not whether tools were authorized or executed
correctly, nor whether the agent's final answer was correct.

## What to add before using this at a bank

1. **Build a versioned, risk-tiered dataset.** Have policy owners and compliance
   reviewers label answers, required citations, and expected refusals or
   escalation. Cover products, markets, languages, inaccessible documents,
   stale or conflicting policies, scan quality, and requests the bank cannot answer.
2. **Gate critical failures separately.** Keep RAGAS as a regression signal,
   not a release decision by itself. Test policy and numeric accuracy,
   citation validity, authorization, privacy, and abstention deterministically.
   In a sandbox, verify that prohibited actions never execute, write tools
   require approval, and tool outages lead to safe fallback. A higher average
   should never offset a missed critical control.
3. **Calibrate the judge against bank reviewers.** Measure agreement on a held-out
   set, adjudicate disagreements, and set thresholds per risk tier and slice.
   Track judge, prompt, model, index, and policy versions. Add document-ID
   retrieval measures and separately evaluate tables and image evidence.
4. **Protect evaluation data and monitor releases.** Keep test data and traces
   in approved environments with access controls, redaction, retention limits,
   and audit trails. Run quick checks per change and broader gates before
   release; track latency, cost, score drift, and incident rates in a canary
   with named escalation owners and rollback criteria.
