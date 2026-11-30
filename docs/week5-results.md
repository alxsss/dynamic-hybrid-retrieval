# Week 5 benchmark results

## BM25 acceptance workload

```bash
.venv/bin/dhr benchmark --output .local/week5-acceptance \
  --documents 100000 --events 10000 --queries 200
```

The macOS arm64 run passed with WAL fsync enabled. Query p95 was 213.52 ms before
updates and 194.30 ms after updates. The visibility probe took 0.22 ms p95 and
6.30 ms at maximum. The report recorded zero one-second freshness violations and
zero returned deleted documents in its probes.

Replay took 7.22 seconds. Compaction and reload took 81.13 seconds. Both produced
equivalent results for the benchmark queries. The full report is at
`.local/week5-acceptance/report.json`.

## Concurrent hybrid workload

```bash
.venv/bin/dhr load-test --output .local/week5-load \
  --documents 1000 --events 200 --readers 4 --queries 100
```

This macOS arm64 run used hashing embeddings and disabled WAL fsync. It ran in one
process. The report is at `.local/week5-load/report.json`. Use a fresh output directory
for each rerun.

- Query latency over 400 samples was 1.78 ms p50, 2.29 ms p95, and 171.51 ms p99.
- Apply latency was 8.23 ms p95. The visibility probe took 9.67 ms p95.
- Recovery took 58 ms and matched the reference search results.
- The command exited 1. Nineteen updates missed the hybrid top-1 visibility probe.
  A top-1 miss alone does not establish whether the updated document was absent from
  the index or ranked below first.
- Compaction validation reported a dense result mismatch for `consistency update`.
  The measured 229 ms is time to rejection.
- No delete violations were reported by the workload's probes.

The report's zero freshness threshold violations count probe durations above one second.
The top-1 visibility failures are recorded separately as worker errors. This run
does not verify the freshness target or establish sustainable QPS.

## Day 3 recovery rerun

Exact dense search now sorts all candidates before applying the cutoff so tied
scores are resolved consistently across baseline and delta layouts. This adds
work to exact search. Approximate search still uses bounded candidate retrieval.
The freshness probe now checks the updated ID and version via the unique marker
in lexical search. Concurrent reader traffic still uses hybrid search.

Repeat the Day 2 hybrid command with `--output .local/week5-day3`. On this run,
the command exited 0 with no worker errors, no freshness threshold violations,
no returned deletes in the probes, and equivalent recovered results for the
sampled queries. The marker probe verifies lexical visibility. Hybrid top-1
ranking quality remains a separate evaluation.
