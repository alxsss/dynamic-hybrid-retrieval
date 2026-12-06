# Dynamic Hybrid Retrieval

A production-oriented reference implementation of single-host dynamic lexical
and dense retrieval. It combines immutable baseline indexes with searchable
in-memory deltas, durably records accepted changes in a checksummed write-ahead
log, and compacts logical state into atomically activated immutable generations.

The project exists to make indexing mechanics visible and testable before later
comparison with OpenSearch. It currently covers deterministic tokenization and
BM25 ranking, persistent HNSW dense retrieval, reciprocal-rank fusion, typed
metadata filtering, inserts and updates, tombstone-based deletion, crash replay,
compaction validation, rollback, benchmarking, relevance evaluation, and
read-only operational health checks.

## Architecture

- Immutable BM25 and HNSW baseline generations
- Searchable in-memory lexical and dense deltas
- Version masking and deletion tombstones
- Checksummed append-only write-ahead logging and deterministic replay
- Segmented WAL rotation, checkpoint-aware retention, and explicit disk budgets
- A fail-closed coordinator for consistent hybrid updates, reads, and snapshots
- Validated, atomically activated hybrid generations containing BM25 and HNSW
- Versioned HTTP mutation/search API with lifecycle health and bounded requests
- Deterministic benchmarks and correctness gates
- Concurrent reader/writer/compaction load testing with recovery verification
- OpenSearch REST adapter using the same embeddings and client-side RRF

Week 2's dense, hybrid, filtered, and evaluated retrieval is documented in
`docs/week2-rfc.md` and `docs/week2-results.md`. Week 3 production serving and
operational hardening is tracked in `docs/week3-rfc.md`.
Week 4 distributed partitioning and coordination is tracked in `docs/week4-rfc.md`.

## Week 5 portfolio closeout
### Repository walkthrough

Start with [the service guide](docs/service.md) to initialize the 16-document evaluation
corpus and run an HTTP search. Then follow an update through the checksummed WAL and
the BM25 and HNSW deltas. Search masks old versions and deletions while compaction
builds a replacement generation. The generation manifest switches both baselines
together, and restart replays events after the generation's high-water sequence.
The [WAL guide](docs/wal-lifecycle.md) explains retention and rollback.

The [benchmark results](docs/week5-results.md) cover the 100,000-document BM25 acceptance
run and the smaller concurrent hybrid workload. The [release guide](docs/release.md)
records the verified clean install and non-root Docker workflow. The
[distributed design](docs/week4-rfc.md) covers routing, quorum writes, scatter-gather,
and rebalancing. Those components run as local prototypes.

1. Verify scatter-gather search over real shard-local indexes against a single-index reference.
2. Run the acceptance and load workloads and record the configuration, results, and limits.
3. Rehearse recovery and failure scenarios and document the observed outcomes.
4. Verify the quickstart and container workflow from a clean checkout.
5. Prepare the repository walkthrough, interview narrative, and evidence-backed résumé bullets.

[Day 2 benchmark results](docs/week5-results.md) record the passing BM25 acceptance
run and the hybrid load run's failed visibility and compaction checks.

The Day 1 integration test partitions synthetic documents using rendezvous routing, builds three
local dense indexes, and checks their merged top five against a single index for ten queries.
Both sides use exact cosine search with the same embeddings. This isolates routing and merging
from approximate candidate selection. The test runs in one process.

```bash
.venv/bin/pytest tests/test_sharded_search.py -vv
```

## Development checks

```bash
uv sync
.venv/bin/ruff check .
.venv/bin/mypy src
.venv/bin/pytest
```

## Quick start

```bash
.venv/bin/dhr initialize \
  --documents data/evaluation/v1/documents.jsonl \
  --repository .local/hybrid-repository \
  --embedding-model hashing \
  --embedding-dimension 256

.venv/bin/dhr serve \
  --repository .local/hybrid-repository \
  --event-log .local/wal \
  --segmented-wal \
  --embedding-model hashing \
  --embedding-dimension 256
```

## Acceptance benchmark

```bash
.venv/bin/dhr benchmark \
  --output .local/acceptance \
  --documents 100000 \
  --events 10000 \
  --queries 200
```

The generated `report.json` includes reproducibility metadata, pre-update and
post-update latency percentiles, freshness, recovery throughput, storage size,
and compaction equivalence. The command returns nonzero when a correctness gate
fails.

## Repository health

```bash
.venv/bin/dhr status \
  --repository .local/acceptance/repository \
  --event-log .local/acceptance/events.jsonl
```

See [the original RFC](docs/rfc.md), [Week 3 RFC](docs/week3-rfc.md),
[benchmark plan](docs/benchmark-plan.md), and [operations guide](docs/operations.md)
for design assumptions and failure semantics.

Release preparation is documented in [the release checklist](docs/release.md), and security
boundaries are documented in [the threat model](docs/threat-model.md).

## Scope

The current system is intentionally single-process and single-writer. It is
crash-consistent on a local filesystem with atomic rename support, but it is not
a distributed or highly available search service. Replication, sharding,
authentication, and multi-tenancy remain out of scope.
