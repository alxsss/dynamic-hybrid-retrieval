# Week 4 RFC: Distributed Indexing and Query Coordination

Status: Week 4 design review complete. Distributed components are local prototypes.

## Goal

Extend the single-host reference engine with explicit distributed-system boundaries. Week 4 focuses
on partition ownership, replicated writes, scatter-gather queries, topology changes, backpressure,
and observability. It does not attempt to implement a consensus algorithm; topology epochs and a
pluggable control-plane contract make that boundary explicit.

## Invariants

1. One document has exactly one primary shard in a topology epoch.
2. Primary and replica assignments are deterministic and contain no duplicates.
3. Stale topology epochs cannot acknowledge writes.
4. A write is acknowledged only after its configured durability quorum.
5. Global top-K is deterministic despite shard response ordering.
6. Rebalancing never makes two epochs writable for the same key without fencing.
7. Partial shard failure is visible in query responses and metrics.

## Seven-day plan

### Day 1: Partitioning and topology — complete

- Implement weighted rendezvous hashing for primary and replica placement.
- Version immutable topologies with monotonically increasing epochs.
- Demonstrate bounded movement when shards are added or removed.
- Document the control-plane versus data-plane boundary.

### Day 2: Scatter-gather query coordination — complete

- Fan queries out to shards with per-shard deadlines.
- Merge deterministic global top-K results and over-fetch safely.
- Return explicit partial-result metadata when policy permits degraded reads.

The coordinator sends requests concurrently with one monotonic deadline. Each shard receives an
over-fetched candidate limit and the expected topology epoch. Responses with a stale epoch, wrong
shard identity, timeout, or exception become explicit failures. The default policy fails the whole
query; an opt-in degraded-read policy returns results with `partial=true` and failure details.

Score merging requires scores that are globally comparable, for example BM25 computed with global
term statistics. When shard-local scores are not comparable, the coordinator can instead apply RRF
over shard rankings. Ties always break by document ID, so network completion order cannot change the
result. Duplicate transition copies are collapsed only when their document version and contents
agree; disagreement fails closed.

### Day 3: Replicated write protocol

The reference coordinator appends to the primary WAL first and defaults to a majority of the
configured copies. A failed quorum can leave durable records behind. The running coordinator
requires an exact retry before advancing. Shards validate the request epoch and document placement
against their injected topology.

This implementation uses fixed topology and one coordinator per ordered stream. The pending-event
fence lives in memory. Restart reconciliation, replica repair, network transport, and publishing
committed events to search require additional integration.

- Route writes to primaries and replicate ordered WAL records.
- Support configurable acknowledgement quorum and idempotent retries.
- Fence stale primaries using topology epochs.

### Day 4: Rebalancing

The local reference model stages document versions and tombstones under the target placement.
Writes can continue during snapshot copying. A single lock fences writes during catch-up,
validation, and publication of the new epoch. Cancellation discards staging, and retry takes a
fresh snapshot. To roll back placement, migrate to the old shard layout with a higher epoch.
The batch callback lets callers pace the snapshot copy.

The model assumes an authoritative committed stream and stores its state in memory. The final
catch-up and validation pause writes. Durable migration checkpoints, network transfers, and
integration with the WAL write coordinator and live search are future work.

- Snapshot source shards, stream catch-up events, and validate destination state.
- Cut ownership over atomically at an epoch boundary.
- Model cancellation, retry, rollback, and throttling.

### Day 5: Backpressure and admission control

The local coordinators have separate admission gates. By default, four queries or one write
can run at once, with eight additional waiting requests per coordinator and a 50 ms wait budget.
Full or expired requests raise `Overloaded`. Each query coordinator also caps outstanding calls
at four per shard, including calls still running after the query deadline. Shard saturation
uses the existing complete or partial response policy.

Priority classes, replication lag enforcement, and fairness benchmarks remain open.

- Bound write queues, query concurrency, memory, and replication lag.
- Define overload responses and priority classes.
- Measure fairness and recovery after overload.

### Day 6: Distributed observability and failure drills

Local coordinators emit structured INFO records through
`dynamic_hybrid_retrieval.coordinator`. Records carry the request ID, epoch, stage, outcome,
elapsed milliseconds, and shard ID where applicable. Query records cover admission, shard calls,
merge time, partial responses, and errors. Write records cover total latency and primary and replica
append attempts. A shard call can complete after the coordinator records a timeout.

The stale-epoch drill verifies correlation across worker threads and the partial response.
The reported shard timing measures the local client call. Shard queue and execution breakdowns,
network trace propagation, and a metrics exporter remain future integration.

- Add shard, replica, coordinator, and topology metrics.
- Propagate request IDs and trace context across fan-out operations.
- Inject slow, unavailable, stale, and corrupt shard behavior.

### Day 7: Capacity plan and design review

The following worked example uses the two-node, four-logical-shard layout discussed in Week 4.
Each shard has one primary and one replica on different hosts, so each host stores one full
corpus copy. The routing prototype chooses shard IDs. The physical placement in this example
assumes a separate host-placement policy. All rates and sizes below are planning assumptions.
The 200 QPS target still needs validation against a representative distributed workload.

| Budget | Assumptions | Planning estimate |
|---|---|---|
| Storage per host | A full generation is 10 GB. Keep an active, rollback, and candidate generation, plus 5 GB for WAL and scratch space. | 35 GB peak on each 50 GB SSD, leaving 15 GB free. |
| Query fan-out | 200 user QPS and one call per logical shard. | 200 calls/s per shard and 800 calls/s total, before retries. |
| Query concurrency | 200 QPS with 20 ms mean time occupying an admitted query slot. | 4 slots occupied on average. A four-slot cap leaves little margin for bursts or slow shards. |
| Write amplification | 100 accepted events/s, two durable copies, 2 KB per encoded event. | 200 record appends/s and about 0.4 MB/s of total WAL payload, before filesystem overhead. |
| Recovery | Load a 2.5 GB shard generation at 100 MB/s, then replay 20,000 events at 2,000 events/s. | About 35 seconds for one shard, plus service initialization and validation. |
| Rebalancing | Copy 2 GB at an effective 50 MB/s. The affected stream receives 100 events/s and replay handles 500 events/s. | About 40 seconds to copy, then 10 seconds to close the 4,000-event backlog while writes continue. Final fencing and validation add separate time. |

Recovery and rebalancing estimates assume dedicated effective bandwidth. Concurrent work and
shared disks can reduce it. Measure generation size on disk, WAL growth, replay throughput,
and end-to-end cutover pauses. In a query load test, sweep offered traffic around 200 QPS and
record successful QPS, p95/p99, admission rejections, per-shard saturation, and partial responses.
Repeat with a slow shard and during compaction. With one host down, the survivor holds every
logical shard in this layout. A two-copy majority still requires both copies for a write
acknowledgement. Read failover needs replica selection and verified freshness.

#### Design review walkthrough

1. Route each mutation by document ID under a specific topology epoch. Discuss who owns the
   epoch and how a stale writer is fenced.
2. Persist the mutation on the primary and collect durable replica acknowledgements. Explain
   the ambiguous outcome when a quorum fails after the primary has written.
3. Fan a search out to one serving copy per logical shard. Merge under the deadline and expose
   partial outcomes explicitly. Score merging requires comparable scores across shards.
4. Stage the new ownership, replay committed changes, then verify and publish the new epoch.
   Explain how the fence protects writes at cutover and how a higher epoch restores old placement.
5. Use admission, shard-call, and merge timing to identify the limiting stage. A slow shard can
   occupy coordinator slots and trigger rejections upstream.

The modules model these steps separately. Production integration still needs a durable topology
authority, network transports, committed-event publication and replica repair, replica-aware
reads, durable migration checkpoints, and shard-side telemetry. The storage, latency, recovery,
and availability budgets must be verified on that integrated deployment.

## Day 1 design

Weighted rendezvous hashing scores every `(document, shard)` pair. The lowest weighted exponential
score wins; the next scores become replicas. The method needs no fixed hash ring or virtual nodes,
supports capacity weights, and has the key property needed for online expansion: adding a shard
moves only documents that select the new shard. Removing a shard moves only assignments that used it.

The topology epoch is returned with every assignment. In later days, storage nodes will reject
writes carrying an older epoch. A real deployment would store topology through a strongly
consistent control plane such as etcd or a database using compare-and-swap. This project treats that
control plane as an external contract rather than pretending an in-memory map provides consensus.
