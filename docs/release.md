# Release and Public Repository Checklist

## Required checks

```bash
./scripts/release_check.sh
```

Run the 100,000-document acceptance benchmark and concurrent load test separately because they are
intentionally excluded from the fast CI job. Preserve their JSON reports with the release notes.

## Container

Build the image, then initialize and serve from the same named volume as the unprivileged
`dhr` user. Run initialization once for a fresh volume.

```bash
docker build -t dynamic-hybrid-retrieval:0.1.0 .
docker run --rm \
  -v dhr-data:/data \
  -v "$PWD/data/evaluation/v1:/input:ro" \
  dynamic-hybrid-retrieval:0.1.0 dhr initialize \
  --documents /input/documents.jsonl --repository /data/repository
docker run --rm -p 127.0.0.1:8000:8000 \
  -v dhr-data:/data dynamic-hybrid-retrieval:0.1.0
```

From another terminal, check readiness and confirm that search returns results.

```bash
curl -fsS http://127.0.0.1:8000/health/ready
curl -fsS http://127.0.0.1:8000/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"crash recovery","limit":3}'
```

The mounted directory must contain `/data/repository`; the container creates `/data/wal` on first
startup. Never bake document indexes, WAL data, credentials, or model caches into the image.

Week 5 Day 4 verified a fresh tracked-files checkout at `0444020` on macOS arm64.
A locked install using the existing uv cache passed 183 tests. Initialization loaded the 16
evaluation documents, readiness returned HTTP 200, and search returned three results.
The follow-up Docker Desktop rehearsal built the image, initialized a fresh named volume,
and served that volume as UID 10001. Readiness returned HTTP 200 with 16 documents,
and the search returned three results. The Linux build downloaded PyTorch and CUDA
dependencies and took several minutes.

## Before making the repository public

1. Review `git status`, ignored files, history, author email, and remote URL.
2. Search tracked files and history for credentials and private document content.
3. Choose and add a license; no license is selected automatically by this project.
4. Attach measured reports with hardware, model, seed, and OpenSearch version metadata.
5. Verify README commands in a clean clone.
6. Enable branch protection and required CI checks.

## Configuration reference

The CLI is authoritative: `dhr initialize --help` and `dhr serve --help`. Service environment
equivalents use the `DHR_` prefix, including `DHR_REPOSITORY`, `DHR_EVENT_LOG`,
`DHR_EMBEDDING_MODEL`, `DHR_EMBEDDING_DIMENSION`, `DHR_SEGMENTED_WAL`,
`DHR_WAL_SEGMENT_BYTES`, `DHR_WAL_SEGMENT_EVENTS`, `DHR_WAL_MAX_RETAINED_BYTES`,
`DHR_REQUEST_TIMEOUT`, and `DHR_MAX_REQUEST_BYTES`.
