"""Exercise scatter-gather against real, partitioned dense indexes."""

from dataclasses import dataclass

from dynamic_hybrid_retrieval.dense import HNSWIndex
from dynamic_hybrid_retrieval.embeddings import HashingEmbedding
from dynamic_hybrid_retrieval.generate import generate_documents, generate_queries
from dynamic_hybrid_retrieval.query_coordinator import QueryCoordinator, ShardSearchResponse
from dynamic_hybrid_retrieval.sharding import ShardMap, ShardNode


@dataclass
class LocalDenseShard:
    shard_id: str
    index: HNSWIndex

    def search(
        self, query: str, *, limit: int, deadline_monotonic: float, topology_epoch: int
    ) -> ShardSearchResponse:
        results = self.index.search(query, limit=limit, exact=True)
        return ShardSearchResponse(self.shard_id, topology_epoch, tuple(results))


def test_sharded_dense_search_matches_single_index() -> None:
    documents = generate_documents(120)
    nodes = tuple(ShardNode(name) for name in ("a", "b", "c"))
    topology = ShardMap(nodes, epoch=1)
    embedding = HashingEmbedding(64)
    assignments = {doc.document_id: topology.route(doc.document_id).primary for doc in documents}
    clients = {
        node.shard_id: LocalDenseShard(
            node.shard_id,
            HNSWIndex.build(
                [doc for doc in documents if assignments[doc.document_id] == node.shard_id],
                embedding,
            ),
        )
        for node in nodes
    }
    coordinator = QueryCoordinator(clients, topology_epoch=topology.epoch)
    reference = HNSWIndex.build(documents, embedding)
    for query in generate_queries(10):
        response = coordinator.search(query, limit=5)
        expected = reference.search(query, limit=5, exact=True)
        assert not response.partial
        assert response.successful_shards == ("a", "b", "c")
        assert [item.document_id for item in response.results] == [
            item.document_id for item in expected
        ]
