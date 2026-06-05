"""Weaviate Cloud (WCD) vector store.

The collection is created with ``Vectorizer.none()`` because we supply our own
vectors from the local sentence-transformers model.
"""

import logging

import weaviate
from weaviate.classes.config import Configure, DataType, Property
from weaviate.classes.init import Auth
from weaviate.classes.query import MetadataQuery

from app.chunking import chunk_text
from app.config import get_settings
from app.embeddings import embed_query, embed_texts

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self) -> None:
        settings = get_settings()
        if not settings.weaviate_url or not settings.weaviate_api_key:
            raise RuntimeError(
                "WEAVIATE_URL and WEAVIATE_API_KEY must be set (see .env.example)."
            )
        self.collection_name = settings.collection_name
        self._client = weaviate.connect_to_weaviate_cloud(
            cluster_url=settings.weaviate_url,
            auth_credentials=Auth.api_key(settings.weaviate_api_key),
        )
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self._client.collections.exists(self.collection_name):
            self._client.collections.create(
                name=self.collection_name,
                vectorizer_config=Configure.Vectorizer.none(),
                properties=[
                    Property(name="text", data_type=DataType.TEXT),
                    Property(name="source", data_type=DataType.TEXT),
                ],
            )
            logger.info("Created Weaviate collection '%s'", self.collection_name)

    def add_text(self, text: str, source: str) -> int:
        """Chunk a document, embed each chunk, and store it. Returns chunk count."""
        chunks = chunk_text(text)
        if not chunks:
            return 0
        vectors = embed_texts(chunks)
        collection = self._client.collections.get(self.collection_name)
        with collection.batch.dynamic() as batch:
            for chunk, vector in zip(chunks, vectors, strict=True):
                batch.add_object(
                    properties={"text": chunk, "source": source}, vector=vector
                )
        failed = collection.batch.failed_objects
        if failed:
            logger.warning("%d objects failed to insert: %s", len(failed), failed[:3])
        return len(chunks) - len(failed)

    def search(self, query: str, top_k: int) -> list[dict]:
        collection = self._client.collections.get(self.collection_name)
        result = collection.query.near_vector(
            near_vector=embed_query(query),
            limit=top_k,
            return_metadata=MetadataQuery(distance=True),
        )
        return [
            {
                "text": obj.properties.get("text", ""),
                "source": obj.properties.get("source", ""),
                "distance": obj.metadata.distance,
            }
            for obj in result.objects
        ]

    def count(self) -> int:
        collection = self._client.collections.get(self.collection_name)
        return collection.aggregate.over_all(total_count=True).total_count

    def is_ready(self) -> bool:
        try:
            return self._client.is_ready()
        except Exception:
            return False

    def close(self) -> None:
        self._client.close()
