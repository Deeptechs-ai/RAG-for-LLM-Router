"""Local embeddings via sentence-transformers.

RezunateLLM's SDK only does chat completion — it has no embeddings endpoint — so
the retrieval side of RAG uses a local model (free, no API key, no data leaves
the machine). Vectors are L2-normalized so cosine similarity == dot product.
"""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import get_settings


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(get_settings().embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    vectors = _model().encode(
        texts, normalize_embeddings=True, convert_to_numpy=True
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def embedding_dim() -> int:
    return _model().get_sentence_embedding_dimension()
