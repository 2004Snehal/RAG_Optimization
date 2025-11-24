"""Embedding generation using sentence-transformers with e5-small-v2 model."""

import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer
from pathlib import Path

class EmbeddingGenerator:
    """Handles text embedding generation using sentence-transformers."""
    
    def __init__(self, model_name: str = "intfloat/e5-small-v2", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.embedding_dim = len(self.model.encode("test", convert_to_numpy=True))

    def encode_text(self, text: Union[str, List[str]], batch_size: int = 32, show_progress: bool = False) -> np.ndarray:
        if isinstance(text, str):
            text = [text]
        valid_texts = [t.strip() for t in text if t and t.strip()]
        if not valid_texts:
            return np.zeros((len(text), self.embedding_dim)) if isinstance(text, list) else np.array([])
        embeddings = self.model.encode(valid_texts, batch_size=batch_size, show_progress_bar=show_progress, convert_to_numpy=True, normalize_embeddings=True)
        if len(valid_texts) != len(text):
            full_embeddings = np.zeros((len(text), self.embedding_dim))
            idx_map = [i for i, t in enumerate(text) if t and t.strip()]
            for i, idx in enumerate(idx_map):
                full_embeddings[idx] = embeddings[i]
            return full_embeddings
        return embeddings

    def encode_chunks(self, chunks: List['DocumentChunk'], batch_size: int = 32) -> np.ndarray:
        if not chunks:
            return np.array([])
        texts = [chunk.content for chunk in chunks]
        return self.encode_text(texts, batch_size=batch_size, show_progress=True)

    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        return float(np.dot(embedding1 / np.linalg.norm(embedding1), embedding2 / np.linalg.norm(embedding2)))

    def find_most_similar(self, query_embedding: np.ndarray, candidate_embeddings: np.ndarray, top_k: int = 5) -> List[tuple]:
        if len(candidate_embeddings) == 0:
            return []
        candidate_norms = candidate_embeddings / np.linalg.norm(candidate_embeddings, axis=1, keepdims=True)
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        sims = np.dot(candidate_norms, query_norm)
        top_indices = np.argsort(sims)[::-1][:top_k]
        return [(int(idx), float(sims[idx])) for idx in top_indices]

    def save_embeddings(self, embeddings: np.ndarray, file_path: Union[str, Path]):
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(file_path, embeddings)

    def load_embeddings(self, file_path: Union[str, Path]) -> np.ndarray:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Embeddings file not found: {file_path}")
        return np.load(file_path)

    def get_model_info(self) -> dict:
        return {
            'model_name': self.model_name,
            'device': self.device,
            'embedding_dim': self.embedding_dim,
            'max_seq_length': getattr(self.model, 'max_seq_length', 'unknown')
        }

class E5EmbeddingGenerator(EmbeddingGenerator):
    """Specialized embedding generator for E5 models with query/document prefixes."""

    def encode_text(self, text: Union[str, List[str]], batch_size: int = 32, show_progress: bool = False, is_query: bool = False) -> np.ndarray:
        if isinstance(text, str):
            text = [text]
        prefix = "query: " if is_query else "passage: "
        prefixed_text = [prefix + t for t in text]
        return super().encode_text(prefixed_text, batch_size=batch_size, show_progress=show_progress)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_text(query, is_query=True)[0]

    def encode_documents(self, documents: List[str], batch_size: int = 32) -> np.ndarray:
        return self.encode_text(documents, batch_size=batch_size, show_progress=True, is_query=False)

def create_embedding_generator(model_name: str = None, device: str = None) -> EmbeddingGenerator:
    from ..utils.config import Config
    model_name = model_name or Config.EMBEDDING_MODEL
    device = device or Config.EMBEDDING_DEVICE
    return E5EmbeddingGenerator(model_name, device) if "e5" in model_name.lower() else EmbeddingGenerator(model_name, device)
