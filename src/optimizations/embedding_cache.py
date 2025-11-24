import pickle
import hashlib
import os

class EmbeddingCache:
    def __init__(self, cache_dir="cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
    
    def _get_hash(self, text):
        return hashlib.md5(text.encode()).hexdigest()
    
    def get(self, text):
        hash_key = self._get_hash(text)
        cache_file = os.path.join(self.cache_dir, f"{hash_key}.pkl")
        if os.path.exists(cache_file):
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        return None
    
    def set(self, text, embedding):
        hash_key = self._get_hash(text)
        cache_file = os.path.join(self.cache_dir, f"{hash_key}.pkl")
        with open(cache_file, 'wb') as f:
            pickle.dump(embedding, f)
    
    def get_batch(self, texts):
        results = []
        missing_indices = []
        for i, text in enumerate(texts):
            cached = self.get(text)
            if cached is not None:
                results.append((i, cached))
            else:
                missing_indices.append(i)
        return results, missing_indices
    
    def set_batch(self, texts, embeddings):
        for text, embedding in zip(texts, embeddings):
            self.set(text, embedding)