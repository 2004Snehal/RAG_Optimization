from sentence_transformers import SentenceTransformer
import numpy as np

class FastEmbeddings:
    def __init__(self):
        self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    
    def get_embeddings(self, texts):
        if isinstance(texts, str):
            # For single text, return 1D array
            return self.model.encode(texts, convert_to_numpy=True)
        else:
            # For multiple texts, return 2D array
            return self.model.encode(texts, convert_to_numpy=True)
    
    def get_batch_embeddings(self, texts, batch_size=32):
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings.extend(self.model.encode(batch, convert_to_numpy=True))
        return np.array(embeddings)