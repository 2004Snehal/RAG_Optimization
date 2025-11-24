import chromadb
import os
import uuid

class PersistentIndexer:
    def __init__(self, persist_dir="chroma_db_optimized"):
        self.persist_dir = persist_dir
        # Use a different directory to avoid conflicts with baseline RAG
        try:
            self.client = chromadb.PersistentClient(path=persist_dir)
        except Exception:
            # If client exists, try with a unique suffix
            unique_dir = f"{persist_dir}_{uuid.uuid4().hex[:8]}"
            self.client = chromadb.PersistentClient(path=unique_dir)
        self.collection = None
    
    def create_collection(self, name="optimized_documents"):
        try:
            self.collection = self.client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine", "hnsw:M": 16}
            )
        except Exception:
            # If collection exists with different settings, delete and recreate
            try:
                self.client.delete_collection(name)
            except:
                pass
            self.collection = self.client.create_collection(
                name=name,
                metadata={"hnsw:space": "cosine", "hnsw:M": 16}
            )
        return self.collection
    
    def add_documents(self, texts, embeddings, ids):
        if not self.collection:
            self.create_collection()
        
        existing_ids = set(self.collection.get()["ids"])
        new_texts = []
        new_embeddings = []
        new_ids = []
        
        for text, embedding, doc_id in zip(texts, embeddings, ids):
            if doc_id not in existing_ids:
                new_texts.append(text)
                new_embeddings.append(embedding.tolist())
                new_ids.append(doc_id)
        
        if new_texts:
            self.collection.add(
                documents=new_texts,
                embeddings=new_embeddings,
                ids=new_ids
            )
        return len(new_texts)
    
    def query(self, query_embedding, n_results=5):
        if not self.collection:
            self.create_collection()
        
        # Ensure query_embedding is 1D for ChromaDB
        if hasattr(query_embedding, 'ndim') and query_embedding.ndim > 1:
            query_embedding = query_embedding.flatten()
        
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results
        )
        return results