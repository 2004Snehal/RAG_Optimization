import sys
import os

# Get the current directory and add parent directories to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
baseline_path = os.path.join(parent_dir, 'baseline_rag')
optimizations_path = os.path.join(parent_dir, 'optimizations')

if baseline_path not in sys.path:
    sys.path.insert(0, baseline_path)
if optimizations_path not in sys.path:
    sys.path.insert(0, optimizations_path)

try:
    # Import optimization modules
    from fast_embeddings import FastEmbeddings
    from parallel_processing import ParallelProcessor
    from embedding_cache import EmbeddingCache
    from persistent_indexer import PersistentIndexer
    
    # Import baseline modules
    from file_loader import FileLoader
    from generation_service import GenerationService
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure all required modules are in the correct directories.")
    raise

class OptimizedRAGPipeline:
    def __init__(self, groq_api_key: str = None):
        self.embeddings = FastEmbeddings()
        self.processor = ParallelProcessor()
        self.cache = EmbeddingCache()
        self.indexer = PersistentIndexer()
        self.file_loader = FileLoader()
        
        # Handle API key - get from environment if not provided
        if groq_api_key is None:
            import os
            groq_api_key = os.getenv('GROQ_API_KEY')
            if not groq_api_key:
                raise ValueError("GROQ_API_KEY not found in environment variables")
        
        # Load prompt file path
        import os
        prompt_file = os.path.join(os.path.dirname(__file__), "..", "..", "prompt.txt")
        
        # Use the baseline GenerationService class directly
        self.generator = GenerationService(
            api_key=groq_api_key,
            custom_prompt_file=prompt_file if os.path.exists(prompt_file) else None
        )
        
    def process_documents(self, file_paths):
        documents = []
        for path in file_paths:
            content = self.file_loader.load_file(path)
            chunks = self.processor.parallel_chunk(content)
            documents.extend(chunks)
        
        return self._process_document_chunks(documents)
    
    def process_document_list(self, documents):
        """Process a list of documents directly (not from files)."""
        # Convert documents to strings and chunk them
        all_chunks = []
        for doc in documents:
            doc_text = str(doc)
            chunks = self.processor.parallel_chunk(doc_text)
            all_chunks.extend(chunks)
        
        return self._process_document_chunks(all_chunks)
    
    def _process_document_chunks(self, documents):
        """Internal method to process document chunks."""
        cached_results, missing_indices = self.cache.get_batch(documents)
        missing_docs = [documents[i] for i in missing_indices]
        
        if missing_docs:
            new_embeddings = self.embeddings.get_batch_embeddings(missing_docs)
            self.cache.set_batch(missing_docs, new_embeddings)
        
        all_embeddings = []
        cached_dict = {i: emb for i, emb in cached_results}
        missing_dict = {missing_indices[i]: emb for i, emb in enumerate(new_embeddings)} if missing_docs else {}
        
        for i in range(len(documents)):
            if i in cached_dict:
                all_embeddings.append(cached_dict[i])
            else:
                all_embeddings.append(missing_dict[i])
                all_embeddings.append(missing_dict[i])
        
        ids = [f"doc_{i}" for i in range(len(documents))]
        added_count = self.indexer.add_documents(documents, all_embeddings, ids)
        
        return len(documents), added_count
    
    def query(self, query_text, n_results=5):
        query_embedding = self.embeddings.get_embeddings(query_text)
        results = self.indexer.query(query_embedding, n_results)
        
        context = "\n".join(results["documents"][0])
        response = self.generator.generate_response(query_text, context)
        
        return {
            "response": response,
            "context": context,
            "sources": results["documents"][0]
        }