import concurrent.futures
import multiprocessing

class ParallelProcessor:
    def __init__(self, max_workers=None):
        self.max_workers = max_workers or multiprocessing.cpu_count()
    
    def parallel_chunk(self, text, chunk_size=1000, overlap=200):
        def chunk_section(args):
            text_section, start_idx = args
            chunks = []
            for i in range(0, len(text_section), chunk_size - overlap):
                chunk = text_section[i:i + chunk_size]
                if chunk.strip():
                    chunks.append(chunk)
            return chunks
        
        section_size = len(text) // self.max_workers
        sections = [(text[i:i + section_size], i) for i in range(0, len(text), section_size)]
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            results = list(executor.map(chunk_section, sections))
        
        return [chunk for result in results for chunk in result]
    
    def parallel_embed(self, texts, embedding_func, batch_size=32):
        def embed_batch(batch):
            return embedding_func(batch)
        
        batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            results = list(executor.map(embed_batch, batches))
        
        return [emb for result in results for emb in result]