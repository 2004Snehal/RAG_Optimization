"""End-to-end RAG pipeline combining all components."""

import logging
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import json

from .file_loader import FileLoader, load_menu_data
from .chunking import MenuChunker, create_chunks_from_file
from .embeddings import create_embedding_generator
from .vector_store import create_vector_store
from .retrieval_service import create_retrieval_service
from .generation_service import create_generation_service
from ..utils.config import Config
from ..utils.timer import Timer

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGPipeline:
    """Complete RAG pipeline for menu-based question answering."""
    
    def __init__(self, groq_api_key: str = None,
                 embedding_model: str = None,
                 vector_store_path: str = None,
                 chunk_size: int = None,
                 chunk_overlap: int = None):
        """
        Initialize the RAG pipeline.
        
        Args:
            groq_api_key (str, optional): Groq API key
            embedding_model (str, optional): Embedding model name
            vector_store_path (str, optional): Vector store persistence path
            chunk_size (int, optional): Text chunk size
            chunk_overlap (int, optional): Chunk overlap size
        """
        # Use config defaults if not provided
        self.groq_api_key = groq_api_key or Config.GROQ_API_KEY
        self.embedding_model = embedding_model or Config.EMBEDDING_MODEL
        self.vector_store_path = vector_store_path or Config.CHROMA_PERSIST_DIRECTORY
        self.chunk_size = chunk_size or Config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP
        
        # Components
        self.file_loader = None
        self.chunker = None
        self.embedding_generator = None
        self.vector_store = None
        self.retrieval_service = None
        self.generation_service = None
        
        # Pipeline state
        self.is_initialized = False
        self.indexed_documents = []
        
        # Initialize components
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize all pipeline components."""
        try:
            logger.info("Initializing RAG pipeline components...")
            
            # Initialize file loader
            self.file_loader = FileLoader()
            
            # Initialize chunker
            self.chunker = MenuChunker(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )
            
            # Initialize embedding generator
            self.embedding_generator = create_embedding_generator(
                model_name=self.embedding_model
            )
            
            # Initialize vector store
            self.vector_store = create_vector_store(
                store_type="menu",
                persist_directory=self.vector_store_path
            )
            
            # Initialize retrieval service
            self.retrieval_service = create_retrieval_service(
                self.vector_store, 
                self.embedding_generator,
                service_type="menu"
            )
            
            # Initialize generation service
            self.generation_service = create_generation_service(
                api_key=self.groq_api_key,
                service_type="menu"
            )
            
            self.is_initialized = True
            logger.info("RAG pipeline initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG pipeline: {str(e)}")
            raise
    
    def ingest_document(self, file_path: Union[str, Path],
                       overwrite: bool = False) -> Dict[str, Any]:
        """
        Ingest a document into the pipeline.
        
        Args:
            file_path (Union[str, Path]): Path to the document
            overwrite (bool): Whether to overwrite existing data
            
        Returns:
            Dict[str, Any]: Ingestion results
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized")
        
        file_path = Path(file_path)
        
        try:
            with Timer() as timer:
                logger.info(f"Ingesting document: {file_path}")
                
                # Load the document
                df = self.file_loader.load_file(file_path)
                logger.info(f"Loaded document with {len(df)} rows")
                
                # Create chunks
                chunks = self.chunker.chunk_menu_data(df)
                logger.info(f"Created {len(chunks)} chunks")
                
                if not chunks:
                    return {
                        'success': False,
                        'message': 'No chunks created from document',
                        'chunks_created': 0,
                        'processing_time': timer.elapsed
                    }
                
                # Generate embeddings
                embeddings = self.embedding_generator.encode_chunks(chunks)
                logger.info(f"Generated embeddings with shape: {embeddings.shape}")
                
                # Clear existing data if overwrite is True
                if overwrite:
                    self.vector_store.clear_collection()
                    logger.info("Cleared existing vector store data")
                
                # Add to vector store
                doc_ids = self.vector_store.add_chunks(chunks, embeddings)
                logger.info(f"Added {len(doc_ids)} documents to vector store")
                
                # Update indexed documents list
                self.indexed_documents.append({
                    'file_path': str(file_path),
                    'chunks_count': len(chunks),
                    'doc_ids': doc_ids,
                    'indexed_at': timer.start_time.isoformat()
                })
                
            return {
                'success': True,
                'message': f'Successfully ingested {file_path.name}',
                'chunks_created': len(chunks),
                'embeddings_shape': embeddings.shape,
                'doc_ids_count': len(doc_ids),
                'processing_time': timer.elapsed
            }
            
        except Exception as e:
            logger.error(f"Error ingesting document {file_path}: {str(e)}")
            return {
                'success': False,
                'message': f'Error ingesting document: {str(e)}',
                'chunks_created': 0,
                'processing_time': 0
            }
    
    def ingest_menu_data(self, data_dir: Union[str, Path] = None,
                        overwrite: bool = True) -> Dict[str, Any]:
        """
        Ingest menu data from the data directory.
        
        Args:
            data_dir (Union[str, Path], optional): Data directory path
            overwrite (bool): Whether to overwrite existing data
            
        Returns:
            Dict[str, Any]: Ingestion results
        """
        if data_dir is None:
            data_dir = Config.DATA_DIR
        
        data_dir = Path(data_dir)
        
        # Look for menu files
        menu_files = []
        for pattern in ['*menu*.csv', '*menu*.xlsx', 'Complete Menu.*']:
            menu_files.extend(data_dir.glob(pattern))
        
        if not menu_files:
            return {
                'success': False,
                'message': f'No menu files found in {data_dir}',
                'files_processed': 0
            }
        
        # Process the first menu file found
        menu_file = menu_files[0]
        return self.ingest_document(menu_file, overwrite=overwrite)
    
    def index_documents(self, documents: List[Dict[str, Any]], 
                       overwrite: bool = True) -> Dict[str, Any]:
        """
        Index a list of documents directly.
        
        Args:
            documents (List[Dict[str, Any]]): List of documents to index
            overwrite (bool): Whether to overwrite existing data
            
        Returns:
            Dict[str, Any]: Indexing results
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized")
        
        try:
            with Timer() as timer:
                logger.info(f"Indexing {len(documents)} documents")
                
                # Create chunks from documents
                chunks = self.chunker.chunk_documents(documents)
                logger.info(f"Created {len(chunks)} chunks")
                
                if not chunks:
                    return {
                        'success': False,
                        'message': 'No chunks created from documents',
                        'chunks_created': 0,
                        'processing_time': timer.elapsed
                    }
                
                # Generate embeddings
                embeddings = self.embedding_generator.encode_chunks(chunks)
                logger.info(f"Generated embeddings with shape: {embeddings.shape}")
                
                # Clear existing data if overwrite is True
                if overwrite:
                    self.vector_store.clear_collection()
                    logger.info("Cleared existing vector store data")
                
                # Add to vector store
                doc_ids = self.vector_store.add_chunks(chunks, embeddings)
                logger.info(f"Added {len(doc_ids)} documents to vector store")
                
                # Update indexed documents list
                self.indexed_documents.append({
                    'source': 'direct_documents',
                    'chunks_count': len(chunks),
                    'doc_ids': doc_ids,
                    'indexed_at': timer.start_time.isoformat()
                })
                
            return {
                'success': True,
                'message': f'Successfully indexed {len(documents)} documents',
                'chunks_created': len(chunks),
                'embeddings_shape': embeddings.shape,
                'doc_ids_count': len(doc_ids),
                'processing_time': timer.elapsed
            }
            
        except Exception as e:
            logger.error(f"Error indexing documents: {str(e)}")
            return {
                'success': False,
                'message': f'Error indexing documents: {str(e)}',
                'chunks_created': 0,
                'processing_time': 0
            }
    
    def query(self, question: str,
             top_k: int = 5,
             include_metadata: bool = True,
             return_sources: bool = False,
             return_detailed_timing: bool = False) -> Dict[str, Any]:
        """
        Query the RAG pipeline.
        
        Args:
            question (str): Question to ask
            top_k (int): Number of documents to retrieve
            include_metadata (bool): Whether to include metadata in context
            return_sources (bool): Whether to return source documents
            return_detailed_timing (bool): Whether to return detailed timing breakdown
            
        Returns:
            Dict[str, Any]: Query results
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized")
        
        try:
            with Timer() as total_timer:
                logger.info(f"Processing query: '{question[:50]}...'")
                
                # Time retrieval phase
                with Timer() as retrieval_timer:
                    retrieval_results = self.retrieval_service.retrieve(
                        question, top_k=top_k
                    )
                
                if not retrieval_results:
                    response = {
                        'success': True,
                        'answer': "I couldn't find any relevant information to answer your question. Could you please rephrase or ask about something else?",
                        'sources': [],
                        'retrieval_count': 0,
                        'processing_time': total_timer.elapsed
                    }
                    if return_detailed_timing:
                        response.update({
                            'retrieval_time': retrieval_timer.elapsed,
                            'generation_time': 0.0,
                            'total_time': total_timer.elapsed
                        })
                    return response
                
                # Time generation phase
                with Timer() as generation_timer:
                    answer = self.generation_service.generate_from_retrieval_results(
                        retrieval_results, 
                        question,
                        include_metadata=include_metadata
                    )
                
                # Prepare response
                response = {
                    'success': True,
                    'answer': answer,
                    'retrieval_count': len(retrieval_results),
                    'processing_time': total_timer.elapsed
                }
                
                # Add detailed timing if requested
                if return_detailed_timing:
                    response.update({
                        'retrieval_time': retrieval_timer.elapsed,
                        'generation_time': generation_timer.elapsed,
                        'total_time': total_timer.elapsed
                    })
                
                if return_sources:
                    sources = []
                    for result in retrieval_results:
                        source_info = {
                            'document': result.document,
                            'similarity_score': result.similarity_score,
                            'document_id': result.document_id
                        }
                        if include_metadata and result.metadata:
                            source_info['metadata'] = result.metadata
                        sources.append(source_info)
                    response['sources'] = sources
                
                logger.info(f"Query processed successfully in {total_timer.elapsed:.2f}s")
                return response
                
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            return {
                'success': False,
                'answer': f"An error occurred while processing your question: {str(e)}",
                'sources': [],
                'retrieval_count': 0,
                'processing_time': 0
            }
    
    def search_menu_items(self, query: str,
                         category: Optional[str] = None,
                         vegetarian: Optional[bool] = None,
                         price_range: Optional[tuple] = None,
                         top_k: int = 5) -> Dict[str, Any]:
        """
        Search for specific menu items.
        
        Args:
            query (str): Search query
            category (Optional[str]): Category filter
            vegetarian (Optional[bool]): Vegetarian filter
            price_range (Optional[tuple]): Price range filter
            top_k (int): Number of results
            
        Returns:
            Dict[str, Any]: Search results
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized")
        
        try:
            # Use the menu-specific search
            results = self.retrieval_service.search_menu_items(
                query=query,
                category=category,
                vegetarian=vegetarian,
                price_range=price_range,
                top_k=top_k
            )
            
            return {
                'success': True,
                'items': [
                    {
                        'document': result.document,
                        'metadata': result.metadata,
                        'similarity_score': result.similarity_score,
                        'document_id': result.document_id
                    }
                    for result in results
                ],
                'count': len(results)
            }
            
        except Exception as e:
            logger.error(f"Error searching menu items: {str(e)}")
            return {
                'success': False,
                'items': [],
                'count': 0,
                'error': str(e)
            }
    
    def get_recommendations(self, preferences: List[str] = None,
                          budget: float = None,
                          top_k: int = 3) -> Dict[str, Any]:
        """
        Get dish recommendations based on preferences.
        
        Args:
            preferences (List[str], optional): Dietary preferences
            budget (float, optional): Budget constraint
            top_k (int): Number of recommendations
            
        Returns:
            Dict[str, Any]: Recommendations
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized")
        
        try:
            # Get a broad set of menu items
            query = "menu items dishes food"
            if preferences:
                query += " " + " ".join(preferences)
            
            results = self.retrieval_service.retrieve(query, top_k=top_k * 2)
            
            if not results:
                return {
                    'success': False,
                    'recommendations': "No menu items found for recommendations."
                }
            
            # Generate recommendations
            recommendations = self.generation_service.recommend_dishes(
                results, 
                dietary_preferences=preferences,
                budget=budget
            )
            
            return {
                'success': True,
                'recommendations': recommendations,
                'based_on_items': len(results)
            }
            
        except Exception as e:
            logger.error(f"Error getting recommendations: {str(e)}")
            return {
                'success': False,
                'recommendations': f"Error generating recommendations: {str(e)}"
            }
    
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """
        Get pipeline statistics and information.
        
        Returns:
            Dict[str, Any]: Pipeline statistics
        """
        try:
            stats = {
                'is_initialized': self.is_initialized,
                'configuration': {
                    'embedding_model': self.embedding_model,
                    'vector_store_path': self.vector_store_path,
                    'chunk_size': self.chunk_size,
                    'chunk_overlap': self.chunk_overlap
                },
                'indexed_documents': len(self.indexed_documents),
                'total_chunks': sum(doc['chunks_count'] for doc in self.indexed_documents)
            }
            
            if self.is_initialized:
                # Get component stats
                if self.vector_store:
                    stats['vector_store'] = self.vector_store.get_collection_info()
                
                if self.embedding_generator:
                    stats['embedding_model_info'] = self.embedding_generator.get_model_info()
                
                if self.generation_service:
                    stats['generation_model_info'] = self.generation_service.get_model_info()
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting pipeline stats: {str(e)}")
            return {'error': str(e)}
    
    def export_data(self, export_path: Union[str, Path]):
        """
        Export pipeline data.
        
        Args:
            export_path (Union[str, Path]): Export file path
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized")
        
        export_path = Path(export_path)
        
        try:
            # Export vector store
            vector_export_path = export_path.parent / f"{export_path.stem}_vectors.json"
            self.vector_store.export_collection(vector_export_path)
            
            # Export pipeline metadata
            pipeline_data = {
                'configuration': {
                    'embedding_model': self.embedding_model,
                    'chunk_size': self.chunk_size,
                    'chunk_overlap': self.chunk_overlap
                },
                'indexed_documents': self.indexed_documents,
                'stats': self.get_pipeline_stats()
            }
            
            with open(export_path, 'w', encoding='utf-8') as f:
                json.dump(pipeline_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Pipeline data exported to {export_path}")
            
        except Exception as e:
            logger.error(f"Error exporting pipeline data: {str(e)}")
            raise


def create_pipeline(groq_api_key: str = None, **kwargs) -> RAGPipeline:
    """
    Factory function to create a RAG pipeline.
    
    Args:
        groq_api_key (str, optional): Groq API key
        **kwargs: Additional pipeline configuration
        
    Returns:
        RAGPipeline: Configured pipeline
    """
    return RAGPipeline(groq_api_key=groq_api_key, **kwargs)


if __name__ == "__main__":
    # Example usage
    try:
        # Create pipeline
        pipeline = create_pipeline()
        
        # Show pipeline stats
        stats = pipeline.get_pipeline_stats()
        print(f"Pipeline stats: {json.dumps(stats, indent=2)}")
        
        # Try to ingest menu data if available
        try:
            ingestion_result = pipeline.ingest_menu_data()
            print(f"\nIngestion result: {json.dumps(ingestion_result, indent=2)}")
            
            if ingestion_result['success']:
                # Test query
                test_query = "What chicken dishes do you have?"
                result = pipeline.query(test_query, return_sources=True)
                print(f"\nTest query: '{test_query}'")
                print(f"Answer: {result['answer']}")
                print(f"Sources: {len(result.get('sources', []))}")
                
        except Exception as e:
            print(f"Could not test with real data: {e}")
        
    except Exception as e:
        print(f"Error testing pipeline: {e}")
        import traceback
        traceback.print_exc()