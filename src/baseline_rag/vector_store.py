"""Vector database setup and management using ChromaDB."""

import chromadb
from chromadb.config import Settings
import numpy as np
from typing import List, Dict, Any, Optional, Union
import logging
from pathlib import Path
import json
import uuid

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorStore:
    """ChromaDB-based vector store for RAG pipeline."""
    
    def __init__(self, persist_directory: str = "./chroma_db", collection_name: str = "menu_docs"):
        """
        Initialize the vector store.
        
        Args:
            persist_directory (str): Directory to persist the database
            collection_name (str): Name of the collection
        """
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self.client = None
        self.collection = None
        
        # Create directory if it doesn't exist
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize ChromaDB client and collection."""
        try:
            logger.info(f"Initializing ChromaDB client at {self.persist_directory}")
            
            # Create ChromaDB client with persistence
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Menu documents for RAG pipeline"}
            )
            
            logger.info(f"ChromaDB initialized. Collection: {self.collection_name}")
            logger.info(f"Current collection size: {self.collection.count()}")
            
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {str(e)}")
            raise
    
    def add_documents(self, documents: List[str], 
                     embeddings: Optional[np.ndarray] = None,
                     metadatas: Optional[List[Dict[str, Any]]] = None,
                     ids: Optional[List[str]] = None) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            documents (List[str]): List of document texts
            embeddings (Optional[np.ndarray]): Pre-computed embeddings
            metadatas (Optional[List[Dict[str, Any]]]): Document metadata
            ids (Optional[List[str]]): Document IDs
            
        Returns:
            List[str]: List of document IDs that were added
        """
        if not documents:
            logger.warning("No documents to add")
            return []
        
        # Generate IDs if not provided
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in documents]
        
        # Create empty metadata if not provided
        if metadatas is None:
            metadatas = [{} for _ in documents]
        
        # Ensure all metadata values are JSON serializable
        processed_metadatas = []
        for metadata in metadatas:
            processed_metadata = {}
            for key, value in metadata.items():
                # Convert non-serializable types to strings
                if isinstance(value, (int, float, str, bool, type(None))):
                    processed_metadata[key] = value
                else:
                    processed_metadata[key] = str(value)
            processed_metadatas.append(processed_metadata)
        
        try:
            logger.info(f"Adding {len(documents)} documents to vector store")
            
            if embeddings is not None:
                # Add with pre-computed embeddings
                self.collection.add(
                    documents=documents,
                    embeddings=embeddings.tolist(),
                    metadatas=processed_metadatas,
                    ids=ids
                )
            else:
                # Let ChromaDB compute embeddings
                self.collection.add(
                    documents=documents,
                    metadatas=processed_metadatas,
                    ids=ids
                )
            
            logger.info(f"Successfully added {len(documents)} documents")
            return ids
            
        except Exception as e:
            logger.error(f"Error adding documents: {str(e)}")
            raise
    
    def add_chunks(self, chunks: List['DocumentChunk'], 
                  embeddings: Optional[np.ndarray] = None) -> List[str]:
        """
        Add DocumentChunk objects to the vector store.
        
        Args:
            chunks (List[DocumentChunk]): List of document chunks
            embeddings (Optional[np.ndarray]): Pre-computed embeddings
            
        Returns:
            List[str]: List of document IDs that were added
        """
        if not chunks:
            return []
        
        # Extract data from chunks
        documents = [chunk.content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        ids = [chunk.chunk_id for chunk in chunks]
        
        return self.add_documents(documents, embeddings, metadatas, ids)
    
    def query(self, query_text: str = None, 
             query_embedding: np.ndarray = None,
             n_results: int = 5,
             where: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Query the vector store for similar documents.
        
        Args:
            query_text (str, optional): Query text
            query_embedding (np.ndarray, optional): Pre-computed query embedding
            n_results (int): Number of results to return
            where (Optional[Dict[str, Any]]): Metadata filter
            
        Returns:
            Dict[str, Any]: Query results
        """
        if query_text is None and query_embedding is None:
            raise ValueError("Either query_text or query_embedding must be provided")
        
        try:
            if query_embedding is not None:
                # Query with pre-computed embedding
                results = self.collection.query(
                    query_embeddings=[query_embedding.tolist()],
                    n_results=n_results,
                    where=where
                )
            else:
                # Query with text (let ChromaDB compute embedding)
                results = self.collection.query(
                    query_texts=[query_text],
                    n_results=n_results,
                    where=where
                )
            
            logger.info(f"Query returned {len(results['documents'][0])} results")
            return results
            
        except Exception as e:
            logger.error(f"Error querying vector store: {str(e)}")
            raise
    
    def get_by_ids(self, ids: List[str]) -> Dict[str, Any]:
        """
        Get documents by their IDs.
        
        Args:
            ids (List[str]): List of document IDs
            
        Returns:
            Dict[str, Any]: Retrieved documents
        """
        try:
            results = self.collection.get(ids=ids)
            logger.info(f"Retrieved {len(results['documents'])} documents by ID")
            return results
        except Exception as e:
            logger.error(f"Error retrieving documents by ID: {str(e)}")
            raise
    
    def delete_by_ids(self, ids: List[str]):
        """
        Delete documents by their IDs.
        
        Args:
            ids (List[str]): List of document IDs to delete
        """
        try:
            self.collection.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} documents")
        except Exception as e:
            logger.error(f"Error deleting documents: {str(e)}")
            raise
    
    def clear_collection(self):
        """Clear all documents from the collection."""
        try:
            # Delete the collection and recreate it
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Menu documents for RAG pipeline"}
            )
            logger.info("Collection cleared")
        except Exception as e:
            logger.error(f"Error clearing collection: {str(e)}")
            raise
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the collection.
        
        Returns:
            Dict[str, Any]: Collection information
        """
        try:
            count = self.collection.count()
            return {
                'collection_name': self.collection_name,
                'document_count': count,
                'persist_directory': str(self.persist_directory)
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {str(e)}")
            return {}
    
    def search_with_metadata_filter(self, query_text: str,
                                   metadata_filter: Dict[str, Any],
                                   n_results: int = 5) -> Dict[str, Any]:
        """
        Search with metadata filtering.
        
        Args:
            query_text (str): Query text
            metadata_filter (Dict[str, Any]): Metadata filter conditions
            n_results (int): Number of results to return
            
        Returns:
            Dict[str, Any]: Filtered search results
        """
        return self.query(
            query_text=query_text,
            n_results=n_results,
            where=metadata_filter
        )
    
    def export_collection(self, export_path: Union[str, Path]):
        """
        Export collection data to a JSON file.
        
        Args:
            export_path (Union[str, Path]): Path to export file
        """
        export_path = Path(export_path)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            # Get all documents
            all_data = self.collection.get()
            
            # Prepare export data
            export_data = {
                'collection_name': self.collection_name,
                'document_count': len(all_data['documents']),
                'documents': all_data['documents'],
                'metadatas': all_data['metadatas'],
                'ids': all_data['ids']
            }
            
            # Save to JSON
            with open(export_path, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Collection exported to {export_path}")
            
        except Exception as e:
            logger.error(f"Error exporting collection: {str(e)}")
            raise


class MenuVectorStore(VectorStore):
    """Specialized vector store for menu data."""
    
    def __init__(self, persist_directory: str = "./chroma_db"):
        super().__init__(persist_directory, "menu_items")
    
    def add_menu_chunks(self, chunks: List['DocumentChunk'],
                       embeddings: Optional[np.ndarray] = None) -> List[str]:
        """
        Add menu chunks with additional processing.
        
        Args:
            chunks (List[DocumentChunk]): Menu chunks
            embeddings (Optional[np.ndarray]): Pre-computed embeddings
            
        Returns:
            List[str]: Document IDs
        """
        # Add menu-specific metadata
        for chunk in chunks:
            chunk.metadata['content_type'] = 'menu_item'
            chunk.metadata['indexed_at'] = str(pd.Timestamp.now())
        
        return self.add_chunks(chunks, embeddings)
    
    def search_menu_items(self, query: str, 
                         category: Optional[str] = None,
                         price_range: Optional[tuple] = None,
                         n_results: int = 5) -> Dict[str, Any]:
        """
        Search menu items with category and price filtering.
        
        Args:
            query (str): Search query
            category (Optional[str]): Menu category filter
            price_range (Optional[tuple]): (min_price, max_price) filter
            n_results (int): Number of results
            
        Returns:
            Dict[str, Any]: Search results
        """
        # Build metadata filter
        where_filter = {}
        
        if category:
            where_filter['category'] = category
        
        # Note: ChromaDB metadata filtering has limitations with numeric ranges
        # For price filtering, we'd need to implement post-processing
        
        results = self.query(
            query_text=query,
            n_results=n_results,
            where=where_filter if where_filter else None
        )
        
        # Post-process for price filtering if needed
        if price_range and results['documents'][0]:
            min_price, max_price = price_range
            filtered_results = self._filter_by_price_range(results, min_price, max_price)
            return filtered_results
        
        return results
    
    def _filter_by_price_range(self, results: Dict[str, Any], 
                              min_price: float, max_price: float) -> Dict[str, Any]:
        """Filter results by price range."""
        filtered_docs = []
        filtered_metadatas = []
        filtered_distances = []
        filtered_ids = []
        
        for i, metadata in enumerate(results['metadatas'][0]):
            price = metadata.get('price')
            if price is not None:
                try:
                    price_val = float(price)
                    if min_price <= price_val <= max_price:
                        filtered_docs.append(results['documents'][0][i])
                        filtered_metadatas.append(metadata)
                        filtered_distances.append(results['distances'][0][i])
                        filtered_ids.append(results['ids'][0][i])
                except (ValueError, TypeError):
                    continue
        
        return {
            'documents': [filtered_docs],
            'metadatas': [filtered_metadatas],
            'distances': [filtered_distances],
            'ids': [filtered_ids]
        }


def create_vector_store(store_type: str = "menu", **kwargs) -> VectorStore:
    """
    Factory function to create a vector store.
    
    Args:
        store_type (str): Type of vector store ("menu" or "generic")
        **kwargs: Additional arguments for vector store
        
    Returns:
        VectorStore: Configured vector store
    """
    from ..utils.config import Config
    
    persist_dir = kwargs.get('persist_directory', Config.CHROMA_PERSIST_DIRECTORY)
    
    if store_type == "menu":
        return MenuVectorStore(persist_dir)
    else:
        collection_name = kwargs.get('collection_name', 'documents')
        return VectorStore(persist_dir, collection_name)


if __name__ == "__main__":
    # Example usage
    try:
        # Create vector store
        vector_store = create_vector_store("menu")
        
        # Show collection info
        info = vector_store.get_collection_info()
        print(f"Vector store info: {info}")
        
        # Test adding some sample documents
        sample_docs = [
            "Chicken Tikka Masala - Tender chicken in creamy tomato sauce",
            "Vegetable Biryani - Fragrant rice with mixed vegetables",
            "Butter Naan - Soft leavened bread with butter"
        ]
        
        sample_metadata = [
            {"category": "main_course", "price": 250, "vegetarian": False},
            {"category": "rice", "price": 180, "vegetarian": True},
            {"category": "bread", "price": 40, "vegetarian": True}
        ]
        
        # Add documents
        ids = vector_store.add_documents(sample_docs, metadatas=sample_metadata)
        print(f"Added documents with IDs: {ids}")
        
        # Test query
        results = vector_store.query("spicy chicken dish", n_results=2)
        print(f"\nQuery results:")
        for i, doc in enumerate(results['documents'][0]):
            print(f"  {i+1}: {doc}")
            print(f"     Metadata: {results['metadatas'][0][i]}")
            print(f"     Distance: {results['distances'][0][i]}")
        
        # Show updated info
        info = vector_store.get_collection_info()
        print(f"\nUpdated vector store info: {info}")
        
    except Exception as e:
        print(f"Error testing vector store: {e}")
        import traceback
        traceback.print_exc()
