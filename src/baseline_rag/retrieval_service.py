"""Retrieval service for finding relevant documents."""

import numpy as np
from typing import List, Dict, Any, Optional, Union
import logging
from dataclasses import dataclass

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    """Represents a retrieval result with document and metadata."""
    document: str
    metadata: Dict[str, Any]
    similarity_score: float
    document_id: str
    
    def __str__(self):
        return f"Doc {self.document_id}: {self.document[:100]}... (score: {self.similarity_score:.3f})"

class RetrievalService:
    """Service for retrieving relevant documents from vector store."""
    
    def __init__(self, vector_store, embedding_generator):
        """
        Initialize the retrieval service.
        
        Args:
            vector_store: Vector store instance
            embedding_generator: Embedding generator instance
        """
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.default_top_k = 5
    
    def retrieve(self, query: str, 
                top_k: int = None,
                metadata_filter: Optional[Dict[str, Any]] = None,
                similarity_threshold: float = 0.0) -> List[RetrievalResult]:
        """
        Retrieve the most relevant documents for a query.
        
        Args:
            query (str): Search query
            top_k (int, optional): Number of documents to retrieve
            metadata_filter (Optional[Dict[str, Any]]): Metadata filter conditions
            similarity_threshold (float): Minimum similarity score
            
        Returns:
            List[RetrievalResult]: List of relevant documents
        """
        if top_k is None:
            top_k = self.default_top_k
        
        try:
            logger.info(f"Retrieving documents for query: '{query[:50]}...'")
            
            # Query the vector store
            results = self.vector_store.query(
                query_text=query,
                n_results=top_k,
                where=metadata_filter
            )
            
            # Convert to RetrievalResult objects
            retrieval_results = []
            
            if results['documents'][0]:  # Check if we have results
                for i in range(len(results['documents'][0])):
                    # Calculate similarity score from distance
                    # ChromaDB returns cosine distance (0-2), convert to similarity (0-1)
                    distance = results['distances'][0][i]
                    similarity = 1.0 - (distance / 2.0)  # Proper cosine similarity conversion
                    
                    # Apply similarity threshold
                    if similarity >= similarity_threshold:
                        result = RetrievalResult(
                            document=results['documents'][0][i],
                            metadata=results['metadatas'][0][i],
                            similarity_score=similarity,
                            document_id=results['ids'][0][i]
                        )
                        retrieval_results.append(result)
            
            logger.info(f"Retrieved {len(retrieval_results)} documents")
            return retrieval_results
            
        except Exception as e:
            logger.error(f"Error during retrieval: {str(e)}")
            raise
    
    def retrieve_with_embedding(self, query_embedding: np.ndarray,
                               top_k: int = None,
                               metadata_filter: Optional[Dict[str, Any]] = None,
                               similarity_threshold: float = 0.0) -> List[RetrievalResult]:
        """
        Retrieve documents using a pre-computed query embedding.
        
        Args:
            query_embedding (np.ndarray): Pre-computed query embedding
            top_k (int, optional): Number of documents to retrieve
            metadata_filter (Optional[Dict[str, Any]]): Metadata filter conditions
            similarity_threshold (float): Minimum similarity score
            
        Returns:
            List[RetrievalResult]: List of relevant documents
        """
        if top_k is None:
            top_k = self.default_top_k
        
        try:
            logger.info("Retrieving documents using pre-computed embedding")
            
            # Query the vector store with embedding
            results = self.vector_store.query(
                query_embedding=query_embedding,
                n_results=top_k,
                where=metadata_filter
            )
            
            # Convert to RetrievalResult objects
            retrieval_results = []
            
            if results['documents'][0]:
                for i in range(len(results['documents'][0])):
                    distance = results['distances'][0][i]
                    similarity = 1.0 - (distance / 2.0)  # Proper cosine similarity conversion
                    
                    if similarity >= similarity_threshold:
                        result = RetrievalResult(
                            document=results['documents'][0][i],
                            metadata=results['metadatas'][0][i],
                            similarity_score=similarity,
                            document_id=results['ids'][0][i]
                        )
                        retrieval_results.append(result)
            
            logger.info(f"Retrieved {len(retrieval_results)} documents")
            return retrieval_results
            
        except Exception as e:
            logger.error(f"Error during retrieval with embedding: {str(e)}")
            raise
    
    def retrieve_by_category(self, query: str, category: str,
                           top_k: int = None) -> List[RetrievalResult]:
        """
        Retrieve documents filtered by category.
        
        Args:
            query (str): Search query
            category (str): Category to filter by
            top_k (int, optional): Number of documents to retrieve
            
        Returns:
            List[RetrievalResult]: Filtered retrieval results
        """
        metadata_filter = {"category": category}
        return self.retrieve(query, top_k, metadata_filter)
    
    def get_similar_documents(self, document_id: str,
                            top_k: int = None,
                            exclude_self: bool = True) -> List[RetrievalResult]:
        """
        Find documents similar to a given document.
        
        Args:
            document_id (str): ID of the reference document
            top_k (int, optional): Number of similar documents to find
            exclude_self (bool): Whether to exclude the reference document
            
        Returns:
            List[RetrievalResult]: Similar documents
        """
        if top_k is None:
            top_k = self.default_top_k
        
        try:
            # Get the reference document
            ref_doc = self.vector_store.get_by_ids([document_id])
            
            if not ref_doc['documents']:
                logger.warning(f"Document with ID {document_id} not found")
                return []
            
            # Use the document text as query
            ref_text = ref_doc['documents'][0]
            
            # Retrieve similar documents
            results = self.retrieve(ref_text, top_k + (1 if exclude_self else 0))
            
            # Exclude the reference document if requested
            if exclude_self:
                results = [r for r in results if r.document_id != document_id]
                results = results[:top_k]  # Ensure we don't exceed top_k
            
            return results
            
        except Exception as e:
            logger.error(f"Error finding similar documents: {str(e)}")
            raise
    
    def batch_retrieve(self, queries: List[str],
                      top_k: int = None) -> List[List[RetrievalResult]]:
        """
        Retrieve documents for multiple queries.
        
        Args:
            queries (List[str]): List of search queries
            top_k (int, optional): Number of documents per query
            
        Returns:
            List[List[RetrievalResult]]: Results for each query
        """
        if top_k is None:
            top_k = self.default_top_k
        
        results = []
        for query in queries:
            query_results = self.retrieve(query, top_k)
            results.append(query_results)
        
        return results
    
    def search_with_reranking(self, query: str,
                            initial_top_k: int = 20,
                            final_top_k: int = 5) -> List[RetrievalResult]:
        """
        Two-stage retrieval with reranking.
        
        Args:
            query (str): Search query
            initial_top_k (int): Number of documents in initial retrieval
            final_top_k (int): Number of documents after reranking
            
        Returns:
            List[RetrievalResult]: Reranked results
        """
        # First stage: retrieve more documents
        initial_results = self.retrieve(query, initial_top_k)
        
        if len(initial_results) <= final_top_k:
            return initial_results
        
        # Second stage: rerank using embeddings
        try:
            # Generate query embedding
            query_embedding = self.embedding_generator.encode_text(query)[0]
            
            # Generate embeddings for retrieved documents
            docs = [r.document for r in initial_results]
            doc_embeddings = self.embedding_generator.encode_text(docs)
            
            # Compute similarities
            similarities = []
            for doc_emb in doc_embeddings:
                sim = self.embedding_generator.compute_similarity(query_embedding, doc_emb)
                similarities.append(sim)
            
            # Update similarity scores and sort
            for i, result in enumerate(initial_results):
                result.similarity_score = similarities[i]
            
            # Sort by similarity and return top results
            reranked_results = sorted(initial_results, 
                                    key=lambda x: x.similarity_score, 
                                    reverse=True)
            
            return reranked_results[:final_top_k]
            
        except Exception as e:
            logger.warning(f"Reranking failed, returning initial results: {str(e)}")
            return initial_results[:final_top_k]
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the retrieval system.
        
        Returns:
            Dict[str, Any]: Retrieval statistics
        """
        try:
            vector_store_info = self.vector_store.get_collection_info()
            embedding_info = self.embedding_generator.get_model_info()
            
            return {
                'vector_store': vector_store_info,
                'embedding_model': embedding_info,
                'default_top_k': self.default_top_k
            }
        except Exception as e:
            logger.error(f"Error getting retrieval stats: {str(e)}")
            return {}


class MenuRetrievalService(RetrievalService):
    """Specialized retrieval service for menu data."""
    
    def search_menu_items(self, query: str,
                         category: Optional[str] = None,
                         vegetarian: Optional[bool] = None,
                         price_range: Optional[tuple] = None,
                         top_k: int = None) -> List[RetrievalResult]:
        """
        Search menu items with additional filtering options.
        
        Args:
            query (str): Search query
            category (Optional[str]): Menu category filter
            vegetarian (Optional[bool]): Vegetarian filter
            price_range (Optional[tuple]): (min_price, max_price) range
            top_k (int, optional): Number of results
            
        Returns:
            List[RetrievalResult]: Filtered search results
        """
        # Build metadata filter
        metadata_filter = {}
        
        if category is not None:
            metadata_filter['category'] = category
        
        if vegetarian is not None:
            metadata_filter['vegetarian'] = vegetarian
        
        # Retrieve with metadata filter
        results = self.retrieve(query, top_k, metadata_filter)
        
        # Post-process for price filtering (since ChromaDB has limited numeric filtering)
        if price_range and results:
            min_price, max_price = price_range
            filtered_results = []
            
            for result in results:
                price = result.metadata.get('price')
                if price is not None:
                    try:
                        price_val = float(price)
                        if min_price <= price_val <= max_price:
                            filtered_results.append(result)
                    except (ValueError, TypeError):
                        continue
                else:
                    # Include items without price info
                    filtered_results.append(result)
            
            return filtered_results
        
        return results
    
    def recommend_similar_items(self, item_name: str,
                              top_k: int = 3) -> List[RetrievalResult]:
        """
        Recommend items similar to a given menu item.
        
        Args:
            item_name (str): Name of the reference item
            top_k (int): Number of recommendations
            
        Returns:
            List[RetrievalResult]: Similar menu items
        """
        # Use the item name as query to find similar items
        return self.retrieve(item_name, top_k)
    
    def search_by_ingredients(self, ingredients: List[str],
                            top_k: int = None) -> List[RetrievalResult]:
        """
        Search for menu items by ingredients.
        
        Args:
            ingredients (List[str]): List of ingredients to search for
            top_k (int, optional): Number of results
            
        Returns:
            List[RetrievalResult]: Menu items containing ingredients
        """
        # Create query from ingredients
        query = " ".join(ingredients)
        return self.retrieve(query, top_k)


def create_retrieval_service(vector_store, embedding_generator, 
                           service_type: str = "menu") -> RetrievalService:
    """
    Factory function to create a retrieval service.
    
    Args:
        vector_store: Vector store instance
        embedding_generator: Embedding generator instance
        service_type (str): Type of service ("menu" or "generic")
        
    Returns:
        RetrievalService: Configured retrieval service
    """
    if service_type == "menu":
        return MenuRetrievalService(vector_store, embedding_generator)
    else:
        return RetrievalService(vector_store, embedding_generator)


if __name__ == "__main__":
    # Example usage
    try:
        from .vector_store import create_vector_store
        from .embeddings import create_embedding_generator
        
        # Create components
        vector_store = create_vector_store("menu")
        embedding_generator = create_embedding_generator()
        
        # Create retrieval service
        retrieval_service = create_retrieval_service(
            vector_store, embedding_generator, "menu"
        )
        
        # Show stats
        stats = retrieval_service.get_retrieval_stats()
        print(f"Retrieval service stats: {stats}")
        
        # Test retrieval (if there are documents in the store)
        try:
            results = retrieval_service.retrieve("chicken curry", top_k=3)
            print(f"\nRetrieved {len(results)} documents for 'chicken curry':")
            for i, result in enumerate(results):
                print(f"  {i+1}: {result}")
        except Exception as e:
            print(f"No documents to retrieve or error: {e}")
        
    except Exception as e:
        print(f"Error testing retrieval service: {e}")
        import traceback
        traceback.print_exc()
