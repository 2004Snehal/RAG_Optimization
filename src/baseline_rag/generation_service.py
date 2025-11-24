"""LLM generation service using Groq API."""

from groq import Groq
from typing import List, Dict, Any, Optional
import logging
import time
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GenerationService:
    """Service for generating responses using Groq LLM."""
    
    def __init__(self, api_key: str, model_name: str = "llama-3.1-8b-instant",
                 custom_prompt_file: str = None):
        """
        Initialize the generation service.
        
        Args:
            api_key (str): Groq API key
            model_name (str): Name of the Groq model to use
            custom_prompt_file (str, optional): Path to custom system prompt file
        """
        self.api_key = api_key
        self.model_name = model_name
        self.client = None
        self.default_max_tokens = 1024
        self.default_temperature = 0.7
        self.custom_system_prompt = None
        
        # Load custom prompt if provided
        if custom_prompt_file:
            self._load_custom_prompt(custom_prompt_file)
        
        # Initialize Groq client
        self._initialize_client()
    
    def _load_custom_prompt(self, prompt_file: str):
        """Load custom system prompt from file."""
        try:
            prompt_path = Path(prompt_file)
            if prompt_path.exists():
                with open(prompt_path, 'r', encoding='utf-8') as f:
                    self.custom_system_prompt = f.read().strip()
                logger.info(f"Loaded custom system prompt from {prompt_file}")
            else:
                logger.warning(f"Custom prompt file not found: {prompt_file}")
        except Exception as e:
            logger.error(f"Error loading custom prompt: {e}")
    
    def _initialize_client(self):
        """Initialize the Groq client."""
        try:
            if not self.api_key:
                raise ValueError("Groq API key is required")
            
            self.client = Groq(api_key=self.api_key)
            logger.info(f"Groq client initialized with model: {self.model_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize Groq client: {str(e)}")
            raise
    
    def generate_response(self, context: str, query: str,
                         max_tokens: int = None,
                         temperature: float = None,
                         system_prompt: str = None,
                         return_timing: bool = False) -> str:
        """
        Generate a response based on context and query.
        
        Args:
            context (str): Context information for the response
            query (str): User query
            max_tokens (int, optional): Maximum tokens in response
            temperature (float, optional): Generation temperature
            system_prompt (str, optional): Custom system prompt
            return_timing (bool): Whether to return timing information
            
        Returns:
            str or tuple: Generated response, or (response, generation_time) if return_timing=True
        """
        if max_tokens is None:
            max_tokens = self.default_max_tokens
        
        if temperature is None:
            temperature = self.default_temperature
        
        # Use custom prompt if available, otherwise use provided or default
        if system_prompt is None:
            if self.custom_system_prompt:
                # Format the custom prompt with context and query
                formatted_prompt = self.custom_system_prompt.format(context=context, query=query)
                system_prompt = "You are TikkaTalk, the AI assistant for Truly Desi food truck."
                user_prompt = formatted_prompt
            else:
                system_prompt = "You are a helpful assistant. Use the following context to answer the question accurately and concisely."
                user_prompt = f"""Context: {context}

Question: {query}

Please answer the question based on the provided context. If the context doesn't contain enough information to answer the question, please say so."""
        else:
            # Custom system prompt provided
            user_prompt = f"""Context: {context}

Question: {query}

Please answer the question based on the provided context."""
        
        try:
            logger.info(f"Generating response for query: '{query[:50]}...'")
            
            # Start timing for generation
            generation_start = time.perf_counter()
            
            # Call Groq API
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                model=self.model_name,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            generation_time = time.perf_counter() - generation_start
            
            response = chat_completion.choices[0].message.content
            logger.info("Response generated successfully")
            
            if return_timing:
                return response.strip(), generation_time
            return response.strip()
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            raise
    
    def generate_from_retrieval_results(self, results: List['RetrievalResult'], 
                                      query: str,
                                      max_context_length: int = 3000,
                                      include_metadata: bool = True) -> str:
        """
        Generate response from retrieval results.
        
        Args:
            results (List[RetrievalResult]): Retrieved documents
            query (str): User query
            max_context_length (int): Maximum context length in characters
            include_metadata (bool): Whether to include metadata in context
            
        Returns:
            str: Generated response
        """
        if not results:
            return "I couldn't find any relevant information to answer your question."
        
        # Build context from retrieval results
        context_parts = []
        total_length = 0
        
        for i, result in enumerate(results):
            # Format the document
            doc_text = f"Document {i+1}: {result.document}"
            
            # Add metadata if requested
            if include_metadata and result.metadata:
                metadata_text = []
                for key, value in result.metadata.items():
                    if key not in ['chunk_index', 'start_char', 'end_char', 'chunk_length']:
                        metadata_text.append(f"{key}: {value}")
                
                if metadata_text:
                    doc_text += f" (Metadata: {', '.join(metadata_text)})"
            
            # Check if adding this document would exceed max length
            if total_length + len(doc_text) > max_context_length:
                break
            
            context_parts.append(doc_text)
            total_length += len(doc_text)
        
        context = "\n\n".join(context_parts)
        
        return self.generate_response(context, query)
    
    def generate_menu_response(self, results: List['RetrievalResult'],
                             query: str) -> str:
        """
        Generate a menu-specific response.
        
        Args:
            results (List[RetrievalResult]): Menu item retrieval results
            query (str): User query about menu
            
        Returns:
            str: Generated menu response
        """
        if not results:
            return "I couldn't find any menu items matching your request. Could you please try a different search term?"
        
        # Create menu-specific system prompt
        system_prompt = """You are a helpful restaurant assistant. Use the provided menu information to answer customer questions about food items, prices, ingredients, and recommendations. Be friendly and informative, and mention specific menu items, prices, and details when relevant."""
        
        # Build context with menu item formatting
        context_parts = []
        
        for i, result in enumerate(results):
            item_info = [f"Menu Item {i+1}: {result.document}"]
            
            # Add price and category if available
            if result.metadata:
                if 'price' in result.metadata:
                    item_info.append(f"Price: {result.metadata['price']}")
                if 'category' in result.metadata:
                    item_info.append(f"Category: {result.metadata['category']}")
                if 'vegetarian' in result.metadata:
                    veg_status = "Vegetarian" if result.metadata['vegetarian'] else "Non-vegetarian"
                    item_info.append(f"Type: {veg_status}")
            
            context_parts.append(" | ".join(item_info))
        
        context = "\n\n".join(context_parts)
        
        return self.generate_response(context, query, system_prompt=system_prompt)
    
    def generate_with_conversation_history(self, context: str, query: str,
                                         conversation_history: List[Dict[str, str]],
                                         max_history: int = 3) -> str:
        """
        Generate response considering conversation history.
        
        Args:
            context (str): Context information
            query (str): Current query
            conversation_history (List[Dict[str, str]]): Previous conversation
            max_history (int): Maximum number of previous exchanges to consider
            
        Returns:
            str: Generated response
        """
        # Build messages with conversation history
        messages = [
            {"role": "system", "content": "You are a helpful assistant. Use the provided context and conversation history to answer questions accurately."}
        ]
        
        # Add recent conversation history
        recent_history = conversation_history[-max_history:] if conversation_history else []
        
        for exchange in recent_history:
            if 'user' in exchange:
                messages.append({"role": "user", "content": exchange['user']})
            if 'assistant' in exchange:
                messages.append({"role": "assistant", "content": exchange['assistant']})
        
        # Add current query with context
        current_prompt = f"""Context: {context}

Question: {query}

Please answer based on the context and our previous conversation."""
        
        messages.append({"role": "user", "content": current_prompt})
        
        try:
            chat_completion = self.client.chat.completions.create(
                messages=messages,
                model=self.model_name,
                max_tokens=self.default_max_tokens,
                temperature=self.default_temperature
            )
            
            response = chat_completion.choices[0].message.content
            return response.strip()
            
        except Exception as e:
            logger.error(f"Error generating response with history: {str(e)}")
            # Fallback to regular generation
            return self.generate_response(context, query)
    
    def stream_response(self, context: str, query: str,
                       system_prompt: str = None):
        """
        Generate a streaming response.
        
        Args:
            context (str): Context information
            query (str): User query
            system_prompt (str, optional): Custom system prompt
            
        Yields:
            str: Response chunks
        """
        if system_prompt is None:
            system_prompt = "You are a helpful assistant. Use the following context to answer the question accurately and concisely."
        
        user_prompt = f"""Context: {context}

Question: {query}

Please answer the question based on the provided context."""
        
        try:
            stream = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                model=self.model_name,
                max_tokens=self.default_max_tokens,
                temperature=self.default_temperature,
                stream=True
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            logger.error(f"Error in streaming response: {str(e)}")
            yield f"Error: {str(e)}"
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model and service.
        
        Returns:
            Dict[str, Any]: Model information
        """
        return {
            'model_name': self.model_name,
            'provider': 'Groq',
            'default_max_tokens': self.default_max_tokens,
            'default_temperature': self.default_temperature
        }


class MenuGenerationService(GenerationService):
    """Specialized generation service for menu-related queries."""
    
    def __init__(self, api_key: str, model_name: str = "llama-3.1-8b-instant", 
                 custom_prompt_file: str = None):
        super().__init__(api_key, model_name, custom_prompt_file)
    
    def recommend_dishes(self, results: List['RetrievalResult'],
                        dietary_preferences: List[str] = None,
                        budget: float = None) -> str:
        """
        Generate dish recommendations based on preferences.
        
        Args:
            results (List[RetrievalResult]): Available menu items
            dietary_preferences (List[str], optional): Dietary restrictions/preferences
            budget (float, optional): Budget constraint
            
        Returns:
            str: Recommendation response
        """
        # Filter results based on preferences
        filtered_results = results
        
        if dietary_preferences:
            # Filter based on dietary preferences (simple keyword matching)
            filtered_results = []
            for result in results:
                doc_lower = result.document.lower()
                metadata = result.metadata or {}
                
                include_item = True
                for pref in dietary_preferences:
                    pref_lower = pref.lower()
                    if pref_lower in ['vegetarian', 'veg'] and not metadata.get('vegetarian', False):
                        include_item = False
                        break
                    elif pref_lower in ['non-vegetarian', 'non-veg'] and metadata.get('vegetarian', False):
                        include_item = False
                        break
                
                if include_item:
                    filtered_results.append(result)
        
        if budget:
            # Filter by budget
            budget_filtered = []
            for result in filtered_results:
                price = result.metadata.get('price') if result.metadata else None
                if price is None or float(price) <= budget:
                    budget_filtered.append(result)
            filtered_results = budget_filtered
        
        if not filtered_results:
            return "I couldn't find any menu items that match your preferences and budget. Would you like to try different criteria?"
        
        # Generate recommendation
        system_prompt = """You are a knowledgeable restaurant recommendation assistant. Based on the menu items provided, give personalized recommendations. Consider the customer's preferences, mention specific dishes with prices, and explain why you're recommending them."""
        
        pref_text = f" (Preferences: {', '.join(dietary_preferences)})" if dietary_preferences else ""
        budget_text = f" (Budget: up to ${budget})" if budget else ""
        
        query = f"Please recommend some dishes from the menu{pref_text}{budget_text}."
        
        return self.generate_from_retrieval_results(
            filtered_results, query, include_metadata=True
        )
    
    def explain_dish(self, dish_result: 'RetrievalResult') -> str:
        """
        Generate a detailed explanation of a dish.
        
        Args:
            dish_result (RetrievalResult): Single dish result
            
        Returns:
            str: Detailed dish explanation
        """
        system_prompt = """You are a knowledgeable food expert. Provide a detailed and appetizing description of the dish, including ingredients, preparation style, taste profile, and any interesting facts about the cuisine."""
        
        query = "Please provide a detailed description of this dish, including its ingredients, preparation, and what makes it special."
        
        return self.generate_from_retrieval_results([dish_result], query)


def create_generation_service(api_key: str, 
                            model_name: str = "llama-3.1-8b-instant",
                            service_type: str = "menu",
                            custom_prompt_file: str = None) -> GenerationService:
    """
    Factory function to create a generation service.
    
    Args:
        api_key (str): Groq API key
        model_name (str): Model name to use
        service_type (str): Type of service ("menu" or "generic")
        custom_prompt_file (str, optional): Path to custom prompt file
        
    Returns:
        GenerationService: Configured generation service
    """
    # Use TikkaTalk prompt by default for menu service
    if service_type == "menu" and custom_prompt_file is None:
        from ..utils.config import Config
        prompt_file = Config.PROJECT_ROOT / "prompt.txt"
        if prompt_file.exists():
            custom_prompt_file = str(prompt_file)
    
    if service_type == "menu":
        return MenuGenerationService(api_key, model_name, custom_prompt_file)
    else:
        return GenerationService(api_key, model_name, custom_prompt_file)


if __name__ == "__main__":
    # Example usage
    try:
        from ..utils.config import Config
        
        # Create generation service
        gen_service = create_generation_service(Config.GROQ_API_KEY, service_type="menu")
        
        # Show model info
        info = gen_service.get_model_info()
        print(f"Generation service info: {info}")
        
        # Test basic generation (if API key is available)
        if Config.GROQ_API_KEY and Config.GROQ_API_KEY != "your_groq_api_key_here":
            test_context = "Menu Item: Chicken Tikka Masala - Tender chicken pieces in a creamy tomato-based sauce with aromatic spices. Price: $15.99"
            test_query = "What is Chicken Tikka Masala and how much does it cost?"
            
            try:
                response = gen_service.generate_response(test_context, test_query)
                print(f"\nTest Query: {test_query}")
                print(f"Response: {response}")
            except Exception as e:
                print(f"Error generating test response: {e}")
        else:
            print("Groq API key not configured - skipping live test")
        
    except Exception as e:
        print(f"Error testing generation service: {e}")
        import traceback
        traceback.print_exc()
