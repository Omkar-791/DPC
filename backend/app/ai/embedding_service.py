"""
embedding_service.py
--------------------
AI Service responsible for generating vector embeddings for text elements.
Utilizes the sentence-transformers library with the all-MiniLM-L6-v2 model.
"""

from typing import Any, List, Optional
import os
import logging

# Keep Hugging Face downloads inside the project so Windows cache permissions
# do not prevent the first embedding request from completing.
MODEL_CACHE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "rag_index", "model_cache"))
os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
os.environ.setdefault("HF_HOME", MODEL_CACHE_DIR)

# Configuration
MODEL_NAME = "all-MiniLM-L6-v2"

# Global model instance for singleton-like behavior
_model_instance: Optional[Any] = None

logger = logging.getLogger(__name__)

def _get_model() -> Any:
    """
    Initializes and returns the singleton SentenceTransformer model instance.
    The model is loaded only once on first access.
    """
    global _model_instance
    if _model_instance is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise RuntimeError(
                "sentence-transformers is not installed. MiniLM semantic matching is optional and disabled by default."
            )
        logger.info(f"Loading transformer model: {MODEL_NAME}")
        try:
            _model_instance = SentenceTransformer(MODEL_NAME, cache_folder=MODEL_CACHE_DIR)
        except Exception as e:
            logger.error(f"Failed to load transformer model: {str(e)}")
            raise RuntimeError(f"Model initialization failure: {str(e)}")
    return _model_instance

def get_embedding(text: str) -> List[float]:
    """
    Generates a single vector embedding for the given input text.
    
    Args:
        text: The string to embed.
        
    Returns:
        List[float]: A 384-dimensional dense vector representing the semantic meaning of the text.
    """
    if not text or not text.strip():
        raise ValueError("Cannot generate embedding for empty text string.")
        
    model = _get_model()
    # model.encode returns a numpy array, convert to standard Python list for JSON/API compatibility
    embedding = model.encode(text, convert_to_numpy=True).tolist()
    return embedding

def get_batch_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Generates vector embeddings for a list of strings in batch.
    Optimized for multi-column or multi-clause processing.
    
    Args:
        texts: A list of strings to generate embeddings for.
        
    Returns:
        List[List[float]]: A list of 384-dimensional dense vectors.
    """
    if not texts:
        return []
        
    model = _get_model()
    # Batch encoding is significantly faster than looped single encodings
    embeddings = model.encode(texts, convert_to_numpy=True).tolist()
    return embeddings
