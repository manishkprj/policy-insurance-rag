import warnings
import logging

from app.config.settings import AppConfig
from app.vector_store.storage_service_manager import StorageServiceManager
warnings.filterwarnings('ignore')

from llama_index.core import VectorStoreIndex, StorageContext
from app.vector_store.chromadb_service import ChromaDBService

def build_vector_index(nodes):
    """
    Build a VectorStoreIndex from parsed nodes and persist embeddings into ChromaDB.

    Args:
        nodes: List of parsed document nodes.

    Returns:
        index: VectorStoreIndex object connected to Chroma.
    """
    # Set up ChromaDB service
    storage_service = StorageServiceManager(collection_name= AppConfig.getChromaDbCollectionName(), 
                                     persist_path=AppConfig.getChromaDbStoragePath())
    
    vector_store = storage_service.get_vector_store()

    # Create storage context
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Build VectorStoreIndex with storage context
    index = VectorStoreIndex(nodes, storage_context=storage_context)

    # Log the actual embedding model used
    embed_model = index._embed_model
    logging.info(f"Embedding model used by VectorStoreIndex: {type(embed_model).__name__}")
    logging.info("✅ VectorStoreIndex created successfully with ChromaDB persistent backend.")

    return index

def load_existing_vector_index():
    """
    Load an existing VectorStoreIndex from ChromaDB without re-indexing documents.

    Returns:
        index: VectorStoreIndex object connected to existing ChromaDB collection.
    """
    storage_service = StorageServiceManager(collection_name= AppConfig.getChromaDbCollectionName(),
                                     persist_path= AppConfig.getChromaDbStoragePath())
    
    vector_store = storage_service.get_vector_store()

    # Build VectorStoreIndex from existing vector store
    index = VectorStoreIndex.from_vector_store(vector_store)

    # Log the embedding model used
    embed_model = index._embed_model
    logging.info(f"Embedding model used by existing VectorStoreIndex: {type(embed_model).__name__}")
    logging.info("✅ Existing VectorStoreIndex loaded successfully from ChromaDB.")

    return index
