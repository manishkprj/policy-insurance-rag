import warnings

from app.config.settings import AppConfig
from app.vector_store.storage_service_manager import StorageServiceManager
warnings.filterwarnings('ignore')

from llama_index.core import SimpleDirectoryReader

def load_documents(input_dir: str = "app/data/Sample-Insurance Documents"):
    """
    Load documents from the specified directory and return them.
    """
    reader = SimpleDirectoryReader(input_dir=input_dir)
    documents = reader.load_data()
    
    chroma_service = StorageServiceManager(collection_name=AppConfig.getChromaDbCollectionNameForNodes(), persist_path=AppConfig.getChromaDbStoragePath())
    
    chroma_service.save_documents(documents)
    
    print(f"✅ Loaded {len(documents)} documents.")
    return documents