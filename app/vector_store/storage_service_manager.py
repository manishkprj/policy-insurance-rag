from app.config.settings import AppConfig
from app.vector_store.chromadb_service import ChromaDBService
# from app.vector_store.faiss_service import FaissService (future when needed)

# Configuration variable
VECTOR_DB_TYPE = AppConfig.getStorageServiceType()  # Possible: "ChromaDB", "FAISS", "Pinecone", etc.

class StorageServiceManager:
    """
    Generic Storage Service Manager based on configuration.
    """

    def __init__(self, collection_name="policy_insurance_documents", persist_path="./storage"):
        self.collection_name = collection_name
        self.persist_path = persist_path
        self.service = self._initialize_service()

    def _initialize_service(self):
        if VECTOR_DB_TYPE == "ChromaDB":
            return ChromaDBService(collection_name=self.collection_name, persist_path=self.persist_path)
        
        # Future expansions
        # elif VECTOR_DB_TYPE == "FAISS":
        #     return FaissService(collection_name=self.collection_name, persist_path=self.persist_path)
        
        else:
            raise ValueError(f"Unsupported VECTOR_DB_TYPE: {VECTOR_DB_TYPE}")

    def get_vector_store(self):
        """
        Return the appropriate VectorStore from the selected service.
        """
        return self.service.get_vector_store()

    def get_collection(self):
        """
        Return the underlying collection (for low-level operations).
        """
        return self.service.get_collection()

    def clear_collection(self):
        """
        Clear documents in the collection.
        """
        return self.service.clear_collection()

    def get_or_create_collection(self):
        """
        Create a new collection explicitly.
        """
        return self.service.get_or_create_collection()
    
    def save_documents(self, documents):
        """
        Save new document explicitly.
        """
        return self.service.save_documents(documents)
    
    def load_documents(self):
        """
        Load and reconstruct Document objects from the DB.
        """
        return self.service.load_documents()

    def save_evaluation_pack(self, nodes):
        """
        Save a list of TextNode objects into the collection.
        """
        return self.service.save_evaluation_pack(nodes)
    
    def load_evaluation_pack(self):
        """
        Load and reconstruct TextNode objects from the collection.
        """
        return self.service.load_evaluation_pack()
