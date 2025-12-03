import os

# Global flag to indicate whether the system is in evaluation mode
evaluation_mode = False

class AppConfig:
    """
    Application configuration settings for Policy Insurance RAG system.
    """
    # Path to your OpenAI API key file
    OPENAI_API_KEY_PATH = os.getenv("OPENAI_API_KEY_PATH", "./OpenAI_API_Key.txt")

    @classmethod
    def load_openai_api_key(cls):
        """
        Load OpenAI API key from a file and set it in the environment.
        """
        try:
            with open(cls.OPENAI_API_KEY_PATH, "r") as f:
                api_key = f.read().strip()
                # Clean unwanted spaces/newlines
                api_key = ' '.join(api_key.split())
                os.environ["OPENAI_API_KEY"] = api_key
                return api_key
        except FileNotFoundError:
            raise Exception(f"OpenAI API key file not found at {cls.OPENAI_API_KEY_PATH}")
        except Exception as e:
            raise Exception(f"Error while loading OpenAI API key: {str(e)}")
        
    @classmethod
    def getDocumentFolder(cls):
        """
        Get the path where uploaded documents are stored.

        Returns:
            str: Path to the document upload folder.
        """
        return os.getenv("UPLOAD_FOLDER", "app/data/Sample-Insurance Documents")
    
    @classmethod
    def getChromaDbCollectionName(cls):
        """
        Get the name of the ChromaDB collection to use for vector storage.

        Returns:
            str: Name of the ChromaDB collection.
        """
        return os.getenv("CHROMA_DB_COLLECTION", "policy_insurance_documents")
    
    @classmethod
    def getChromaDbCollectionNameForNodes(cls):
        """
        Get the name of the ChromaDB collection to use for vector storage.

        Returns:
            str: Name of the ChromaDB collection.
        """
        return os.getenv("CHROMA_DB_NODES_COLLECTION", "policy_insurance_documents_nodes")
    
    @classmethod
    def getChromaDbStoragePath(cls):
        """
        Get the file system path where ChromaDB will persist stored vectors.

        Returns:
            str: Path to ChromaDB storage directory.
        """
        return os.getenv("CHROMA_DB_STORAGE_PATH", "./chroma_storage")
    
    @classmethod
    def getStorageServiceType(cls):
        """
        Get the type of storage service to use for vector storage (e.g., ChromaDB, FAISS).

        Returns:
            str: Name of the storage service type.
        """
        return os.getenv("VECTOR_DB_TYPE", "ChromaDB")
    
    @classmethod
    def setEvaluationMode(cls, value: bool):
        """
        Set the evaluation mode flag.
        Args:
            value (bool): True if evaluation mode should be enabled, False otherwise.
        """
        global evaluation_mode
        evaluation_mode = value

    @classmethod
    def getEvaluationMode(cls) -> bool:
        """
        Get the current evaluation mode flag.
        Returns:
            bool: True if evaluation mode is enabled, False otherwise.
        """
        global evaluation_mode
        return evaluation_mode

# Load once globally when settings.py is imported
OPENAI_API_KEY = AppConfig.load_openai_api_key()