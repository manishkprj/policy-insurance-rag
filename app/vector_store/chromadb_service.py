import warnings
warnings.filterwarnings('ignore')

import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.schema import Document, TextNode

class ChromaDBService:
    """
    Service class to handle ChromaDB client and collection operations.
    """

    def __init__(self, collection_name="policy_insurance_documents", persist_path="./chroma_storage"):
        """
        Initialize persistent ChromaDB client and collection.
        Args:
            collection_name (str): Name of the Chroma collection.
            persist_path (str): Directory path where Chroma will store data.
        """
        # Initialize persistent Chroma client
        self.client = chromadb.PersistentClient(path=persist_path)
        self.collection_name = collection_name

        # Connect or create collection
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def get_vector_store(self):
        """
        Return ChromaVectorStore instance linked to the collection.
        """
        return ChromaVectorStore(chroma_collection=self.collection)

    def get_collection(self):
        """
        Return the raw Chroma collection (low-level access).
        """
        return self.collection

    def clear_collection(self):
        """
        Clear all documents from the collection.
        (Optional - useful for testing or re-indexing.)
        """
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def get_or_create_collection(self):
        """
        Create a new empty collection explicitly.
        Useful if you want to reset or create a new collection manually.
        """
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
    def save_documents(self, documents):
        """
        Save a list of documents into the ChromaDB collection.

        Args:
            documents (list): List of Document objects (each having .text and .metadata).
        """
        ids = []
        texts = []
        metadatas = []

        for idx, doc in enumerate(documents):
            ids.append(f"doc_{idx}")  # Create unique ID for each document
            texts.append(doc.text)
            metadatas.append(doc.metadata)

        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas
        )
        print(f"✅ Saved {len(documents)} documents into ChromaDB collection '{self.collection_name}'.")


    def load_documents(self):
        """
        Load and reconstruct Document objects from the ChromaDB collection.

        Returns:
            list: List of Document objects.
        """
        query_result = self.collection.get(include=["documents", "metadatas"])
        retrieved_documents = []

        for text, metadata in zip(query_result["documents"], query_result["metadatas"]):
            doc = Document(text=text, metadata=metadata)
            retrieved_documents.append(doc)

        print(f"✅ Retrieved {len(retrieved_documents)} documents from ChromaDB collection '{self.collection_name}'.")
        return retrieved_documents


    def save_evaluation_pack(self, eval_questions):
        """
        Save evaluation examples from a LabelledRagDataset object into the ChromaDB collection.

        Args:
            eval_questions (LabelledRagDataset): Dataset containing evaluation examples.
        """
        examples = eval_questions.examples  # Save only the first 30 examples to control size
        ids = []
        texts = []
        metadatas = []

        for idx, example in enumerate(examples):
            combined_text = f"Query: {example.query}\nGround Truth: {example.ground_truth}"
            ids.append(f"eval_node_{idx}")  # Unique ID
            texts.append(combined_text)
            metadatas.append({
                "query": example.query,
                "ground_truth": example.ground_truth,
                "contexts": [context.text for context in example.contexts]
            })

        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas
        )
        print(f"✅ Saved {len(examples)} evaluation examples into ChromaDB collection '{self.collection_name}'.")