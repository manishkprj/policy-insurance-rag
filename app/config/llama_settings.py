# === Logging Helpers ===
def log_info(message):
    print(f"\033[92m✅ {message}\033[0m")  # Green color

def log_warning(message):
    print(f"\033[93m⚠️ {message}\033[0m")  # Yellow color

def log_error(message):
    print(f"\033[91m❌ {message}\033[0m")  # Red color
import warnings
warnings.filterwarnings('ignore')

from llama_index.core import Settings
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.node_parser import SentenceSplitter, SentenceWindowNodeParser, SemanticSplitterNodeParser, TokenTextSplitter, HierarchicalNodeParser, SimpleFileNodeParser
from app.config.settings import AppConfig
# === Configuration Variables ===
EMBEDDING_MODEL = "HuggingFace"    # Options: "OpenAI", "HuggingFace"
SPLITTER_TYPE = "SentenceSplitter"  # Options: "SentenceSplitter", "ContextWindowSplitter"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 100
NUM_OUTPUT = 512
CONTEXT_WINDOW = 3900

# === Helper functions to build objects dynamically ===

AppConfig.load_openai_api_key()

def get_embedding_model():
    if EMBEDDING_MODEL == "OpenAI":
        return OpenAIEmbedding()
    elif EMBEDDING_MODEL == "HuggingFace":
        return HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    else:
        raise ValueError(f"Unsupported embedding model: {EMBEDDING_MODEL}")

def get_node_parser():
    if SPLITTER_TYPE == "SentenceSplitter":
        return SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    elif SPLITTER_TYPE == "SentenceWindowNodeParser":
        return SentenceWindowNodeParser.from_defaults(
            window_size=3,
            window_metadata_key="window",
            original_text_metadata_key="original_sentence",
        )
    else:
        raise ValueError(f"Unsupported node splitter type: {SPLITTER_TYPE}")

def initialize_llm_global_settings():
    """
    Initialize LlamaIndex Settings globally.
    """
    Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0, max_tokens=256)
    Settings.embed_model = get_embedding_model()
    Settings.node_parser = get_node_parser()
    Settings.num_output = NUM_OUTPUT
    Settings.context_window = CONTEXT_WINDOW
    print(f"\033[92m✅ LlamaIndex Settings initialized with {EMBEDDING_MODEL} embedding and {SPLITTER_TYPE} splitter.\033[0m")

# === Dynamic Settings Reload Function ===

def reload_settings(config):
    try:
        embedding_model_choice = config.get('embeddingModel', 'HuggingFace')
        if embedding_model_choice not in ['OpenAIEmbedding', 'HuggingFaceEmbedding']:
            log_warning("Invalid embedding model received. Falling back to HuggingFaceEmbedding.")
            embedding_model_choice = 'HuggingFaceEmbedding'

        splitter_choice = config.get('sentenceSplitter', 'SentenceSplitter')
        if splitter_choice not in ['SentenceSplitter', 'SentenceWindowNodeParser', 'SemanticSplitterNodeParser', 'SimpleNodeParser']:
            log_warning("Invalid splitter type received. Falling back to SentenceSplitter.")
            splitter_choice = 'SentenceSplitter'

        context_window = safe_int(config.get('contextWindow'), 3900, field_name="Context Window")
        num_output = safe_int(config.get('numOutput'), 512, field_name="Num Output")
        chunk_overlap = safe_int(config.get('chunkOverlap'), 100, field_name="Chunk Overlap")
        chunk_size = safe_int(config.get('chunkSize'), 300, field_name="Chunk Size")

        Settings.embed_model = (OpenAIEmbedding() if embedding_model_choice == "OpenAIEmbedding"
                                else HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2"))

        if splitter_choice == "SentenceWindowNodeParser":
            Settings.node_parser = SentenceWindowNodeParser.from_defaults(
                window_size=3,
                window_metadata_key="window",
                original_text_metadata_key="original_sentence"
            )
        elif splitter_choice == "SemanticSplitterNodeParser":
            Settings.node_parser = SemanticSplitterNodeParser(
                                    buffer_size=1, breakpoint_percentile_threshold=95, embed_model = Settings.embed_model
                                )
        elif splitter_choice == "TokenTextSplitter":
            Settings.node_parser = TokenTextSplitter(
                                chunk_size=chunk_size,
                                chunk_overlap=chunk_overlap,
                                separator=" ",
                            )
        elif splitter_choice == "HierarchicalNodeParser":
            Settings.node_parser = HierarchicalNodeParser.from_defaults(
                                    chunk_sizes=[2048, 512, 128, chunk_size]
                                )
        elif splitter_choice == "SentenceSplitter":
            print("SentenceSplitter selected")
            Settings.node_parser = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        
        else:
            Settings.node_parser = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            Settings.node_parser = SimpleFileNodeParser.from_defaults()

        Settings.num_output = num_output
        Settings.context_window = context_window

        log_info("Settings updated dynamically based on user configuration!")

    except Exception as e:
        log_error(f"Error applying settings: {str(e)}. Falling back to default settings.")

def safe_int(value, fallback, field_name=""):
    try:
        value = int(value)
        if value <= 0:
            raise ValueError
        return value
    except (ValueError, TypeError):
        log_warning(f"Invalid {field_name} received. Falling back to {fallback}.")
        return fallback