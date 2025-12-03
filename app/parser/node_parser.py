import warnings
import logging
warnings.filterwarnings('ignore')

from llama_index.core.node_parser import SimpleNodeParser
from llama_index.core import Settings

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%d %H:%M:%S"
)

def parse_documents(documents):
    """
    Parse loaded documents into nodes using SimpleNodeParser.

    Args:
        documents: List of documents loaded from the directory.

    Returns:
        nodes: List of parsed nodes from documents.
    """
    parser = Settings.node_parser

    # Log which splitter is being used
    splitter_type = type(parser).__name__
    logging.info(f"Using node parser splitter: {splitter_type}")

    nodes = parser.get_nodes_from_documents(documents)
    logging.info(f"Parsed {len(nodes)} nodes successfully.")
    return nodes
