import warnings
warnings.filterwarnings('ignore')

from llama_index.core.postprocessor import SentenceTransformerRerank

def build_reranker(model_name: str = "cross-encoder/ms-marco-MiniLM-L-2-v2", top_n: int = 3):
    """
    Build a SentenceTransformerRerank object.

    Args:
        model_name: Name of the cross-encoder model to use.
        top_n: Number of top results to keep after re-ranking.

    Returns:
        reranker: SentenceTransformerRerank object.
    """
    reranker = SentenceTransformerRerank(
        model=model_name,
        top_n=top_n
    )
    print(f"✅ Reranker created using model: {model_name}, top_n: {top_n}")
    return reranker
