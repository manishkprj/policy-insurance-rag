# summary_engine_builder.py

from llama_index.core.indices import SummaryIndex

def build_summary_engine(nodes):
    """
    Build a Summary Query Engine from the nodes stored in an existing index.
    
    Args:
        index: The existing VectorStoreIndex (already built on documents)

    Returns:
        SummaryQueryEngine object
    """
    

    # Build a SummaryIndex from the nodes
    summary_index = SummaryIndex(nodes)

    # Create a SummaryQueryEngine from the SummaryIndex
    summary_query_engine = summary_index.as_query_engine(
        response_mode="tree_summarize",  # Better for large document summarization
        use_async=True
    )
    

    print("✅ Summary Query Engine created successfully.")
    return summary_query_engine