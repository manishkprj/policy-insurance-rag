import warnings
warnings.filterwarnings('ignore')
from app.config.settings import OPENAI_API_KEY
from app.loader.document_loader import load_documents
from app.parser.node_parser import parse_documents
from app.vector_store.vector_store_index import build_vector_index
from app.reranker.reranker import build_reranker
from app.query_engine.query_engine_builder import build_query_engine
from app.evaluation.response_evaluator import (
    build_faithfulness_evaluator,
    build_relevancy_evaluator,
    build_correctness_evaluator,
    evaluate_faithfulness,
    evaluate_relevancy,
    evaluate_correctness,
)
from app.cache.cache_manager import get_from_cache, save_to_cache
from llama_index.core import Response
from app.router.router_engine_builder import build_router_query_engine

# Global variables initialized on startup
query_engine = None
faithfulness_evaluator = None
relevancy_evaluator = None
correctness_evaluator = None

def initialize_rag_pipeline(query_engine_input=None, index = None, nodes = [], engine_types=["context_retrieval", "summary"]):
    """
    Initialize RAG pipeline components:
    - If query_engine_input is provided, use it directly.
    - Otherwise, build engines dynamically based on engine_types.
    
    Args:
        query_engine_input: Pre-built QueryEngine (optional).
        engine_types: List of engine types to include, like ["context_retrieval", "summary"].

    Returns:
        The initialized QueryEngine (RouterQueryEngine or normal engine).
    """
    global query_engine, faithfulness_evaluator, relevancy_evaluator, correctness_evaluator

    if query_engine_input is not None:
        query_engine = query_engine_input
        print("✅ Using externally provided Query Engine.")
    else:
        query_engine = build_router_query_engine(index = index, nodes = nodes, engine_types=engine_types)

    faithfulness_evaluator = build_faithfulness_evaluator()
    relevancy_evaluator = build_relevancy_evaluator()
    correctness_evaluator = build_correctness_evaluator()

    print("✅ Evaluators initialized successfully.")
    return query_engine

def query_response(user_input: str, query_engine = query_engine):
    """
    Handle user query using preloaded index and evaluators.
    """
    #global query_engine
    final_response = ""
    cached_response = get_from_cache(user_input)

    if cached_response is not None:
        print("✅ Response fetched from cache.")
        return cached_response

    # Query using preloaded query_engine
   
    query_result = query_engine.query(user_input)
    
    #answer_text = query_result['answer']
    #retrieved_nodes = query_result['retrieved_nodes']
    answer_text = query_result.response  # ✅ Proper attribute
    retrieved_nodes = query_result.source_nodes  # ✅ Proper attribute

    # Wrap answer_text into a Response object
    wrapped_response = Response(response=answer_text, source_nodes=retrieved_nodes)

    # Evaluate using the wrapped response
    faithfulness_result = evaluate_faithfulness(faithfulness_evaluator, wrapped_response)
    relevancy_result = evaluate_relevancy(relevancy_evaluator, user_input, wrapped_response)
    correctness_result = evaluate_correctness(correctness_evaluator, user_input, wrapped_response)

    # Format final response
    final_response = (
        answer_text
        + "\n\n"
        + f"Faithfulness Score: {faithfulness_result.score}\n"
        + f"Relevancy Score: {relevancy_result.score}\n"
        + f"Correctness Score: {correctness_result.score}"
    )

    # Cache and return structured response
    save_to_cache(user_input, {
        "answer": final_response,
        "retrieved_nodes": retrieved_nodes
    })

    return {
        "answer": final_response,
        "retrieved_nodes": retrieved_nodes
    }