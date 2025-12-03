# router_engine_builder.py

from typing import List
from llama_index.core.query_engine import RouterQueryEngine
from llama_index.core.selectors import PydanticSingleSelector, LLMSingleSelector
from app.config.settings import AppConfig
from app.query_engine.query_engine_builder import build_query_engine
from app.query_engine.summary_engine_builder import build_summary_engine
from app.reranker.reranker import build_reranker
from app.router.tool_builder import build_query_engine_tool
from app.query_engine.wrapped_query_engine import WrappedQueryEngine

def build_router_query_engine(index, nodes, engine_types: List[str] = ["context_retrieval", "summary"]): # type: ignore
    """
    Build a dynamic RouterQueryEngine based on selected engine types.

    Args:
        index: VectorStoreIndex built on policy documents.
        engine_types: List of engine types to include. Options: 'context_retrieval', 'summary'

    Returns:
        RouterQueryEngine object.
    """

    tools = []

    # Build Context Retrieval Engine if required
    if "context_retrieval" in engine_types:
        reranker = build_reranker()
        context_qa_engine = build_query_engine(index, reranker=reranker)
        wrapped_context_qa_engine = WrappedQueryEngine(context_qa_engine)
        qa_tool = build_query_engine_tool(wrapped_context_qa_engine, tool_type="context_retrieval")
        tools.append(qa_tool)
        print("✅ Added Context Retrieval Engine to Router.")

    # Build Summary Engine if required
    if "summary" in engine_types:
        summary_engine = build_summary_engine(nodes)
        summary_tool = build_query_engine_tool(summary_engine, tool_type="summary")
        tools.append(summary_tool)
        print("✅ Added Summary Engine to Router.")

    if not tools:
        raise ValueError("❌ No valid engine types selected! Please provide at least one valid engine type.")

    selector = None
    if AppConfig.getEvaluationMode():
        # Use a safer fallback selector
        selector = PydanticSingleSelector.from_defaults()
    else:
        # Normal operation: use LLM to select engine
        selector = LLMSingleSelector.from_defaults()
    # Build Router Query Engine
    router_query_engine = RouterQueryEngine.from_defaults(
        selector = selector,
        query_engine_tools=tools
    )

    print("✅ Router Query Engine initialized successfully with engines:", engine_types)
    return router_query_engine