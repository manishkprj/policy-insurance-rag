# tool_builder.py

from llama_index.core.tools import QueryEngineTool, ToolMetadata

def build_query_engine_tool(engine, tool_type: str) -> QueryEngineTool:
    """
    Build a QueryEngineTool based on the type of the tool.

    Args:
        engine: The QueryEngine (could be normal retrieval or summary engine).
        tool_type (str): Type of tool - 'context_retrieval' or 'summary'.

    Returns:
        QueryEngineTool object
    """

    if tool_type == "context_retrieval":
        name = "Policy Question Answer QA Engine"
        description = "Handles detailed policy questions such as eligibility, claim process, and loan conditions, Answer factual questions about policy documents, eligibility, benefits, claims."

    elif tool_type == "summary":
        name = "Policy Summarizer Engine"
        description = "Provides summarized overviews of insurance policy documents."

    else:
        raise ValueError(f"Unsupported tool type: {tool_type}. Must be 'context_retrieval' or 'summary'.")

    # Create and return the tool
    return QueryEngineTool(
        query_engine=engine,
        metadata=ToolMetadata(
            name=name,
            description=description
        )
    )