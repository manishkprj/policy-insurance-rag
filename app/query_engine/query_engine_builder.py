import warnings
warnings.filterwarnings('ignore')

from llama_index.llms.openai import OpenAI
from llama_index.core import PromptTemplate
from app.query_engine.prompt_templates import text_qa_template, refine_template

def build_query_engine(index, reranker):
    """
    Build a query engine from the given index with:
    - Top-k search
    - Re-ranking using Cross Encoder
    - Custom text QA and refine prompts
    - LLM integration (GPT-3.5 Turbo)
    
    Args:
        index: VectorStoreIndex object.
        reranker: Reranker object passed from outside.

    Returns:
        query_engine: Configured query engine.
    """

    # LLM (GPT-3.5)
    llm = OpenAI(model="gpt-3.5-turbo", max_tokens=256)

    # Create retriever manually
    retriever = index.as_retriever(similarity_top_k=5)

    def custom_query_engine(user_input):
        """
        Custom query engine to log retrieved nodes before sending to LLM,
        and return both the final answer and the retrieved nodes.
        """
        retrieved_nodes = retriever.retrieve(user_input)

        # Enrich each node's text with file name and page number
        enriched_nodes = []
        for node_with_score in retrieved_nodes:
            metadata = node_with_score.node.metadata
            file_name = metadata.get("file_name", "Unknown File")
            page_label = metadata.get("page_label", "Unknown Page")
            enriched_text = f"Source: {file_name} - Page {page_label}\n{node_with_score.node.text}"
            node_with_score.node.text = enriched_text
            
            enriched_nodes.append(node_with_score)

        # Build query engine with reranker and LLM
        base_query_engine = index.as_query_engine(
            similarity_top_k=5,
            node_postprocessors=[reranker],
            text_qa_template=text_qa_template,
            refine_template=refine_template,
            llm=llm
        )
        
        # Access response synthesizer from query_engine
        response_synthesizer = base_query_engine._response_synthesizer

        # Now access the LLM inside response synthesizer
        llm_model = response_synthesizer._llm

        # Print the LLM type
        print(f"✅ Using LLM: {type(llm_model).__name__}")

        # Now perform normal query
        final_response = base_query_engine.query(user_input)

        return {
            "answer": final_response.response,
            "retrieved_nodes": enriched_nodes
        }

    print("✅ Query engine built successfully with retriever node logging.")
    return custom_query_engine
