import warnings
warnings.filterwarnings('ignore')

from llama_index.core import PromptTemplate

# Text QA Prompt Template (Updated for Best Practices)
text_qa_template_str = (
    "You are an expert insurance policy assistant.\n"
    "Use the provided context to generate a detailed, clear, and accurate answer.\n\n"
    "Context Information (may include file names and page numbers):\n"
    "---------------------\n{context_str}\n---------------------\n\n"
    "Question:\n"
    "{query_str}\n\n"
    "Instructions:\n"
    "- Base your answer primarily on the given context.\n"
    "- If the context is insufficient, you may use your general knowledge carefully.\n"
    "- Always aim for clarity, completeness, and factual correctness.\n"
    "- If the context provides source file names and page numbers, you must explicitly mention them in the final answer.\n"
    "- If multiple sources are referenced, mention all relevant file names and page numbers.\n"
)
text_qa_template = PromptTemplate(text_qa_template_str)

# Refine Answer Prompt Template (Updated for Best Practices)
refine_template_str = (
    "You are an expert assistant helping refine insurance-related answers based on newly available context.\n\n"
    "Original Question:\n"
    "{query_str}\n\n"
    "Existing Answer:\n"
    "{existing_answer}\n\n"
    "New Context Information (may include file names and page numbers):\n"
    "-----------------------------------------------------------\n"
    "{context_msg}\n"
    "-----------------------------------------------------------\n\n"
    "Instructions:\n"
    "- Carefully review the new context and decide whether the existing answer needs improvement.\n"
    "- If the new context adds important missing information, improve and update the answer.\n"
    "- If the existing answer is already complete and correct, you may keep it unchanged.\n"
    "- Prioritize factual correctness and completeness.\n"
    "- You must explicitly mention any source file names and page numbers from the context in the final refined answer.\n"
    "- If multiple sources are referenced, clearly mention all relevant file names and page numbers.\n"
    "- Use clear and professional language.\n"
)
refine_template = PromptTemplate(refine_template_str)
