import warnings
warnings.filterwarnings('ignore')

from llama_index.llms.openai import OpenAI
from llama_index.core.evaluation import (
    FaithfulnessEvaluator,
    RelevancyEvaluator,
    CorrectnessEvaluator,
)

def build_faithfulness_evaluator(model_name: str = "gpt-4", max_tokens: int = 256):
    """
    Build FaithfulnessEvaluator using specified LLM model.
    """
    llm = OpenAI(model=model_name, max_tokens=max_tokens)
    evaluator = FaithfulnessEvaluator(llm=llm)
    print("✅ FaithfulnessEvaluator created.")
    return evaluator

def build_relevancy_evaluator(model_name: str = "gpt-4", max_tokens: int = 256):
    """
    Build RelevancyEvaluator using specified LLM model.
    """
    llm = OpenAI(model=model_name, max_tokens=max_tokens)
    evaluator = RelevancyEvaluator(llm=llm)
    print("✅ RelevancyEvaluator created.")
    return evaluator

def build_correctness_evaluator(model_name: str = "gpt-4", max_tokens: int = 256):
    """
    Build CorrectnessEvaluator using specified LLM model.
    """
    llm = OpenAI(model=model_name, max_tokens=max_tokens)
    evaluator = CorrectnessEvaluator(llm=llm)
    print("✅ CorrectnessEvaluator created.")
    return evaluator

def evaluate_faithfulness(evaluator, response):
    """
    Evaluate the faithfulness of a given response.

    Args:
        evaluator: FaithfulnessEvaluator instance.
        response: Response object to evaluate.

    Returns:
        EvaluationResult object containing faithfulness score and explanation.
    """
    return evaluator.evaluate_response(response=response)

def evaluate_relevancy(evaluator, query, response):
    """
    Evaluate the relevancy of a given response to a query.

    Args:
        evaluator: RelevancyEvaluator instance.
        query: Query string.
        response: Response object.

    Returns:
        EvaluationResult object containing relevancy score and explanation.
    """
    return evaluator.evaluate_response(query=query, response=response)

def evaluate_correctness(evaluator, query, response):
    """
    Evaluate the correctness of a given response to a query.

    Args:
        evaluator: CorrectnessEvaluator instance.
        query: Query string.
        response: Response object.

    Returns:
        EvaluationResult object containing correctness score and explanation.
    """
    return evaluator.evaluate_response(query=query, response=response)