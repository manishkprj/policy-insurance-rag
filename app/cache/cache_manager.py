import warnings
warnings.filterwarnings('ignore')

import diskcache as dc

# Initialize cache (disk storage)
cache = dc.Cache('./gpt_cache')

def get_from_cache(user_input):
    """
    Retrieve response from cache based on user input.

    Args:
        user_input: User query string.

    Returns:
        Cached response if exists, else None.
    """
    return cache.get(user_input)

def save_to_cache(user_input, response):
    """
    Save the response to cache for a given user input.

    Args:
        user_input: User query string.
        response: LLM response to be cached.
    """
    cache.set(user_input, response)
    print("✅ Response cached successfully.")

def clear_cache():
    """
    Clear all entries in the cache storage.
    """
    cache.clear()
    print("🗑️ Cache cleared successfully.")
