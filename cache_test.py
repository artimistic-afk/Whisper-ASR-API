from functools import lru_cache

@lru_cache
def get_model():
    print("Loading the model...")   # only printed when the body runs
    return "MODEL"

get_model()   # prints "Loading the model..."
get_model()   # prints nothing: the body didn't run
get_model()   # prints nothing