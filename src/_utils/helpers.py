from inspect import signature
from functools import wraps
from pathlib import Path
import os


def normalize_paths(targets: list[str] = []):
    """
    Converts path parameters specified in targets
    to its annotated type
    """

    def decorator(func: Callable):
        sig = signature(func)

        @wraps(func)
        def wrapper(*args, **kwargs):
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()

            for param, val in bound_args.arguments.items():
                if targets and param not in targets:
                    continue

                param_type = sig.parameters[param].annotation

                if param_type is Path:
                    bound_args.arguments[param] = Path(val)
                elif param_type is str:
                    bound_args.arguments[param] = os.fspath(val)

            return func(*bound_args.args, **bound_args.kwargs)

        return wrapper

    return decorator
