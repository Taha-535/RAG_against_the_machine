from typing import Callable, Optional, Literal
from src._utils.helpers import normalize_paths


class FileLoader:
    __instance = None

    def __new__(cls) -> "FileLoader":
        if cls.__instance is None:
            cls.__instance = super().__new__(cls)
            cls.__instance._cache: dict[str, str | dict] = {}
        return cls.__instance

    @normalize_paths(["file"])
    def load_file(
        self,
        file: str,
        mode: Literal["r", "rb"] = "r",
        serializer: Optional[Callable] = None,
    ) -> str | dict:

        if file in self._cache:
            return self._cache[file]

        with open(file, mode) as f:
            if serializer is not None:
                self._cache[file] = serializer(f)
            else:
                self._cache[file] = f.read()

        return self._cache[file]
