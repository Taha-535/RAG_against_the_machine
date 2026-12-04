from typing import Any, Callable, Optional, Literal
from src._utils.helpers import normalize_paths
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class FileCache:
    mode: Literal["w", "wb"]
    deserializer: Callable
    data: Any


class FileWriter:
    __instance = None

    def __new__(cls) -> "FileWriter":
        if cls.__instance is None:
            cls.__instance = super().__new__(cls)
            cls.__instance._cache: dict[Path, FileCache] = {}
        return cls.__instance

    @normalize_paths(["file"])
    def write(
        self,
        file: Path,
        data: Any,
        mode: Literal["w", "wb"] = "w",
        deserializer: Optional[Callable] = None,
    ):
        if not (isinstance(data, dict) or isinstance(data, list)):
            self._write_to_file(file, str(data), mode, deserializer)
            return

        if file not in self._cache:
            self._cache[file] = FileCache(mode, deserializer, data)
        elif isinstance(data, dict):
            self._cache[file].data.update(data)
        else:
            self._cache[file].data.extend(data)

        print(self._cache)

    @staticmethod
    def _write_to_file(
        file: Path,
        data: Any,
        mode: Literal["w", "wb"] = "w",
        deserializer: Optional[Callable] = None,
    ) -> None:

        file.parent.mkdir(exist_ok=True, parents=True)

        with open(file, mode) as f:
            if deserializer is None:
                f.write(data)
            else:
                deserializer(data, f)

    def flush(self):
        print(self._cache)

        for file, cache in self._cache.items():
            self._write_to_file(
                file,
                **asdict(cache),
            )
