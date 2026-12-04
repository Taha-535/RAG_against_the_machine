from .FileLoader import FileLoader
from src._utils.helpers import normalize_paths
from src._models.IndexMeta import IndexMeta
from pathlib import Path
import pickle
import sys


class MetaLoader:
    @normalize_paths()
    def __init__(self, index_dir: Path) -> None:
        self._meta_file = index_dir / "index_metadata.pkl"

    def index_meta(self, max_chunk_size: int):

        try:
            metadata = FileLoader().load_file(
                self._meta_file, "rb", pickle.load
            )
        except (PermissionError, IsADirectoryError) as e:
            print(f"Can't Open file {self._meta_file}: {e}", file=sys.stderr)
            sys.exit(1)
        except Exception as e:
            return {}

        try:
            validated_metadata = IndexMeta(**metadata)

            if validated_metadata.max_chunk_size != max_chunk_size:
                raise ValueError

        except (ValidationError, ValueError):
            return {}
        else:
            return validated_metadata.model_dump()
