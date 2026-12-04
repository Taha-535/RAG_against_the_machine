from src._utils.helpers import normalize_paths
from collections import defaultdict
from pathlib import Path


EXTENSIONS = {'.py', '.txt', '.md'}


class ShardMap:
    """
    Singleton Object
    """

    __instance = None

    def __new__(cls, corpus: Path | str) -> "ShradMap":

        if cls.__instance is None:
            cls.__instance = super().__new__(cls)
            cls.__instance.__init_map(corpus)

        return cls.__instance

    @normalize_paths(['corpus'])
    def __init_map(self, corpus: Path) -> None:
        self._map: dict[str, str] = {}

        for k, v in self._get_dir_sizes(corpus)[corpus].items():
            print(f'{k}: {v}')

    @staticmethod
    @normalize_paths(['base'])
    def _get_dir_sizes(base: Path):
        sizes = {}

        def rec(dirpath: Path) -> int:
            sizes[dirpath] = defaultdict(int)
            res = 0

            for path in dirpath.iterdir():
                if path.is_file() and path.suffix in EXTENSIONS:
                    file_size = path.stat().st_size
                    sizes[dirpath][dirpath] += file_size
                    res += file_size
                elif path.is_dir():
                    dir_size = rec(path)
                    sizes[dirpath][path] += dir_size
                    res += dir_size

            return res

        rec(base)       
        return sizes

    @normalize_paths(['key'])
    def __getitem__(self, key: str) -> str:
        return self._map[key]
