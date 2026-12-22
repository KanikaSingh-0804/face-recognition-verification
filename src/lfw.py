"""Read the LFW pairs files into (path1, path2, label) tuples."""
from pathlib import Path

LFW_HOME = Path("data/lfw_home")      # where scikit-learn saved LFW
IMAGE_DIR = LFW_HOME / "lfw"          # one folder per identity
PAIRS_PER_FOLD = 600                  # 300 same-person + 300 different-person


def image_path(name: str, number: int) -> Path:
    """("Abel_Pacheco", 4) -> data/lfw_home/lfw/Abel_Pacheco/Abel_Pacheco_0004.jpg"""
    return IMAGE_DIR / name / f"{name}_{number:04d}.jpg"



def parse_pair(line: str) -> tuple[Path, Path, int]:
    """One pairs.txt line -> (path1, path2, label). Label 1 = same person, 0 = different."""
    fields = line.split()
    if len(fields) == 3 and fields[1].isdigit() and fields[2].isdigit():
        name, n1, n2 = fields
        return image_path(name, int(n1)), image_path(name, int(n2)), 1
    if (len(fields) == 4 and fields[1].isdigit() and fields[3].isdigit()
            and not fields[2].isdigit()):
        name1, n1, name2, n2 = fields
        return image_path(name1, int(n1)), image_path(name2, int(n2)), 0
    raise ValueError(f"Unexpected pairs line: {line!r}")



def load_lfw_pairs(fold: int, pairs_file: Path = LFW_HOME / "pairs.txt") -> list[tuple[Path, Path, int]]:
    """Return the 600 pairs of one View 2 fold (1-10), checking that every image exists."""
    if not 1 <= fold <= 10:
        raise ValueError(f"fold must be between 1 and 10, got {fold}")

    lines = pairs_file.read_text().splitlines()
    if lines[0].split() != ["10", "300"]:
        raise ValueError(f"Unexpected header in {pairs_file}: {lines[0]!r}")

    start = 1 + PAIRS_PER_FOLD * (fold - 1)           # index 1 = line 2 (index 0 is the header)
    pairs = [parse_pair(line) for line in lines[start:start + PAIRS_PER_FOLD]]

    _check_files_exist(pairs)
    return pairs



def _check_files_exist(pairs: list[tuple[Path, Path, int]]) -> None:
    """Raise FileNotFoundError if any image in the pairs is missing."""
    missing = [p for p1, p2, _ in pairs for p in (p1, p2) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image(s) missing, e.g. {missing[0]}")




DEV_FILES = {"train": LFW_HOME / "pairsDevTrain.txt",    # View 1: 1,100 same + 1,100 different
             "test": LFW_HOME / "pairsDevTest.txt"}      # View 1:   500 same +   500 different





def load_lfw_dev_pairs(split: str) -> list[tuple[Path, Path, int]]:
    """Return the View 1 development pairs: split = "train" or "test"."""
    if split not in DEV_FILES:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")

    lines = DEV_FILES[split].read_text().splitlines()
    n_same = int(lines[0])                              # header: number of same-person pairs
    pairs = [parse_pair(line) for line in lines[1:]]

    if len(pairs) != 2 * n_same:
        raise ValueError(f"Expected {2 * n_same} pairs in {DEV_FILES[split]}, found {len(pairs)}")
    if sum(label for _, _, label in pairs) != n_same:
        raise ValueError(f"Expected {n_same} same-person pairs in {DEV_FILES[split]}")
    _check_files_exist(pairs)
    return pairs