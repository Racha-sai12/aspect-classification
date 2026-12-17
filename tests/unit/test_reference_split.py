from collections import Counter

from aspect_classification.splitting import load_split


def test_canonical_motivation_split_is_bundled():
    split = load_split("full-corpus-seed42")

    assert split.seed == 42
    assert split.dataset_version == "dc453727f54f3b12"
    assert Counter(split.assignments.values()) == {
        "train": 2142,
        "validation": 455,
        "test": 459,
    }
