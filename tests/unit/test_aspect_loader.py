from aspect_classification.data import ASPECT_LABELS, load_aspect_dataset


def test_full_corpus_aspect_loader():
    comments, report = load_aspect_dataset("data/raw/Dataset_full.csv")

    assert len(comments) == 3056
    assert report.label_counts == {
        "presentation": 634,
        "content": 953,
        "design": 268,
        "general": 1071,
        "communication": 304,
        "structure": 392,
    }
    assert len(comments[0].labels) == len(ASPECT_LABELS)
