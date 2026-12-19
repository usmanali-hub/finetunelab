from collections import Counter

from finetunelab.data import CLASSES, generate_dataset, stratified_split, word_count


def test_generation_is_deterministic():
    a = generate_dataset(n=300, seed=7)
    b = generate_dataset(n=300, seed=7)
    assert a == b
    c = generate_dataset(n=300, seed=8)
    assert a != c


def test_classes_are_balanced():
    examples = generate_dataset(n=600, seed=42)
    counts = Counter(e.label for e in examples)
    assert set(counts) == set(CLASSES)
    assert all(v == 100 for v in counts.values())


def test_kinds_present_and_labelled():
    examples = generate_dataset(n=1500, seed=42)
    kinds = Counter(e.kind for e in examples)
    assert set(kinds) == {"clean", "short", "ambiguous", "noisy"}
    # Roughly 55/10/20/15 (sampling noise allowed).
    assert 0.45 < kinds["clean"] / 1500 < 0.65
    assert 0.05 < kinds["short"] / 1500 < 0.16
    assert 0.12 < kinds["ambiguous"] / 1500 < 0.28
    assert 0.08 < kinds["noisy"] / 1500 < 0.22


def test_short_examples_are_short():
    examples = generate_dataset(n=1500, seed=42)
    for e in examples:
        if e.kind == "short":
            assert word_count(e.text) <= 5


def test_ambiguous_examples_carry_cross_clause():
    from finetunelab.data import CROSS_CLAUSES, CROSS_LEADS

    examples = generate_dataset(n=1500, seed=42)
    ambiguous = [e for e in examples if e.kind == "ambiguous"]
    assert ambiguous
    markers = list(CROSS_CLAUSES.values()) + list(CROSS_LEADS.values())
    for e in ambiguous:
        assert any(m in e.text for m in markers) or "conflict:" in e.template_id


def test_split_sizes_and_stratification():
    examples = generate_dataset(n=1500, seed=42)
    train, val, test = stratified_split(examples, seed=42)
    assert len(train) + len(val) + len(test) == 1500
    # Grouped-by-text split: sizes approximate the 70/15/15 targets.
    assert 1000 < len(train) < 1100
    assert 180 < len(val) < 280
    assert 180 < len(test) < 280
    for split in (train, val, test):
        counts = Counter(e.label for e in split)
        assert set(counts) == set(CLASSES)
    # No identical text appears in two splits (no verbatim leakage).
    train_texts = {e.text for e in train}
    val_texts = {e.text for e in val}
    test_texts = {e.text for e in test}
    assert not (train_texts & val_texts)
    assert not (train_texts & test_texts)
    assert not (val_texts & test_texts)
    # Splits partition the dataset.
    combined = Counter(train) + Counter(val) + Counter(test)
    assert combined == Counter(examples)


def test_split_is_deterministic():
    examples = generate_dataset(n=600, seed=1)
    assert stratified_split(examples, seed=1) == stratified_split(examples, seed=1)
