
import pytest
import rag


@pytest.fixture
def sample_index():
    return [
        {
            "id": "S1",
            "tenant_id": "novatech",
            "source": "Leave Policy",
            "page": 3,
            "text": "Annual leave: 24 days.",
            "embedding": [1.0, 0.0],
        },
        {
            "id": "S2",
            "tenant_id": "finedge",
            "source": "Leave Policy",
            "page": 3,
            "text": "Annual leave: 18 days.",
            "embedding": [1.0, 0.0],
        },
        {
            "id": "S3",
            "tenant_id": "novatech",
            "source": "Travel Policy",
            "page": 4,
            "text": "Travel limit: INR 5000.",
            "embedding": [0.0, 1.0],
        },
    ]


def test_identical_vectors():
    score = rag.cosine_similarity(
        [1, 0], [1, 0]
    )

    assert score == pytest.approx(1.0)


def test_orthogonal_vectors():
    score = rag.cosine_similarity(
        [1, 0], [0, 1]
    )

    assert score == pytest.approx(0.0)


def test_zero_vector():
    assert rag.cosine_similarity(
        [0, 0], [1, 0]
    ) == 0.0


def test_tenant_filtering(
    monkeypatch, sample_index
):
    monkeypatch.setattr(
        rag,
        "generate_embeddings",
        lambda texts: [[1.0, 0.0]],
    )

    results = rag.retrieve(
        "Annual leave?",
        sample_index,
        "novatech",
        k=3,
    )

    assert len(results) == 2

    assert all(
        doc["tenant_id"] == "novatech"
        for doc in results
    )


def test_retrieval_ranking(
    monkeypatch, sample_index
):
    monkeypatch.setattr(
        rag,
        "generate_embeddings",
        lambda texts: [[1.0, 0.0]],
    )

    results = rag.retrieve(
        "Annual leave?",
        sample_index,
        "novatech",
        k=1,
    )

    assert results[0]["id"] == "S1"


def test_unknown_tenant(sample_index):
    results = rag.retrieve(
        "Annual leave?",
        sample_index,
        "unknown_tenant",
    )

    assert results == []


def test_prompt_excludes_other_tenant(
    monkeypatch, sample_index
):
    monkeypatch.setattr(
        rag,
        "generate_embeddings",
        lambda texts: [[1.0, 0.0]],
    )

    results = rag.retrieve(
        "Annual leave?",
        sample_index,
        "novatech",
    )

    prompt = rag.build_prompt(
        "Annual leave?",
        results,
    )

    assert "24 days" in prompt
    assert "18 days" not in prompt


def test_empty_index_does_not_call_llm(
    monkeypatch
):
    def unexpected_call(prompt):
        pytest.fail("LLM should not be called")

    monkeypatch.setattr(
        rag,
        "generate_answer",
        unexpected_call,
    )

    answer, documents = rag.ask(
        "Annual leave?",
        [],
        "novatech",
    )

    assert documents == []
    assert "sufficient information" in answer
