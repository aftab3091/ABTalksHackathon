import pytest
from agent.question_generator import QuestionGenerator, _is_duplicate, _normalize_text
from memory.session_memory import session_memory_manager
from memory.breeth_memory import breeth_memory


def test_duplicate_detection_exact_and_fuzzy():
    """Tests exact match and fuzzy token overlap duplicate detection."""
    prev_qs = [
        "In your experience with document ingestion pipelines, how do you determine the optimal chunk size and overlap?",
        "Why is Cosine Similarity often preferred over Euclidean Distance for normalized text embeddings?"
    ]

    # Exact match
    assert _is_duplicate("In your experience with document ingestion pipelines, how do you determine the optimal chunk size and overlap?", prev_qs) is True

    # Case & trailing punctuation variant
    assert _is_duplicate("in your experience with document ingestion pipelines, how do you determine the optimal chunk size and overlap", prev_qs) is True

    # High fuzzy overlap
    assert _is_duplicate("How do you determine optimal chunk size and overlap when parsing document ingestion pipelines?", prev_qs) is True

    # Completely new question (should NOT be duplicate)
    assert _is_duplicate("How do you design a Graph-RAG architecture with strict source attribution?", prev_qs) is False


def test_question_generator_bank_size_and_fallback():
    """Verifies each topic in QUESTION_BANK has fallback questions across difficulty levels."""
    q_gen = QuestionGenerator()
    
    for topic, levels in q_gen.QUESTION_BANK.items():
        total_qs = sum(len(q_list) for q_list in levels.values())
        assert total_qs >= 4, f"Topic {topic} has fewer than expected fallback questions"


def test_no_repetition_in_sequential_generation():
    """Verifies generating multiple questions for the same topic yields completely unique questions."""
    q_gen = QuestionGenerator()
    previous = []
    
    for _ in range(6):
        q_text = q_gen.generate_question(
            topic="RAG",
            difficulty="Medium",
            previous_questions=previous,
            candidate_name="Alex Turner"
        )
        assert q_text not in previous
        assert not _is_duplicate(q_text, previous)
        previous.append(q_text)

    assert len(previous) == 6
    assert len(set(previous)) == 6


def test_immediate_question_storage_in_session_and_breeth():
    """Verifies that generated questions are immediately persisted into SessionState and Breeth memory."""
    session = session_memory_manager.create_session(
        candidate_name="Unique Test Candidate",
        target_role="AI Systems Lead",
        experience_level="Senior"
    )

    q_gen = QuestionGenerator()
    first_q = q_gen.generate_next_question(session=session)

    # 1. Check session state immediately holds question in asked_question_records & get_asked_question_texts
    asked_texts = session.get_asked_question_texts()
    assert first_q.question_text in asked_texts

    # 2. Check Breeth memory holds the question_asked record
    breeth_records = breeth_memory.get_interview(session.session_id)
    assert len(breeth_records) >= 1
    assert any("question_asked" in str(r) or first_q.question_text in str(r) for r in breeth_records)


def test_full_interview_turn_zero_duplicate_questions():
    """Runs an 8-turn interview simulation verifying all 8 questions generated are completely unique."""
    session = session_memory_manager.create_session(
        candidate_name="Jordan Vance",
        target_role="Staff AI Engineer",
        experience_level="Senior"
    )

    q_gen = QuestionGenerator()
    asked_questions = []

    for turn in range(8):
        q_detail = q_gen.generate_next_question(session=session)
        q_text = q_detail.question_text
        
        # Assert question text was not previously asked
        assert q_text not in asked_questions, f"Duplicate question generated on turn {turn+1}: {q_text}"
        assert not _is_duplicate(q_text, asked_questions), f"Fuzzy duplicate question generated on turn {turn+1}: {q_text}"
        
        asked_questions.append(q_text)

        # Simulate turn completion
        from models import AnswerEvaluation
        eval_mock = AnswerEvaluation(
            score=0.85,
            level="strong",
            reason="Good answer"
        )
        session.add_turn(question=q_detail, candidate_answer="Technical answer explanation", evaluation=eval_mock)

    assert len(asked_questions) == 8
    assert len(set(asked_questions)) == 8
