import pytest
from fastapi.testclient import TestClient
from main import app
from memory.session_memory import session_memory_manager
from agent.curriculum_retriever import curriculum_retriever

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200


def test_curriculum_retriever_module():
    """
    Tests lightweight, O(1) CurriculumRetriever module:
    - Loads curriculum.json and candidates.json
    - Retrieves tools, learning objectives, and candidate learning journey milestones
    """
    # 1. Retrieve curriculum context for RAG topic
    ctx_rag = curriculum_retriever.retrieve_context("RAG", candidate_name="Priyanka Sharma")
    assert ctx_rag["topic"] == "RAG"
    assert len(ctx_rag["recommended_tools"]) >= 1
    assert len(ctx_rag["key_learning_objectives"]) >= 1

    # 2. Retrieve candidate learning journey for Priyanka Sharma (CAND-020)
    cand_journey = ctx_rag["candidate_journey"]
    assert cand_journey is not None
    assert cand_journey["name"] == "Priyanka Sharma"
    assert cand_journey["job_role"] == "Software Engineer"
    assert len(cand_journey["relevant_missions"]) >= 1


def test_start_interview_with_candidate_journey():
    """Tests starting interview with a candidate from candidates.json."""
    start_res = client.post("/interview/start", json={
        "candidate_name": "Priyanka Sharma",
        "target_role": "Software Engineer",
        "experience_level": "Mid-Level"
    })
    assert start_res.status_code == 201
    s_data = start_res.json()
    assert s_data["candidate_name"] == "Priyanka Sharma"
    assert s_data["current_question"]["adaptive_context"] is not None
    assert "curriculum" in s_data["current_question"]["adaptive_context"].lower() or "milestone" in s_data["current_question"]["adaptive_context"].lower() or "starting" in s_data["current_question"]["adaptive_context"].lower()


def test_full_8_turn_interview_flow_and_4_unique_topics():
    start_res = client.post("/interview/start", json={
        "candidate_name": "Sarah Johnson",
        "target_role": "Senior Data Engineer",
        "experience_level": "Senior"
    })
    session_id = start_res.json()["session_id"]
    session = session_memory_manager.get_session(session_id)

    answers = [
        "In RAG pipelines, chunking splits documents into overlapping passages, and embeddings convert text into dense vectors for top-k cosine similarity retrieval because it measures angle alignment.",
        "Vector databases use HNSW graphs and IVF indexing to perform fast approximate nearest neighbor search with scalar quantization to save memory.",
        "Prompt engineering techniques like Few-Shot prompting and Chain-of-Thought provide structural context and step-by-step reasoning tokens for complex logic.",
        "Autonomous AI agents use the ReAct loop (Reason + Act) with function calling tools and short/long-term memory to plan multi-step execution tasks.",
        "To mitigate RAG hallucinations, we implement re-ranking models like Cohere Rerank and compute Context Precision and Faithfulness scores.",
        "Distance metrics like Euclidean L2 measure geometric spatial distance, whereas Cosine Similarity measures directional angle alignment between normalized vectors.",
        "Guardrails against prompt injection involve dual-LLM input sanitization, token sandwiching, and strict JSON Pydantic schema validation.",
        "Multi-agent architecture patterns use supervisor controllers to route tasks hierarchically between specialized agent workers with fault recovery loops."
    ]

    for turn_idx in range(8):
        res = client.post("/interview/answer", json={
            "session_id": session_id,
            "answer": answers[turn_idx]
        })
        assert res.status_code == 200

    unique_topics = session.topics_covered
    assert len(unique_topics) >= 4
    assert set(unique_topics) == {"RAG", "Vector DB", "Prompt Engineering", "Agents"}
    assert len(session.questions_asked) == 8
    assert len(session.user_answers) == 8
    assert len(session.days_covered) >= 4


def test_spec_api_interview_flow():
    """
    Tests technical spec contract POST /api/interview:
    1. Start with sessionId and candidate profile.
    2. Conduct multi-turn turns with sessionId and message.
    3. Final turn returns done=True and structured feedback (summary, strengths, gaps, next).
    """
    session_id = "test-spec-session-999"
    start_payload = {
        "sessionId": session_id,
        "candidate": "Sarah Johnson"
    }
    
    # 1. Initialize
    res1 = client.post("/api/interview", json=start_payload)
    assert res1.status_code == 200
    data1 = res1.json()
    assert data1["done"] is False
    assert "Welcome Sarah Johnson" in data1["reply"] or "Question" in data1["reply"]

    # 2. Conduct 8 turns
    answers = [
        "In RAG pipelines, chunking splits documents into overlapping passages, and embeddings convert text into dense vectors for top-k cosine similarity retrieval.",
        "Vector databases use HNSW graphs and IVF indexing to perform fast approximate nearest neighbor search with scalar quantization.",
        "Prompt engineering techniques like Few-Shot prompting and Chain-of-Thought provide structural context and step-by-step reasoning tokens.",
        "Autonomous AI agents use the ReAct loop (Reason + Act) with function calling tools and short/long-term memory to plan multi-step execution tasks.",
        "To mitigate RAG hallucinations, we implement re-ranking models like Cohere Rerank and compute Context Precision and Faithfulness scores.",
        "Distance metrics like Euclidean L2 measure geometric spatial distance, whereas Cosine Similarity measures directional angle alignment.",
        "Guardrails against prompt injection involve dual-LLM input sanitization, token sandwiching, and strict JSON Pydantic schema validation.",
        "Multi-agent architecture patterns use supervisor controllers to route tasks hierarchically between specialized agent workers with fault recovery loops."
    ]

    last_data = None
    for idx, ans in enumerate(answers):
        turn_res = client.post("/api/interview", json={
            "sessionId": session_id,
            "message": ans
        })
        assert turn_res.status_code == 200
        last_data = turn_res.json()
        if idx < 7:
            assert last_data["done"] is False
            assert "Question" in last_data["reply"] or "Thank you" in last_data["reply"]

    # 3. Final completion verification
    assert last_data["done"] is True
    assert "feedback" in last_data
    fb = last_data["feedback"]
    assert "summary" in fb
    assert isinstance(fb["strengths"], list) and len(fb["strengths"]) >= 1
    assert isinstance(fb["gaps"], list) and len(fb["gaps"]) >= 1
    assert isinstance(fb["next"], list) and len(fb["next"]) >= 1


def test_get_candidates_list():
    res = client.get("/api/candidates")
    assert res.status_code == 200
    cands = res.json()
    assert isinstance(cands, list)
    assert len(cands) >= 1
    assert any(c["name"] == "Sarah Johnson" for c in cands)


def test_dont_know_struggle_handling_and_rapid_difficulty_reduction():
    """
    Tests that submitting 'I don't know' or brief uncertain responses:
    1. Triggers supportive human interviewer response ('That's okay', 'No worries', etc.)
    2. Reduces question difficulty immediately to 'Easy'
    3. Mentions specific missing concepts instead of generic templates
    """
    session_id = "test-struggle-session-101"
    
    # 1. Start interview
    start_res = client.post("/api/interview", json={
        "sessionId": session_id,
        "candidate": "Alex Turner"
    })
    assert start_res.status_code == 200
    
    # 2. Submit "I don't know" for turn 1
    turn1_res = client.post("/api/interview", json={
        "sessionId": session_id,
        "message": "I don't know"
    })
    assert turn1_res.status_code == 200
    reply1 = turn1_res.json()["reply"]
    
    # Verify empathetic human response
    assert any(phrase in reply1.lower() for phrase in ["okay", "worries", "fine", "step back", "break it down", "simpler", "no problem"])
    # Verify specific concept mentioned
    assert any(concept in reply1 for concept in ["Cohere Rerank", "Precision", "chunk", "HNSW", "vector", "embedding", "RAG", "Day 7", "Day 8"])

    # 3. Verify next question difficulty dropped to Easy
    session = session_memory_manager.get_session(session_id)
    assert session.is_struggling is True
    assert session.current_question.difficulty == "Easy"


def test_specific_missing_concepts_and_feedback_diversity():
    """
    Tests that evaluations vary across turns and name specific domain missing concepts.
    """
    session_id = "test-diversity-session-202"
    client.post("/api/interview", json={"sessionId": session_id, "candidate": "Emily Chen"})

    # Turn 1 answer
    t1 = client.post("/api/interview", json={"sessionId": session_id, "message": "RAG retrieves relevant passages using embeddings."})
    reply1 = t1.json()["reply"]

    # Turn 2 answer
    t2 = client.post("/api/interview", json={"sessionId": session_id, "message": "Vector DBs store vectors."})
    reply2 = t2.json()["reply"]

    # Ensure feedback intro is varied and not identical
    assert reply1 != reply2
    assert "Cohere Rerank" in reply1 or "Rerank" in reply1 or "Precision" in reply1 or "Day" in reply1 or "retrieving" in reply1


def test_dynamic_mentor_evaluation_and_teaching_hints():
    """
    Tests the rewritten evaluation system:
    1. Removes fixed template phrases like 'Lacks technical depth' and 'Weak response'
    2. Provides teaching hints for weak answers and 'I don't know' responses
    3. Employs 0-3 (Very Weak), 4-6 (Basic Understanding), 7-10 (Strong Answer) scoring tiers
    """
    from agent.evaluator import evaluator
    from models import QuestionDetail

    q_rag = QuestionDetail(
        question_id="q1",
        question_number=1,
        total_questions=8,
        topic="RAG",
        day=7,
        difficulty="Medium",
        question_text="How do chunking and vector embeddings work in RAG?"
    )

    # 1. Test "I don't know" struggle answer
    eval_struggle = evaluator.evaluate(question=q_rag, candidate_answer="I don't know", turn_number=1)
    assert eval_struggle.score <= 0.39 # 0-3 tier (Very Weak)
    assert eval_struggle.level == "weak"
    assert eval_struggle.teaching_hint is not None
    assert "retrieving" in eval_struggle.teaching_hint.lower() or "embeddings" in eval_struggle.teaching_hint.lower()
    assert "lacks technical depth" not in eval_struggle.reason.lower()

    # 2. Test Basic Understanding answer (4-6 tier)
    eval_basic = evaluator.evaluate(question=q_rag, candidate_answer="RAG retrieves relevant passages using vector embeddings.", turn_number=2)
    assert 0.40 <= eval_basic.score <= 0.69 or eval_basic.level == "medium"
    assert eval_basic.teaching_hint is not None
    assert "lacks technical depth" not in eval_basic.reason.lower()

    # 3. Test Strong Answer (7-10 tier)
    eval_strong = evaluator.evaluate(
        question=q_rag,
        candidate_answer="RAG splits documents into overlapping chunks, computes dense vector embeddings, uses HNSW cosine similarity search to retrieve top-k passages, and reranks them with Cohere Rerank to optimize context precision and prevent hallucinations.",
        turn_number=3
    )
    assert eval_strong.score >= 0.70 # 7-10 tier (Strong)
    assert eval_strong.level == "strong"



