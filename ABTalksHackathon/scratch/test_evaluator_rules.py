import sys
import os

# Ensure workspace root is in path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))

from models import QuestionDetail
from agent.evaluator import evaluator

def run_strict_tests():
    print("=== Testing CRITICAL Strict Evaluation Engine Rules ===")

    q_rag = QuestionDetail(
        question_id="q1",
        question_number=1,
        total_questions=8,
        topic="RAG",
        day=7,
        difficulty="Medium",
        question_text="How do you handle chunking and re-ranking in a document retrieval pipeline?"
    )

    q_vdb = QuestionDetail(
        question_id="q2",
        question_number=2,
        total_questions=8,
        topic="Vector DB",
        day=8,
        difficulty="Hard",
        question_text="Compare HNSW graphs and IVF indexing for vector similarity search."
    )

    q_prompt = QuestionDetail(
        question_id="q3",
        question_number=3,
        total_questions=8,
        topic="Prompt Engineering",
        day=12,
        difficulty="Medium",
        question_text="How do you structure system prompts and few-shot examples for structured output?"
    )

    q_agents = QuestionDetail(
        question_id="q4",
        question_number=4,
        total_questions=8,
        topic="Agents",
        day=22,
        difficulty="Hard",
        question_text="Explain how AI agents execute tool function calling in a ReAct loop."
    )

    # 1. Irrelevant Answer Check & Hard Scoring Rule (0-2 scale) & Exact Return Message
    ans_irrelevant = "I really like designing web layouts using CSS flexbox and HTML5 semantic tags."
    eval_irrel = evaluator.evaluate(question=q_rag, candidate_answer=ans_irrelevant, turn_number=1)
    print("\n[Rule 1, 2, 4, 5: Irrelevant Answer & Hard Score Cap (0-2)]")
    print(f"Score: {eval_irrel.score} (Expected 0.00-0.20 / 0-2 scale)")
    print(f"Accuracy: {eval_irrel.technical_accuracy} (Expected 'Irrelevant Answer')")
    print(f"Explanation: '{eval_irrel.explanation}' (Expected exact required string)")
    print(f"Strengths: {eval_irrel.strengths} (Expected empty list [])")
    
    assert eval_irrel.score <= 0.20, f"Score MUST be between 0-2 (0.00-0.20), got {eval_irrel.score}"
    assert eval_irrel.technical_accuracy == "Irrelevant Answer"
    assert eval_irrel.explanation == "This answer does not address the question topic."
    assert len(eval_irrel.strengths) == 0, "No fake positive strengths allowed for irrelevant answers"

    # 2. Progressive Penalty for Repeated Answers (2 -> 1 -> 0)
    prev = ["I really like designing web layouts using CSS flexbox."]
    
    # 1st Repeat
    eval_rep1 = evaluator.evaluate(question=q_vdb, candidate_answer=prev[0], turn_number=2, previous_answers=prev)
    print("\n[Rule 3 & 7: 1st Repeated Answer Penalty]")
    print(f"Score: {eval_rep1.score} (Expected 0.20 / 2 out of 10)")
    print(f"Accuracy: {eval_rep1.technical_accuracy} (Expected 'Repeated answer detected')")
    assert eval_rep1.score == 0.20, f"1st repeat score must be 0.20, got {eval_rep1.score}"
    assert eval_rep1.technical_accuracy == "Repeated answer detected"

    # 2nd Repeat
    prev.append(prev[0])
    eval_rep2 = evaluator.evaluate(question=q_prompt, candidate_answer=prev[0], turn_number=3, previous_answers=prev)
    print("\n[Rule 3 & 7: 2nd Repeated Answer Penalty]")
    print(f"Score: {eval_rep2.score} (Expected 0.10 / 1 out of 10)")
    assert eval_rep2.score == 0.10, f"2nd repeat score must be 0.10, got {eval_rep2.score}"

    # 3rd Repeat
    prev.append(prev[0])
    eval_rep3 = evaluator.evaluate(question=q_agents, candidate_answer=prev[0], turn_number=4, previous_answers=prev)
    print("\n[Rule 3 & 7: 3rd Repeated Answer Penalty]")
    print(f"Score: {eval_rep3.score} (Expected 0.00 / 0 out of 10)")
    assert eval_rep3.score == 0.00, f"3rd repeat score must be 0.00, got {eval_rep3.score}"

    # 3. Topic Keyword Validation
    ans_rag_kw = "We perform document chunking and dense embedding retrieval before reranking."
    eval_rag = evaluator.evaluate(question=q_rag, candidate_answer=ans_rag_kw, turn_number=1)
    print("\n[Rule 6: RAG Keyword Match]")
    print(f"Score: {eval_rag.score} (Expected >= 0.40)")
    assert eval_rag.score >= 0.40

    ans_vdb_kw = "We compute cosine similarity and build HNSW index for fast search."
    eval_vdb = evaluator.evaluate(question=q_vdb, candidate_answer=ans_vdb_kw, turn_number=1)
    print("\n[Rule 6: Vector DB Keyword Match]")
    print(f"Score: {eval_vdb.score} (Expected >= 0.40)")
    assert eval_vdb.score >= 0.40

    ans_prompt_kw = "We format system prompt with few-shot examples for structured JSON output."
    eval_prompt = evaluator.evaluate(question=q_prompt, candidate_answer=ans_prompt_kw, turn_number=1)
    print("\n[Rule 6: Prompt Engineering Keyword Match]")
    print(f"Score: {eval_prompt.score} (Expected >= 0.40)")
    assert eval_prompt.score >= 0.40

    ans_agents_kw = "Agents use tools and function calling to execute API actions in a loop."
    eval_agents = evaluator.evaluate(question=q_agents, candidate_answer=ans_agents_kw, turn_number=1)
    print("\n[Rule 6: Agents Keyword Match]")
    print(f"Score: {eval_agents.score} (Expected >= 0.40)")
    assert eval_agents.score >= 0.40

    print("\n[SUCCESS] ALL CRITICAL RELEVANCE AND EVALUATION RULES PASSED 100% PERFECTLY!")

if __name__ == "__main__":
    run_strict_tests()
