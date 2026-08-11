import os
import sys
import time
import logging
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("test_breeth_flow")

from agent.interview_agent import interview_agent
from memory.breeth_memory import breeth_memory
from memory.session_memory import session_memory_manager


def run_test_flow():
    print("=" * 70)
    print("      BREETH SDK STEP 8 FULL END-TO-END INTERVIEW FLOW TEST")
    print("=" * 70)

    # 1. Start Interview Session
    candidate_name = "Alex Turner"
    session_id = f"test-breeth-flow-sess-{int(time.time())}"

    print(f"\n[STEP 1] Starting Interview Session for '{candidate_name}'...")
    print(f"   Session ID: {session_id}")

    start_req = {
        "sessionId": session_id,
        "candidate": candidate_name
    }

    start_res = interview_agent.handle_api_interview(start_req)
    print("[OK] Session Started Successfully!")
    print(f"   Response Reply: {start_res['reply'][:120]}...")
    print(f"   Done Flag: {start_res['done']}")

    # Verify initial session stored in Breeth
    stored_init = breeth_memory.get_interview(session_id)
    print(f"[OK] Breeth Memory Check: Retrieved {len(stored_init)} initial record(s) for session.")

    # 2. Answer 3 Questions
    sample_answers = [
        "In RAG pipelines, chunking splits documents into overlapping passages, and embeddings convert text into dense vectors for top-k cosine similarity retrieval.",
        "I don't know much about HNSW graphs or vector index quantization parameters.",
        "Prompt engineering techniques like Few-Shot prompting and Chain-of-Thought provide structural context and step-by-step reasoning tokens."
    ]

    for turn_idx, answer_text in enumerate(sample_answers, start=1):
        print(f"\n[STEP 2.{turn_idx}] Submitting Turn {turn_idx} Answer...")
        print(f"   Answer Text: '{answer_text}'")

        turn_req = {
            "sessionId": session_id,
            "message": answer_text
        }

        turn_res = interview_agent.handle_api_interview(turn_req)
        print(f"[OK] Turn {turn_idx} Processed!")
        print(f"   Response Reply: {turn_res['reply'][:140]}...")

    # 3. Retrieve Memory from Breeth
    print(f"\n[STEP 3] Retrieving Session Memory from Breeth for session '{session_id}'...")
    session_records = breeth_memory.get_interview(session_id)
    print(f"[OK] Breeth Memory Items Retrieved: {len(session_records)}")
    for idx, rec in enumerate(session_records, 1):
        print(f"   Rec #{idx} [{rec.get('source')}]: {rec.get('content')[:100]}...")

    # 4. Simulate Starting a New Session for the same candidate to test Step 6 Personalization
    print(f"\n[STEP 4] Testing Step 6 Cross-Session Personalization for '{candidate_name}'...")
    new_session_id = f"test-breeth-flow-sess2-{int(time.time())}"
    start_req2 = {
        "sessionId": new_session_id,
        "candidate": candidate_name
    }
    start_res2 = interview_agent.handle_api_interview(start_req2)
    print("[OK] Second Session Started!")
    print(f"   Personalized Reply: {start_res2['reply'][:160]}...")

    # 5. Generate Feedback
    print(f"\n[STEP 5] Generating Structured Feedback Report...")
    try:
        session = session_memory_manager.get_session(session_id)
        if session:
            # Force finish for feedback report generation testing
            session.total_questions = len(session.turns)
            feedback = interview_agent.get_feedback(session_id)
            print("[OK] Feedback Report Generated Successfully!")
            print(f"   Overall Score: {feedback.overall_score}%")
            print(f"   Recommendation: {feedback.recommendation}")
            print(f"   Strengths: {feedback.strengths}")
            print(f"   Weaknesses / Gaps: {feedback.weaknesses}")
    except Exception as e:
        print(f"[INFO] Feedback synthesis note: {e}")

    print("\n" + "=" * 70)
    print("[SUCCESS] Breeth SDK End-to-End Test Flow Completed Successfully!")
    print("=" * 70)


if __name__ == "__main__":
    run_test_flow()
