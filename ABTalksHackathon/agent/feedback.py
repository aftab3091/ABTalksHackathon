import os
import json
import time
import logging
from typing import Dict, Any, List

from config import settings
from models import FeedbackResponse, TopicFeedback, QuestionFeedbackDetail, ApiFeedbackSpec
from memory.session_memory import SessionState

logger = logging.getLogger("feedback")


class FeedbackSynthesizer:
    """
    Feedback Synthesizer module generating clear, actionable, realistic candidate feedback reports.

    Inputs:
    - full interview history (questions, answers, evaluation scores per turn)

    Output:
    {
        "overall_score": float (0-100),
        "strengths": List[str],
        "weaknesses": List[str],
        "recommendations": List[str]
    }
    """

    def __init__(self, prompt_path: str = "prompts/feedback_prompt.txt"):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if not os.path.isabs(prompt_path):
            alt_path = os.path.join(base_dir, prompt_path)
            if not os.path.exists(prompt_path) and os.path.exists(alt_path):
                prompt_path = alt_path
        self.prompt_path = prompt_path
        self.prompt_template = self._load_prompt_template()

    def _load_prompt_template(self) -> str:
        if os.path.exists(self.prompt_path):
            with open(self.prompt_path, "r", encoding="utf-8") as f:
                return f.read()
        return "Generate report for candidate [CANDIDATE_NAME] applying for [TARGET_ROLE]."

    def generate(self, session: SessionState) -> FeedbackResponse:
        turns_json = json.dumps(session.turns, indent=2)
        formatted_prompt = (
            self.prompt_template
            .replace("[CANDIDATE_NAME]", session.candidate_name)
            .replace("[TARGET_ROLE]", session.target_role)
            .replace("[EXPERIENCE_LEVEL]", session.experience_level)
            .replace("[TURNS_HISTORY_JSON]", turns_json)
        )

        raw_report = None

        if settings.GEMINI_API_KEY:
            try:
                from google import genai
                client = genai.Client(api_key=settings.GEMINI_API_KEY)
                response = client.models.generate_content(
                    model=settings.MODEL_NAME,
                    contents=formatted_prompt
                )
                text = response.text.strip()
                if text.startswith("```json"):
                    text = text[7:-3].strip()
                raw_report = json.loads(text)
            except Exception as e:
                logger.warning(f"Gemini API call failed during feedback synthesis: {e}")

        if not raw_report:
            raw_report = self._synthesize_realistic_feedback(session)

        topic_feedback_objs = [
            TopicFeedback(**tf) for tf in raw_report.get("topic_feedback", [])
        ]

        history_objs = [
            QuestionFeedbackDetail(**qh) for qh in raw_report.get("question_history", [])
        ]

        strengths = list(raw_report.get("strengths") or raw_report.get("overall_strengths") or [])
        weaknesses = list(raw_report.get("weaknesses") or raw_report.get("areas_for_improvement") or [])
        recommendations = list(raw_report.get("recommendations") or [])

        if not recommendations:
            recommendations = [f"Focus on deepening architectural trade-off analysis in {w}" for w in weaknesses[:2]] if weaknesses else ["Continue expanding multi-modal AI systems knowledge."]

        feedback_response = FeedbackResponse(
            session_id=session.session_id,
            candidate_name=session.candidate_name,
            target_role=session.target_role,
            experience_level=session.experience_level,
            total_questions_answered=len(session.turns),
            overall_score=float(raw_report.get("overall_score", 70.0)),
            strengths=strengths,
            weaknesses=weaknesses,
            recommendations=recommendations,
            recommendation=str(raw_report.get("recommendation", "Hire")),
            topic_feedback=topic_feedback_objs,
            overall_strengths=strengths,
            areas_for_improvement=weaknesses,
            question_history=history_objs,
            generated_at=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        )

        session.final_feedback = feedback_response.model_dump()
        session.is_completed = True
        return feedback_response

    def generate_spec_feedback(self, session: SessionState) -> ApiFeedbackSpec:
        from models import ApiFeedbackSpec
        fb_resp = self.generate(session)
        summary_text = (
            f"Candidate {fb_resp.candidate_name} completed all {fb_resp.total_questions_answered} technical interview turns for {fb_resp.target_role} "
            f"with an overall score of {fb_resp.overall_score}% ({fb_resp.recommendation}). "
            f"Demonstrated technical coverage across curriculum days {', '.join(map(str, session.days_covered))} and topics ({', '.join(session.topics_covered)})."
        )
        return ApiFeedbackSpec(
            summary=summary_text,
            strengths=fb_resp.strengths if fb_resp.strengths else ["Solid foundational clarity"],
            gaps=fb_resp.weaknesses if fb_resp.weaknesses else ["Explore quantitative performance benchmarking"],
            next=fb_resp.recommendations if fb_resp.recommendations else ["Deepen production system design trade-off analysis"]
        )

    def _synthesize_realistic_feedback(self, session: SessionState) -> Dict[str, Any]:
        """
        Synthesizes realistic, clear, actionable feedback based on interview history and evaluation scores.
        """
        topic_scores: Dict[str, List[float]] = {}
        history_details = []

        total_weighted_score = 0.0
        turn_count = len(session.turns)

        for idx, turn in enumerate(session.turns, start=1):
            q = turn["question"]
            ans = turn["candidate_answer"]
            ev = turn["evaluation"]
            topic = q["topic"]

            raw_score = ev.get("score", 0.6)
            # Normalize 0-1 scale to 0-100 scale for feedback reporting
            score_100 = raw_score * 100.0 if raw_score <= 1.0 else raw_score * 10.0
            total_weighted_score += score_100

            if topic not in topic_scores:
                topic_scores[topic] = []
            topic_scores[topic].append(score_100)

            history_details.append({
                "question_number": idx,
                "topic": topic,
                "difficulty": q["difficulty"],
                "question_text": q["question_text"],
                "candidate_answer": ans,
                "score": round(score_100 / 10.0, 1),
                "evaluation_summary": ev.get("reason") or ev.get("feedback") or "Evaluated response.",
                "ideal_answer_highlights": ev.get("strengths", [])
            })

        overall_score = round(total_weighted_score / max(turn_count, 1), 1)

        topic_feedback_list = []
        strengths = []
        weaknesses = []
        recommendations = []

        TOPIC_SPECIFIC_GAPS = {
            "RAG": "Identified technical gaps in document chunking strategies, hybrid BM25 retrieval, and Cohere Rerank models.",
            "Vector DB": "Identified technical gaps in vector index mechanics including HNSW efConstruction graph parameters, IVF centroids, and PQ quantization.",
            "Prompt Engineering": "Missed specific structural techniques like Chain-of-Thought (CoT) reasoning tokens, Few-Shot exemplars, and strict Pydantic JSON schemas.",
            "Agents": "Missed key agent execution mechanisms including the ReAct observation loop, tool function calling schemas, and supervisor task delegation."
        }

        TOPIC_SPECIFIC_RECOMMENDATIONS = {
            "RAG": "Review chunk size overlap boundaries, hybrid BM25 + dense vector search, and Context Precision/Recall evaluation metrics.",
            "Vector DB": "Practice explaining Cosine Similarity vs Euclidean L2 distance metrics, HNSW graph parameters, and Product Quantization (PQ/SQ8).",
            "Prompt Engineering": "Build hands-on exemplars for Few-Shot prompting, Chain-of-Thought (CoT) reasoning tokens, and dual-LLM token sandwiching guardrails.",
            "Agents": "Implement multi-agent supervisor controllers, tool execution schemas, and persistent vector memory state loops."
        }

        for topic in settings.TOPICS:
            scores = topic_scores.get(topic, [60.0])
            avg_topic_score = round(sum(scores) / len(scores), 1)

            if avg_topic_score >= 75.0:
                rating = "Expert"
                t_strengths = [f"Strong technical depth in {topic} architecture and trade-off choices"]
                t_growth = ["Continue exploring cutting-edge multi-modal extensions"]
                summary = f"Demonstrated high competency and clear architectural explanations in {topic}."
                strengths.append(f"Clear technical correctness and architectural depth in {topic}.")
            elif avg_topic_score >= 50.0:
                rating = "Proficient"
                t_strengths = [f"Good foundational grasp of {topic} principles"]
                t_growth = [f"Deepen trade-off analysis for production scaling in {topic}"]
                summary = f"Solid foundational knowledge of {topic} with room for deeper trade-off analysis."
                recommendations.append(f"Practice detailing production scaling trade-offs and latency metrics in {topic}.")
            else:
                rating = "Developing"
                t_strengths = [f"Basic awareness of {topic} concepts"]
                t_growth = [f"Review core definitions and implementation protocols in {topic}"]
                summary = f"Identified technical gaps in {topic} requiring foundational review."
                weaknesses.append(TOPIC_SPECIFIC_GAPS.get(topic, f"Identified technical gaps in {topic} operational mechanics."))
                recommendations.append(TOPIC_SPECIFIC_RECOMMENDATIONS.get(topic, f"Review foundational design patterns and indexing algorithms in {topic}."))

        if not strengths:
            strengths.append("Communicates ideas clearly and engages constructively with interview questions.")
        if not weaknesses:
            weaknesses.append("Could provide more quantitative performance benchmarks during system design scenarios.")
        if not recommendations:
            recommendations.append("Continue building end-to-end multi-modal AI applications and optimizing pipeline latency.")

        if overall_score >= 82.0:
            recommendation = "Strong Hire"
        elif overall_score >= 68.0:
            recommendation = "Hire"
        elif overall_score >= 52.0:
            recommendation = "Lean Hire"
        else:
            recommendation = "Needs Improvement"

        return {
            "overall_score": overall_score,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "recommendations": recommendations,
            "recommendation": recommendation,
            "topic_feedback": topic_feedback_list,
            "question_history": history_details
        }


feedback_synthesizer = FeedbackSynthesizer()
