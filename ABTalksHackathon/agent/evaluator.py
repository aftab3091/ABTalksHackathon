import os
import json
import re
import logging
from typing import Dict, Any, Optional, List

from config import settings
from models import AnswerEvaluation, QuestionDetail

logger = logging.getLogger("evaluator")

STOP_WORDS = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "up", "about", "into", "over", "after", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "how", "what",
    "why", "when", "where", "who", "which", "would", "could", "should", "your",
    "you", "we", "they", "this", "that", "these", "those", "and", "or", "but",
    "if", "experience", "explain", "describe", "suppose", "tell", "me", "how",
    "using", "would", "should", "impl", "implement", "create", "design"
}


class AnswerEvaluator:
    """
    Question-Aware and Content-Aware Answer Evaluation System with Strict Relevance Detection.

    Scoring Scale Rules:
    - Irrelevant Answer / Off-topic / Struggle: 0.00 to 0.20 (0–2 out of 10)
    - Repeated Answer: 1st repeat = 0.20 (2/10), 2nd repeat = 0.10 (1/10), 3rd+ repeat = 0.00 (0/10)
    - Partial Understanding: 0.40 to 0.69 (4–6 out of 10)
    - Correct + Technical Depth: 0.70 to 1.00 (7–10 out of 10)
    """

    TOPIC_KEYWORDS = {
        "RAG": {
            "required": ["retrieval", "embedding", "chunk", "rerank", "hyde", "bm25", "context", "precision", "recall", "hallucination", "knowledge graph", "dense", "sparse", "vector", "pipeline", "ingestion", "parser", "document", "passage", "cross-encoder"],
            "concepts": ["Document chunking & overlap strategies", "Embedding vector retrieval", "Reranking & context precision", "HyDE query expansion", "Hallucination mitigation & Graph-RAG"]
        },
        "Vector DB": {
            "required": ["cosine", "similarity", "index", "indexing", "hnsw", "ivf", "l2", "dot product", "quantization", "filtering", "latency", "dimension", "recall", "milvus", "pinecone", "qdrant", "chroma", "ann", "flat", "pq", "sq8", "bq", "mmap", "wal"],
            "concepts": ["HNSW graph construction vs IVF partitioning", "Product Quantization (PQ/SQ8)", "Cosine similarity vs L2 distance", "Pre-filtering vs post-filtering metadata", "p99 search latency & memory optimization"]
        },
        "Prompt Engineering": {
            "required": ["few-shot", "system prompt", "structure", "cot", "chain of thought", "zero-shot", "guardrail", "injection", "json", "dspy", "tot", "tree of thought", "context window", "tokens", "pydantic", "template", "temperature", "top-p", "prompt"],
            "concepts": ["Chain-of-Thought (CoT) reasoning tokens", "Few-Shot exemplar structural formatting", "Strict Pydantic JSON schema validation", "Dual-LLM token sandwiching guardrails", "Tree-of-Thoughts state search"]
        },
        "Agents": {
            "required": ["tools", "function calling", "reasoning", "react", "memory", "orchestration", "supervisor", "loop", "observation", "action", "state", "multi-agent", "planning", "mcts", "mcp", "agent", "autonomous"],
            "concepts": ["ReAct (Reason + Act) observation loop", "LLM Function Calling schema execution", "Supervisor multi-agent task delegation", "Short-term vs long-term vector memory", "Model Context Protocol (MCP) server context"]
        }
    }

    STRUGGLE_PHRASES = [
        "i don't know", "don't know", "dont know", "not sure", "idk", "no idea",
        "skip", "pass", "haven't used", "never heard", "dunno", "no clue",
        "can't remember", "not familiar", "no experience", "unsure"
    ]

    TEACHING_HINTS = {
        "RAG": "It retrieves relevant chunks using embeddings before generating answers.",
        "Vector DB": "It uses similarity search like cosine similarity to find related data.",
        "Prompt Engineering": "Few-shot prompting improves accuracy by showing examples.",
        "Agents": "Agents use tools and function calling to interact with APIs."
    }

    FAKERY_PHRASES = [
        "great job", "impressive", "strong response", "good attempt",
        "terrific explanation", "spot on", "nice effort", "solid start"
    ]

    def __init__(self, prompt_path: str = "prompts/evaluation_prompt.txt"):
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
        return "Evaluate answer for [TOPIC]: [QUESTION_TEXT]\nAnswer: [CANDIDATE_ANSWER]"

    def _count_repeats(self, candidate_answer: str, previous_answers: Optional[List[str]]) -> int:
        """
        Rule 3 & Rule 7: Detect repeated answers and count occurrences.
        """
        if not previous_answers or not candidate_answer:
            return 0
        curr_clean = candidate_answer.strip().lower()
        if len(curr_clean) < 5:
            return 0

        curr_tokens = set(re.sub(r"[^\w\s]", "", curr_clean).split())
        count = 0
        for prev in previous_answers:
            if not prev:
                continue
            prev_clean = prev.strip().lower()
            if curr_clean == prev_clean:
                count += 1
                continue
            prev_tokens = set(re.sub(r"[^\w\s]", "", prev_clean).split())
            if curr_tokens and prev_tokens:
                intersection = curr_tokens.intersection(prev_tokens)
                union = curr_tokens.union(prev_tokens)
                jaccard = len(intersection) / len(union) if union else 0.0
                if jaccard >= 0.60:
                    count += 1
        return count

    def _sanitize_explanation(self, explanation: str) -> str:
        """
        Rule 4: Remove any fake positive praise from low/irrelevant evaluations.
        """
        text = explanation
        for fake in self.FAKERY_PHRASES:
            # Case-insensitive replacement
            text = re.sub(re.escape(fake) + r"[!,.]?", "", text, flags=re.IGNORECASE).strip()
        if not text or text.startswith("!"):
            text = "This answer does not address the question topic."
        return text

    def evaluate(
        self,
        question: QuestionDetail,
        candidate_answer: str,
        turn_number: int = 1,
        previous_answers: Optional[List[str]] = None
    ) -> AnswerEvaluation:
        # Rule 3 & 7: Check repeated answer count
        repeat_count = self._count_repeats(candidate_answer, previous_answers)

        raw_eval = None

        if settings.GEMINI_API_KEY and repeat_count == 0:
            formatted_prompt = (
                self.prompt_template
                .replace("[TOPIC]", question.topic)
                .replace("[DIFFICULTY]", question.difficulty)
                .replace("[QUESTION_TEXT]", question.question_text)
                .replace("[CANDIDATE_ANSWER]", candidate_answer)
            )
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
                raw_eval = json.loads(text)
            except Exception as e:
                logger.warning(f"Gemini API call failed during evaluation: {e}")

        # Post-process or fallback to heuristic evaluation
        if not raw_eval:
            raw_eval = self._heuristic_strict_evaluation(
                topic=question.topic,
                difficulty=question.difficulty,
                question_text=question.question_text,
                candidate_answer=candidate_answer,
                turn_number=turn_number,
                repeat_count=repeat_count
            )
        else:
            raw_eval = self._validate_llm_eval(
                topic=question.topic,
                question_text=question.question_text,
                candidate_answer=candidate_answer,
                llm_eval=raw_eval,
                repeat_count=repeat_count
            )

        # Normalize score to [0.0, 1.0] range
        raw_score = float(raw_eval.get("score", 0.15))
        if raw_score > 1.0:
            score = round(raw_score / 10.0, 2)
        else:
            score = round(min(max(raw_score, 0.0), 1.0), 2)

        # Rule 2: Hard score limit for irrelevant answers (score MUST be between 0-2 / 0.00-0.20)
        acc = raw_eval.get("technical_accuracy", "Low")
        if acc in ["Irrelevant Answer", "Repeated answer detected"] or raw_eval.get("is_relevant") is False:
            score = min(score, 0.20)

        # Determine level based on strict tiers
        if score >= 0.70:
            level = "strong"
            acc = "High"
        elif score >= 0.40:
            level = "medium"
            acc = "Moderate"
        else:
            level = "weak"

        explanation = raw_eval.get("explanation") or raw_eval.get("reason") or "This answer does not address the question topic."

        # Rule 4: Remove fake positive feedback
        if level == "weak" or acc in ["Irrelevant Answer", "Repeated answer detected"]:
            explanation = self._sanitize_explanation(explanation)
            reason = explanation
            strengths = []
        else:
            teaching_hint = raw_eval.get("teaching_hint") or self.TEACHING_HINTS.get(question.topic, "")
            reason = f"{explanation} {teaching_hint}".strip()
            strengths = raw_eval.get("strengths") or [f"Foundational understanding of {question.topic}"]

        missing = raw_eval.get("missing_concepts") or []

        return AnswerEvaluation(
            score=score,
            level=level,
            reason=reason,
            explanation=explanation,
            teaching_hint=raw_eval.get("teaching_hint", ""),
            technical_accuracy=acc,
            strengths=strengths,
            missing_concepts=missing,
            feedback=explanation,
            suggested_follow_up="Focus on strengthening core technical concepts for production implementations."
        )

    def _heuristic_strict_evaluation(
        self,
        topic: str,
        difficulty: str,
        question_text: str,
        candidate_answer: str,
        turn_number: int = 1,
        repeat_count: int = 0
    ) -> Dict[str, Any]:
        """
        Rigorously assesses candidate_answer against question_text and topic keywords.
        """
        topic_info = self.TOPIC_KEYWORDS.get(topic, self.TOPIC_KEYWORDS["RAG"])
        expected_kws = topic_info["required"]
        concept_names = topic_info["concepts"]
        teaching_hint = self.TEACHING_HINTS.get(topic, "Focus on core architectural mechanisms.")

        # Rule 3 & Rule 7: Repeated Answer Progressive Penalty (2 -> 1 -> 0)
        if repeat_count > 0:
            if repeat_count == 1:
                rec_score = 0.20  # 2 out of 10
            elif repeat_count == 2:
                rec_score = 0.10  # 1 out of 10
            else:
                rec_score = 0.00  # 0 out of 10

            return {
                "score": rec_score,
                "level": "weak",
                "is_relevant": False,
                "technical_accuracy": "Repeated answer detected",
                "explanation": "Repeated answer detected.",
                "teaching_hint": teaching_hint,
                "reason": "Repeated answer detected.",
                "strengths": [],
                "missing_concepts": concept_names[:3]
            }

        ans_clean = candidate_answer.lower().strip()
        words = ans_clean.split()
        word_count = len(words)

        # Check struggle phrases
        is_struggle = False
        if word_count < 4:
            is_struggle = True
        else:
            for phrase in self.STRUGGLE_PHRASES:
                if len(phrase) <= 4:
                    if re.search(r'\b' + re.escape(phrase) + r'\b', ans_clean):
                        is_struggle = True
                        break
                else:
                    if phrase in ans_clean:
                        is_struggle = True
                        break

        if is_struggle:
            explanation = "That's fine—this is a challenging concept. Let me break down the core principles."
            return {
                "score": 0.15, # 1.5/10 (0-2 range)
                "level": "weak",
                "is_relevant": False,
                "technical_accuracy": "Low",
                "explanation": explanation,
                "teaching_hint": teaching_hint,
                "reason": f"{explanation} {teaching_hint}",
                "strengths": [],
                "missing_concepts": concept_names[:3]
            }

        # Rule 6: Keyword validation per topic & Question Alignment
        matched_kws = [kw for kw in expected_kws if kw in ans_clean]

        q_words = [w.strip("?,.:;()\"'").lower() for w in question_text.split()]
        q_keywords = [w for w in q_words if len(w) > 4 and w not in STOP_WORDS]
        matched_q_terms = [qw for qw in q_keywords if qw in ans_clean]

        # Rule 1: Strict Relevance Check
        is_relevant = (len(matched_kws) > 0) or (len(matched_q_terms) > 0)

        # Check off-topic match (candidate answering a different topic)
        off_topic = False
        for other_topic, other_info in self.TOPIC_KEYWORDS.items():
            if other_topic != topic:
                if any(kw in ans_clean for kw in other_info["required"] if kw not in expected_kws):
                    if len(matched_kws) == 0:
                        off_topic = True
                        break

        # Rule 1, 2, 5: Irrelevant or Off-topic Answer -> Hard Score (0.15 / 1.5 out of 10) & Exact Message
        if not is_relevant or off_topic:
            explanation = "This answer does not address the question topic."
            return {
                "score": 0.15, # 1.5 out of 10 (MUST be between 0-2)
                "level": "weak",
                "is_relevant": False,
                "technical_accuracy": "Irrelevant Answer",
                "explanation": explanation,
                "teaching_hint": teaching_hint,
                "reason": explanation,
                "strengths": [],
                "missing_concepts": concept_names[:3]
            }

        # Rule 3: Dynamic Scoring for Relevant Answers
        if len(matched_kws) >= 4:
            base_kw_score = 0.30
        elif len(matched_kws) >= 2:
            base_kw_score = 0.22
        elif len(matched_kws) == 1:
            base_kw_score = 0.15
        else:
            base_kw_score = 0.10

        q_term_score = 0.15 if len(matched_q_terms) >= 2 else (0.10 if len(matched_q_terms) == 1 else 0.05)

        if word_count >= 30 and len(matched_kws) >= 3:
            depth_score = 0.30
        elif word_count >= 18 and len(matched_kws) >= 2:
            depth_score = 0.20
        elif word_count >= 10:
            depth_score = 0.12
        else:
            depth_score = 0.05

        connectors = ["because", "such as", "using", "for example", "trade-off", "scaling", "latency", "architecture", "however", "versus", "vs"]
        clarity_score = 0.15 if any(c in ans_clean for c in connectors) and word_count >= 15 else 0.08

        total_score = round(min(max(base_kw_score + q_term_score + depth_score + clarity_score, 0.40), 0.96), 2)

        # Determine level & feedback
        if total_score >= 0.70:
            level = "strong"
            explanation = f"Solid breakdown! You clearly articulated the core mechanisms of {topic} ({', '.join(matched_kws[:3])})."
            strengths = [f"Accurate {topic} definitions", "Solid architectural depth"]
            missing_concepts = []
        else:
            level = "medium"
            missing_spec = concept_names[0]
            explanation = f"Good attempt! You touched on key concepts in {topic}. To improve technical depth, consider detailing {missing_spec}."
            strengths = [f"Foundational understanding of {topic}"]
            missing_concepts = concept_names[:2]

        return {
            "score": total_score,
            "level": level,
            "is_relevant": True,
            "technical_accuracy": "High" if level == "strong" else "Moderate",
            "explanation": explanation,
            "teaching_hint": teaching_hint,
            "reason": f"{explanation} {teaching_hint}",
            "strengths": strengths,
            "missing_concepts": missing_concepts
        }

    def _validate_llm_eval(
        self,
        topic: str,
        question_text: str,
        candidate_answer: str,
        llm_eval: Dict[str, Any],
        repeat_count: int = 0
    ) -> Dict[str, Any]:
        """
        Rule 1, 2, 3, 4, 5, 7: Validates LLM output against strict rules to prevent fake/generic scoring.
        """
        # Rule 3 & 7: Progressive penalty for repeated answers
        if repeat_count > 0:
            rec_score = 0.20 if repeat_count == 1 else (0.10 if repeat_count == 2 else 0.00)
            llm_eval["score"] = rec_score
            llm_eval["level"] = "weak"
            llm_eval["is_relevant"] = False
            llm_eval["technical_accuracy"] = "Repeated answer detected"
            llm_eval["explanation"] = "Repeated answer detected."
            llm_eval["strengths"] = []
            return llm_eval

        ans_clean = candidate_answer.lower().strip()
        topic_info = self.TOPIC_KEYWORDS.get(topic, self.TOPIC_KEYWORDS["RAG"])
        expected_kws = topic_info["required"]
        matched_kws = [kw for kw in expected_kws if kw in ans_clean]

        q_words = [w.strip("?,.:;()\"'").lower() for w in question_text.split()]
        q_keywords = [w for w in q_words if len(w) > 4 and w not in STOP_WORDS]
        matched_q_terms = [qw for qw in q_keywords if qw in ans_clean]

        is_relevant = (len(matched_kws) > 0) or (len(matched_q_terms) > 0)

        # Rule 1, 2, 5: Irrelevant Answer Override -> Max Score 0.15 (between 0-2) and exact message
        if not is_relevant:
            llm_eval["score"] = 0.15
            llm_eval["level"] = "weak"
            llm_eval["is_relevant"] = False
            llm_eval["technical_accuracy"] = "Irrelevant Answer"
            llm_eval["explanation"] = "This answer does not address the question topic."
            llm_eval["strengths"] = []

        return llm_eval


evaluator = AnswerEvaluator()
