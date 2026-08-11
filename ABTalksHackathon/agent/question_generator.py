import os
import uuid
import json
import logging
import random
import re
from typing import Optional, List, Dict, Any

from config import settings
from models import QuestionDetail
from memory.session_memory import SessionState
from agent.curriculum_retriever import curriculum_retriever

logger = logging.getLogger("question_generator")

STOP_WORDS = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "up", "about", "into", "over", "after", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "how", "what",
    "why", "when", "where", "who", "which", "would", "could", "should", "your",
    "you", "we", "they", "this", "that", "these", "those", "and", "or", "but",
    "if", "experience", "explain", "describe", "suppose", "tell", "me"
}


def _normalize_text(text: str) -> str:
    """Normalize text by lowercasing, stripping punctuation, and filtering common stop words."""
    if not text:
        return ""
    text_clean = re.sub(r"[^\w\s]", "", text.lower())
    words = [w for w in text_clean.split() if w not in STOP_WORDS]
    return " ".join(words)


def _is_duplicate(candidate: str, previous_questions: List[str]) -> bool:
    """
    Duplicate Detection:
    Checks exact string match and token overlap (Jaccard & subset ratio) against all previous questions.
    Returns True if candidate question is identical or too similar.
    """
    if not candidate or not previous_questions:
        return False

    cand_raw = candidate.strip().lower()
    cand_norm = _normalize_text(candidate)
    cand_tokens = set(cand_norm.split())

    for prev in previous_questions:
        if not prev:
            continue
        prev_raw = prev.strip().lower()
        if cand_raw == prev_raw:
            return True

        prev_norm = _normalize_text(prev)
        prev_tokens = set(prev_norm.split())

        if not cand_tokens or not prev_tokens:
            continue

        intersection = cand_tokens.intersection(prev_tokens)
        union = cand_tokens.union(prev_tokens)
        jaccard = len(intersection) / len(union) if union else 0.0

        min_len = min(len(cand_tokens), len(prev_tokens))
        subset_ratio = len(intersection) / min_len if min_len > 0 else 0.0

        if jaccard >= 0.55 or subset_ratio >= 0.75:
            return True

    return False


class QuestionGenerator:
    """
    Human-Like Question Generator module:
    - Conversational tone (peer-to-peer Lead Engineer style)
    - Probing 'why' and 'how' technical follow-ups
    - Non-repetitive generation (duplicate detection & temperature sampling)
    - Fallback pool of 10-15 questions per topic with randomized selection
    """

    QUESTION_BANK = {
        "RAG": {
            "Easy": [
                "In your experience with document ingestion pipelines, how do you determine the optimal chunk size and overlap when parsing multi-page contracts, and why does overlap matter?",
                "When your embedding model converts text into dense vectors, how do you handle user queries with specific SKU codes or sparse keywords, and why can dense retrieval fail here?",
                "How do you evaluate whether your RAG retriever is returning relevant passages versus filler text before passing them to the LLM?",
                "What strategies do you use for metadata extraction during document processing to enable effective pre-filtering before semantic vector search?"
            ],
            "Medium": [
                "Suppose your production RAG pipeline suffers from the 'Lost in the Middle' problem with 20+ retrieved passages. How would you implement a re-ranking strategy, and why does positioning top chunks at the prompt boundaries help?",
                "How would you design an Advanced RAG pipeline using Query Rewriting or HyDE (Hypothetical Document Embeddings) to handle vague user queries, and why is query expansion effective?",
                "If your enterprise RAG application needs to update 100,000 documents daily, how do you handle real-time vector index refresh without causing retrieval downtime?",
                "How do you measure and mitigate embedding drift when updating underlying embedding models in a live production RAG system?"
            ],
            "Hard": [
                "Why do semantic hallucinations occur in multi-step comparative RAG workflows, and how would you design a Graph-RAG architecture with strict source attribution to prevent them?",
                "How do you measure and automatically optimize Context Precision, Context Recall, and Faithfulness metrics in an automated CI/CD RAG evaluation pipeline?",
                "Design a fault-tolerant multi-modal RAG architecture for an enterprise portal. How do you handle live tabular data, streaming news feeds, and strict source verification?",
                "How would you construct a self-correcting RAG pipeline (Corrective RAG / CRAG) that evaluates retrieval relevance dynamically and triggers web search fallbacks?"
            ]
        },
        "Vector DB": {
            "Easy": [
                "Why is Cosine Similarity often preferred over Euclidean Distance (L2) for normalized text embeddings, and how does vector dimension impact search speed?",
                "How does a Vector Database handle metadata filtering (e.g. filtering by tenant_id or date) during vector similarity queries, and why can post-filtering be inefficient?",
                "What is the core difference between traditional B-tree database indexing and approximate nearest neighbor (ANN) vector indexing, and why is exact search impractical at scale?",
                "How do index build times and memory requirements compare when setting up flat indexes versus hierarchical graph indexes for vector collections?"
            ],
            "Medium": [
                "In a production cluster running HNSW versus IVF indexing, why does HNSW achieve lower search latency, and how do you manage its higher memory footprint?",
                "How do you implement Hybrid Search combining sparse BM25 keyword scores with dense vector similarity in systems like Qdrant, Pinecone, or Milvus, and how do you weight the scores?",
                "When scaling a vector index to 50 million 1536-dimensional vectors, how does Product Quantization (PQ) compress RAM usage without degrading recall?",
                "How do write-ahead logs (WAL) and memory-mapped files (mmap) enable high-throughput vector insertions while preserving query latency?"
            ],
            "Hard": [
                "How would you architect a distributed vector database cluster to guarantee p99 search latency under 10ms with continuous high-frequency vector writes, and why is sharding key?",
                "Explain how Binary Quantization (BQ) and Scalar Quantization (SQ8) preserve retrieval recall while reducing memory footprint by up to 16x at multi-billion vector scale.",
                "Why is pre-filtering critical over post-filtering when dealing with highly restrictive, high-cardinality metadata queries in high-dimensional vector search?",
                "How do you benchmark and resolve memory fragmentation and Garbage Collection pauses in dedicated high-concurrency vector engine nodes?"
            ]
        },
        "Prompt Engineering": {
            "Easy": [
                "How do you structure system prompts and Few-Shot examples to enforce parseable JSON outputs from an LLM, and why is strict Pydantic validation necessary?",
                "What is the operational difference between Zero-Shot and Few-Shot prompting, and how does providing concrete examples impact model task accuracy?",
                "How do you protect your public-facing LLM application against basic prompt injection attacks, and why are simple string checks insufficient?",
                "What techniques do you use to control temperature and top-p sampling parameters when trading off creativity versus deterministic output formatting?"
            ],
            "Medium": [
                "When engineering prompts for complex reasoning, why does Chain-of-Thought (CoT) prompting improve accuracy, and how do you evaluate CoT outputs in production?",
                "How do tokenization artifacts and context window boundaries affect model reasoning when processing long code snippets, and how do you mitigate context loss?",
                "How would you build an automated prompt evaluation harness (using LLM-as-a-Judge or deterministic assertions) to benchmark prompt iterations in production?",
                "How do you optimize system prompts for token efficiency without sacrificing instruction compliance in high-volume request pipelines?"
            ],
            "Hard": [
                "Why are basic input filters insufficient to block indirect prompt injection in autonomous workflows, and how do you design a dual-LLM guardrail architecture with token sandwiching?",
                "Explain how Tree-of-Thoughts (ToT) prompting combines search algorithms (BFS/DFS) over prompt decision states, and why is it effective for software engineering tasks?",
                "How would you design an automated prompt optimization framework (similar to DSPy) that iteratively tunes system prompts against a benchmark evaluation dataset?",
                "How do you implement dynamic context compression and key-value cache optimization when managing 128k+ prompt context payloads?"
            ]
        },
        "Agents": {
            "Easy": [
                "What distinguishes an Autonomous AI Agent from a simple sequential prompt template chain, and how does the tool calling mechanism execute external API calls?",
                "How does the LLM Function Calling mechanism work under the hood when an agent decides to query an external database or API tool?",
                "What is the difference between short-term (in-context) working memory and long-term persistent memory in agent design, and why is memory management crucial?",
                "How do you define clear tool JSON schemas with argument validation to prevent invalid parameter invocations by an agent?"
            ],
            "Medium": [
                "In the ReAct (Reason + Act) loop, how does an agent handle tool execution failures, API timeouts, or unexpected responses without getting stuck in infinite loops?",
                "How do you architect a single-agent state machine versus a multi-agent Supervisor pattern for complex code generation tasks, and why separate responsibilities?",
                "How do you prevent infinite delegation loops and context window overflow when orchestrating multi-agent collaboration frameworks?",
                "How do you maintain state persistence and user interrupt capability in human-in-the-loop agent workflow orchestrators?"
            ],
            "Hard": [
                "Why do multi-agent systems suffer from context degradation and cascading failures, and how would you design a supervisor runtime with dynamic tool discovery and state recovery?",
                "How do you implement model-based planning (such as MCTS or Plan-and-Solve) to improve long-horizon reasoning for autonomous AI software development agents?",
                "What strategies would you use to audit, trace, and debug non-deterministic multi-agent decision graphs in a production enterprise deployment?",
                "How do you construct a sandbox security environment to safely execute agent-generated python code or bash commands during live tasks?"
            ]
        },
        "MCP": {
            "Easy": [
                "What is the Model Context Protocol (MCP) and how does standardizing tools and resources simplify agent integrations?",
                "How do MCP servers expose endpoints for tools, prompts, and resources to connected AI clients?"
            ],
            "Medium": [
                "How do you handle authentication, session management, and rate limiting when running a remote MCP tool server in production?",
                "What mechanisms ensure protocol compatibility and schema validation between MCP clients and third-party tool servers?"
            ],
            "Hard": [
                "How would you design a high-availability MCP gateway that dynamically routes tool execution requests across a distributed pool of worker nodes?",
                "What security sandboxing and input filtering techniques are required when hosting high-privilege system execution MCP tools?"
            ]
        },
        "Deployment": {
            "Easy": [
                "What are the main deployment trade-offs between hosting open-source LLMs locally versus using managed API providers?",
                "How does vLLM or TGI accelerate LLM inference throughput compared to standard PyTorch serving?"
            ],
            "Medium": [
                "How do PagedAttention and continuous batching optimize GPU memory utilization under concurrent LLM inference workloads?",
                "How do you design autoscaling rules for GPU clusters serving LLM endpoints during unexpected traffic spikes?"
            ],
            "Hard": [
                "How would you deploy tensor-parallel multi-GPU inference pipelines for 70B+ parameter models while achieving sub-50ms time-to-first-token (TTFT)?",
                "Explain how speculatively decoding smaller draft models alongside target models reduces token latency in production serving."
            ]
        },
        "Evaluation": {
            "Easy": [
                "What is the difference between model evaluation (benchmarks like MMLU) and application evaluation (RAGAS/TruLens)?",
                "How do deterministic assertions (e.g. JSON schema, regex, keyword matching) complement LLM-as-a-Judge evaluations?"
            ],
            "Medium": [
                "How do you build a unbiased LLM-as-a-Judge evaluation framework that controls for position bias, verbosity bias, and self-enhancement bias?",
                "How do you establish ground-truth golden datasets for continuous evaluation of technical customer support bots?"
            ],
            "Hard": [
                "How would you design an online production monitoring framework to detect semantic shift, hallucination rates, and toxicity in real-time LLM outputs?",
                "How do you compute statistical confidence intervals when evaluating generative AI quality across small sample benchmark suites?"
            ]
        }
    }

    def __init__(self, prompt_path: str = "prompts/question_prompt.txt"):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if not os.path.isabs(prompt_path):
            alt_path = os.path.join(base_dir, prompt_path)
            if not os.path.exists(prompt_path) and os.path.exists(alt_path):
                prompt_path = alt_path
        self.prompt_path = prompt_path
        self.prompt_template = self._load_prompt_template()
        self.retriever = curriculum_retriever

    def _load_prompt_template(self) -> str:
        if os.path.exists(self.prompt_path):
            with open(self.prompt_path, "r", encoding="utf-8") as f:
                return f.read()
        return (
            "Generate a NEW and UNIQUE interview question on [TOPIC] ([DIFFICULTY] level) that is different from previous ones.\n"
            "Previous Questions Asked:\n[PREVIOUS_QUESTIONS]\n"
            "Respond ONLY in JSON format: {\"topic\": \"[TOPIC]\", \"difficulty\": \"[DIFFICULTY]\", \"question_text\": \"...\", \"adaptive_context\": \"...\"}"
        )

    def _is_duplicate(self, candidate: str, previous_questions: List[str]) -> bool:
        return _is_duplicate(candidate, previous_questions)

    def generate_question(
        self,
        topic: str,
        difficulty: str = "Medium",
        previous_questions: Optional[List[str]] = None,
        candidate_name: Optional[str] = None
    ) -> str:
        """
        Generates a completely unique, non-repetitive interview question on target topic:
        1. Formats prompt with previous questions list and strict non-repetition directives.
        2. Queries Gemini LLM with temperature=0.7+ and duplicate detection retry loop.
        3. Falls back to randomized selection from 10-15 question bank per topic.
        4. Verifies duplicate detection before returning question.
        """
        previous_questions = previous_questions or []
        prev_str = "\n".join([f"- {q}" for q in previous_questions]) if previous_questions else "None"

        context_data = self.retriever.retrieve_context(topic, candidate_name=candidate_name)
        curr_summary = context_data.get("context_summary", f"Curriculum Focus for {topic}")

        # Requirement 1, 2, 3, 6, 7: Pass previous questions, strict prompt, temperature 0.7+, duplicate check
        if settings.GEMINI_API_KEY:
            for attempt in range(3):
                try:
                    from google import genai
                    from google.genai import types

                    client = genai.Client(api_key=settings.GEMINI_API_KEY)

                    improved_instruction = f"Generate a NEW and UNIQUE interview question on {topic} ({difficulty} difficulty) that is different from previous ones."

                    prompt = (
                        self.prompt_template
                        .replace("[CANDIDATE_NAME]", candidate_name or "Candidate")
                        .replace("[TARGET_ROLE]", "AI Engineer")
                        .replace("[EXPERIENCE_LEVEL]", "Senior")
                        .replace("[TOPIC]", topic)
                        .replace("[DIFFICULTY]", difficulty)
                        .replace("[TURN_NUMBER]", "1")
                        .replace("[TOTAL_QUESTIONS]", "8")
                        .replace("[CURRICULUM_CONTEXT]", curr_summary)
                        .replace("[PREVIOUS_QUESTIONS]", prev_str)
                    )

                    if "Generate a NEW and UNIQUE" not in prompt:
                        prompt = f"{improved_instruction}\n\n{prompt}"

                    # Requirement 3: Add randomness - temperature = 0.7
                    try:
                        gen_config = types.GenerateContentConfig(temperature=0.7)
                        response = client.models.generate_content(
                            model=settings.MODEL_NAME,
                            contents=prompt,
                            config=gen_config
                        )
                    except Exception:
                        response = client.models.generate_content(
                            model=settings.MODEL_NAME,
                            contents=prompt,
                            config={"temperature": 0.7}
                        )

                    text = response.text.strip()
                    if text.startswith("```json"):
                        text = text[7:-3].strip()
                    elif text.startswith("```"):
                        text = text[3:-3].strip()

                    data = json.loads(text)
                    q_text = data.get("question_text")

                    # Requirement 6: Duplicate detection check before returning
                    if q_text and not self._is_duplicate(q_text, previous_questions):
                        return q_text
                    else:
                        logger.info(f"[QuestionGen] LLM attempt {attempt+1} produced duplicate or empty question. Retrying...")
                except Exception as e:
                    err_msg = str(e).lower()
                    logger.warning(f"Gemini API generation fallback (attempt {attempt+1}): {e}")
                    if any(k in err_msg for k in ["429", "resource_exhausted", "quota", "404", "not_found", "rate_limit"]):
                        logger.warning("[QuestionGen] Rate limit / quota / model error detected. Switching directly to smart fallback engine.")
                        break

        # Requirement 4: Question pool fallback with 10-15 questions per topic and random selection
        topic_bank = self.QUESTION_BANK.get(topic, {})
        level_bank = topic_bank.get(difficulty, [])

        available = [q for q in level_bank if not self._is_duplicate(q, previous_questions)]

        if not available:
            # Expand search across all difficulty levels for this topic
            all_topic_qs = []
            for d_level in ["Easy", "Medium", "Hard"]:
                all_topic_qs.extend(topic_bank.get(d_level, []))
            available = [q for q in all_topic_qs if not self._is_duplicate(q, previous_questions)]

        if not available:
            # Expand search across all topics in entire bank
            all_bank_qs = []
            for t_name, t_levels in self.QUESTION_BANK.items():
                for d_name, q_list in t_levels.items():
                    all_bank_qs.extend(q_list)
            available = [q for q in all_bank_qs if not self._is_duplicate(q, previous_questions)]

        if available:
            # Requirement 3 & 4: Select randomly from remaining non-duplicate pool
            return random.choice(available)

        # Dynamic fallback if every single bank question was already used
        nonce = str(uuid.uuid4())[:6]
        sub_focuses = [
            "production bottleneck resolution",
            "p99 latency optimization",
            "fault tolerance and failure recovery",
            "cost optimization and resource allocation",
            "observability, telemetry, and audit logging",
            "security guardrails and compliance controls"
        ]
        focus = random.choice(sub_focuses)
        return f"In a high-throughput production environment running {topic}, how would you design systems for {focus}? [Ref-{nonce}]"

    DAY_MAPPING = {
        ("RAG", 1): 7,
        ("Vector DB", 2): 8,
        ("Prompt Engineering", 3): 12,
        ("Agents", 4): 22,
        ("RAG", 5): 11,
        ("Vector DB", 6): 10,
        ("Prompt Engineering", 7): 13,
        ("Agents", 8): 23,
    }

    TOPIC_DEFAULT_DAY = {
        "RAG": 7,
        "Vector DB": 8,
        "Prompt Engineering": 12,
        "Agents": 22,
        "MCP": 23,
        "Deployment": 28,
        "Evaluation": 25
    }

    def generate_next_question(
        self,
        session: SessionState,
        preferred_topics: Optional[List[str]] = None
    ) -> QuestionDetail:
        turn_number = len(session.turns) + 1
        topic_sequence = preferred_topics if preferred_topics else settings.TOPICS

        last_turn = session.get_last_turn()
        is_struggle_turn = False
        prev_topic = None

        if last_turn:
            prev_eval = last_turn["evaluation"]
            prev_topic = last_turn["question"]["topic"]
            level = prev_eval.get("level", "medium")
            score = prev_eval.get("score", 0.5)
            is_struggle_turn = last_turn.get("is_struggle", False) or session.is_struggling or level == "weak" or score < 0.40

        # After a weak answer, ask a simpler follow-up on the SAME concept (do NOT jump topics)
        if is_struggle_turn and prev_topic and turn_number < session.total_questions:
            topic = prev_topic
        else:
            topic = session.select_next_topic(topic_sequence)

        difficulty = session.calculate_next_difficulty()
        day = self.DAY_MAPPING.get((topic, turn_number), self.TOPIC_DEFAULT_DAY.get(topic, 7 + (turn_number * 2)))
        
        # Collect all previously asked questions from session tracking
        previous_questions = session.get_asked_question_texts()

        context_info = self.retriever.retrieve_context(topic, candidate_name=session.candidate_name)

        question_text = self.generate_question(
            topic=topic,
            difficulty=difficulty,
            previous_questions=previous_questions,
            candidate_name=session.candidate_name
        )

        cand_first_name = session.candidate_name.split()[0] if session.candidate_name else "Candidate"
        adaptive_context = None

        TOPIC_TRANSITIONS = {
            "Vector DB": "Now let's move to Vector Databases.",
            "Prompt Engineering": "Great, let's explore Prompt Engineering next.",
            "Agents": "Moving naturally on to Autonomous AI Agents next.",
            "RAG": "Transitioning to Retrieval-Augmented Generation (RAG) next."
        }

        STRUGGLE_BRIDGES = [
            f"That's completely fine—this is a challenging concept. Let's try a simpler follow-up on {topic}:",
            f"No worries at all, {cand_first_name}! Let's examine a simpler foundational question for {topic}:",
            f"That's completely okay! Let's break this down together with a simpler approach to {topic}:"
        ]

        STRONG_BRIDGES = [
            f"That's a solid breakdown! Building directly on your points for Day {day} ({topic}):",
            f"Great technical depth demonstrated! Shifting gears to an advanced architecture scenario for Day {day} ({topic}):",
            f"Spot-on technical reasoning! Let me ask you a unique scenario for Day {day} ({topic}):"
        ]

        MEDIUM_BRIDGES = [
            f"Makes total sense, {cand_first_name}! Transitioning to Day {day} ({topic}), how do you evaluate...",
            f"You touched on important concepts. Clarifying Day {day} ({topic}) technical trade-offs:",
            f"Good intuition! Moving naturally to Day {day} ({topic}), let me ask how you'd architect..."
        ]

        if last_turn:
            prev_eval = last_turn["evaluation"]
            level = prev_eval.get("level", "medium")
            score = prev_eval.get("score", 0.5)

            if is_struggle_turn:
                adaptive_context = STRUGGLE_BRIDGES[(turn_number - 1) % len(STRUGGLE_BRIDGES)]
            elif level == "strong" or score >= 0.70:
                bridge_prefix = TOPIC_TRANSITIONS.get(topic, "") if prev_topic and prev_topic != topic else ""
                adaptive_context = f"{bridge_prefix} {STRONG_BRIDGES[(turn_number - 1) % len(STRONG_BRIDGES)]}".strip()
            else:
                bridge_prefix = TOPIC_TRANSITIONS.get(topic, "") if prev_topic and prev_topic != topic else ""
                adaptive_context = f"{bridge_prefix} {MEDIUM_BRIDGES[(turn_number - 1) % len(MEDIUM_BRIDGES)]}".strip()
        else:
            adaptive_context = f"Welcome! Let's start our technical discussion with Day {day} ({topic}) curriculum milestones."

        question_detail = QuestionDetail(
            question_id=str(uuid.uuid4()),
            question_number=turn_number,
            total_questions=session.total_questions,
            topic=topic,
            day=day,
            difficulty=difficulty,
            question_text=question_text,
            adaptive_context=adaptive_context
        )

        # Requirement 5: Store every asked question immediately in session state & Breeth memory
        session.set_current_question(question_detail)
        return question_detail


question_generator = QuestionGenerator()

