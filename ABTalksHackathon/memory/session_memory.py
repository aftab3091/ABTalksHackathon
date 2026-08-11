import time
import uuid
import threading
from typing import Dict, Any, List, Optional
from config import settings
from models import QuestionDetail, AnswerEvaluation


class SessionState:
    """
    Thread-safe state container tracking:
    - questions_asked: list of technical questions asked
    - user_answers: list of candidate answers submitted
    - topics_covered: list of unique AI topics covered (RAG, Vector DB, Prompt Engineering, Agents)
    - strong_areas: list of topic/concept areas where candidate scored strong
    - weak_areas: list of topic/concept areas where candidate scored weak
    """

    MAX_CONSECUTIVE_PER_TOPIC = 2
    MAX_QUESTIONS_PER_TOPIC = 3

    STRUGGLE_PATTERNS = [
        "i don't know", "don't know", "dont know", "not sure", "idk", "no idea",
        "skip", "pass", "haven't used", "never heard", "dunno", "no clue",
        "can't remember", "not familiar", "no experience", "unsure"
    ]

    def __init__(self, session_id: str, candidate_name: str, target_role: str, experience_level: str, candidate_profile: Optional[Dict[str, Any]] = None):
        self.session_id = session_id
        self.candidate_name = candidate_name
        self.target_role = target_role
        self.experience_level = experience_level
        self.candidate_profile = candidate_profile or {}
        self.total_questions = settings.MIN_QUESTIONS  # Minimum 8
        self.turns: List[Dict[str, Any]] = []
        self.current_question: Optional[QuestionDetail] = None
        self.asked_question_records: List[Dict[str, Any]] = []
        self.is_completed: bool = False
        self.final_feedback: Optional[Dict[str, Any]] = None
        self.consecutive_struggles: int = 0
        self.created_at = time.time()
        self.updated_at = time.time()
        self._lock = threading.RLock()

    def set_current_question(self, question: QuestionDetail):
        """
        Stores asked question immediately into session memory and Breeth memory
        to guarantee instant tracking and prevent duplicate question generation.
        """
        from memory.breeth_memory import breeth_memory
        with self._lock:
            self.current_question = question
            q_dump = question.model_dump()

            # Prevent duplicate record entries in internal list
            if not any(r.get("question_id") == question.question_id for r in self.asked_question_records):
                self.asked_question_records.append(q_dump)

            # Save immediately to Breeth persistent memory store (group_id = session_id)
            breeth_memory.save_interview(self.session_id, {
                "event": "question_asked",
                "question": q_dump,
                "timestamp": time.time()
            })

    def get_asked_question_texts(self) -> List[str]:
        """Returns list of all question texts asked in this session so far."""
        with self._lock:
            texts = []
            for r in self.asked_question_records:
                qt = r.get("question_text")
                if qt and qt not in texts:
                    texts.append(qt)
            for turn in self.turns:
                qt = turn.get("question", {}).get("question_text")
                if qt and qt not in texts:
                    texts.append(qt)
            if self.current_question and self.current_question.question_text not in texts:
                texts.append(self.current_question.question_text)
            return texts

    def add_turn(self, question: QuestionDetail, candidate_answer: str, evaluation: AnswerEvaluation):
        from memory.breeth_memory import breeth_memory
        with self._lock:
            ans_clean = candidate_answer.lower().strip()
            words = ans_clean.split()
            is_struggle_ans = any(pat in ans_clean for pat in self.STRUGGLE_PATTERNS) or len(words) < 5 or evaluation.level == "weak"
            
            if is_struggle_ans:
                self.consecutive_struggles += 1
            else:
                self.consecutive_struggles = 0

            turn_record = {
                "turn_number": len(self.turns) + 1,
                "question": question.model_dump(),
                "candidate_answer": candidate_answer,
                "evaluation": evaluation.model_dump(),
                "is_struggle": is_struggle_ans,
                "timestamp": time.time()
            }
            self.turns.append(turn_record)
            self.updated_at = time.time()

            # Save interaction turn to Breeth memory layer (group_id = session_id)
            breeth_memory.save_interview(self.session_id, turn_record)

    @property
    def is_struggling(self) -> bool:
        with self._lock:
            return self.consecutive_struggles > 0

    @property
    def questions_asked(self) -> List[Dict[str, Any]]:
        with self._lock:
            if self.asked_question_records:
                return self.asked_question_records
            return [turn["question"] for turn in self.turns if "question" in turn]

    @property
    def user_answers(self) -> List[str]:
        with self._lock:
            return [turn["candidate_answer"] for turn in self.turns if "candidate_answer" in turn]

    @property
    def topics_covered(self) -> List[str]:
        with self._lock:
            topics = [r.get("topic") for r in self.asked_question_records if r.get("topic")]
            for turn in self.turns:
                t = turn.get("question", {}).get("topic")
                if t and t not in topics:
                    topics.append(t)
            return list(set(topics))

    @property
    def days_covered(self) -> List[int]:
        with self._lock:
            days = []
            for r in self.asked_question_records:
                d = r.get("day")
                if d and d not in days:
                    days.append(d)
            for turn in self.turns:
                q = turn.get("question", {})
                d = q.get("day")
                if d and d not in days:
                    days.append(d)
            return sorted(days)

    @property
    def strong_areas(self) -> List[str]:
        with self._lock:
            strongs = []
            for turn in self.turns:
                ev = turn.get("evaluation", {})
                topic = turn.get("question", {}).get("topic")
                if (ev.get("level") == "strong" or ev.get("score", 0.0) >= 0.75) and topic:
                    if topic not in strongs:
                        strongs.append(topic)
            return strongs

    @property
    def weak_areas(self) -> List[str]:
        with self._lock:
            weaks = []
            for turn in self.turns:
                ev = turn.get("evaluation", {})
                topic = turn.get("question", {}).get("topic")
                if (ev.get("level") == "weak" or ev.get("score", 1.0) < 0.50) and topic:
                    if topic not in weaks:
                        weaks.append(topic)
            return weaks

    def get_covered_topics(self) -> List[str]:
        return self.topics_covered

    def get_covered_days(self) -> List[int]:
        return self.days_covered

    def get_last_turn(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self.turns[-1] if self.turns else None

    def calculate_next_difficulty(self) -> str:
        with self._lock:
            if not self.turns:
                return "Medium"

            if self.is_struggling:
                return "Easy"

            last_turn = self.turns[-1]
            last_eval = last_turn.get("evaluation", {})
            last_level = last_eval.get("level")
            last_score = last_eval.get("score", 0.5)

            if last_level == "weak" or last_score < 0.50:
                return "Easy"
            elif last_level == "strong" or last_score >= 0.75:
                return "Hard"
            else:
                return "Medium"

    def select_next_topic(self, topic_sequence: List[str]) -> str:
        """
        Topic Management Logic:
        1. Guarantee covering at least 4 unique topics across 8 turns.
        2. Avoid asking all questions from one topic (max 2 consecutive, max 3 total per topic).
        3. Prioritize weak areas and candidate topic preferences.
        """
        with self._lock:
            covered = [turn["question"]["topic"] for turn in self.turns]
            counts = {t: covered.count(t) for t in topic_sequence}

            last_topic = self.turns[-1]["question"]["topic"] if self.turns else None
            recent_topics = [turn["question"]["topic"] for turn in self.turns[-self.MAX_CONSECUTIVE_PER_TOPIC:] if "question" in turn]
            consecutive_count = recent_topics.count(last_topic) if last_topic else 0

            if self.turns:
                last_eval = self.turns[-1].get("evaluation", {})
                last_level = last_eval.get("level")
                last_score = last_eval.get("score", 0.5)
                if (last_level == "weak" or last_score < 0.50) and last_topic:
                    if consecutive_count < self.MAX_CONSECUTIVE_PER_TOPIC and counts.get(last_topic, 0) < self.MAX_QUESTIONS_PER_TOPIC:
                        return last_topic

            uncovered = [t for t in topic_sequence if t not in covered]
            if uncovered:
                weak_uncovered = [t for t in uncovered if t in self.weak_areas]
                if weak_uncovered:
                    return weak_uncovered[0]
                return uncovered[0]

            weak_candidates = [t for t in self.weak_areas if t in topic_sequence and counts.get(t, 0) < self.MAX_QUESTIONS_PER_TOPIC]
            if weak_candidates and (not last_topic or weak_candidates[0] != last_topic or consecutive_count < self.MAX_CONSECUTIVE_PER_TOPIC):
                sorted_weak = sorted(weak_candidates, key=lambda t: counts.get(t, 0))
                return sorted_weak[0]

            available_topics = [t for t in topic_sequence if counts.get(t, 0) < self.MAX_QUESTIONS_PER_TOPIC]
            if not available_topics:
                available_topics = topic_sequence

            if last_topic and consecutive_count >= self.MAX_CONSECUTIVE_PER_TOPIC:
                filtered = [t for t in available_topics if t != last_topic]
                if filtered:
                    available_topics = filtered

            sorted_available = sorted(available_topics, key=lambda t: counts.get(t, 0))
            return sorted_available[0]

    def to_memory_summary(self) -> Dict[str, Any]:
        """Returns structured memory state dictionary."""
        return {
            "session_id": self.session_id,
            "candidate_name": self.candidate_name,
            "target_role": self.target_role,
            "experience_level": self.experience_level,
            "questions_asked_count": len(self.questions_asked),
            "questions_asked": self.questions_asked,
            "user_answers": self.user_answers,
            "topics_covered": self.topics_covered,
            "days_covered": self.days_covered,
            "unique_topics_count": len(self.topics_covered),
            "unique_days_count": len(self.days_covered),
            "strong_areas": self.strong_areas,
            "weak_areas": self.weak_areas,
            "is_completed": self.is_completed
        }


class SessionMemoryManager:
    """Singleton memory tracking component managing active sessions in a thread-safe dictionary."""

    def __init__(self):
        self._sessions: Dict[str, SessionState] = {}
        self._lock = threading.RLock()

    def create_session(
        self, candidate_name: str, target_role: str, experience_level: str, session_id: Optional[str] = None, candidate_profile: Optional[Dict[str, Any]] = None
    ) -> SessionState:
        from memory.breeth_memory import breeth_memory
        if not session_id:
            session_id = str(uuid.uuid4())
        
        session = SessionState(
            session_id=session_id,
            candidate_name=candidate_name,
            target_role=target_role,
            experience_level=experience_level,
            candidate_profile=candidate_profile
        )
        with self._lock:
            self._sessions[session_id] = session

        # Save initial session record into Breeth (group_id = session_id)
        breeth_memory.save_interview(session_id, {
            "event": "session_start",
            "session_id": session_id,
            "candidate_name": candidate_name,
            "target_role": target_role,
            "experience_level": experience_level,
            "created_at": session.created_at
        })

        return session

    def get_session(self, session_id: str) -> Optional[SessionState]:
        with self._lock:
            return self._sessions.get(session_id)

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [s.to_memory_summary() for s in self._sessions.values()]


session_memory_manager = SessionMemoryManager()
