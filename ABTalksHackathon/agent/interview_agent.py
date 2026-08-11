import logging
from typing import Optional, List
from config import settings

from models import (
    StartInterviewResponse,
    SubmitAnswerResponse,
    FeedbackResponse,
    QuestionDetail
)
from memory.session_memory import session_memory_manager, SessionState
from agent.question_generator import question_generator
from agent.evaluator import evaluator
from agent.feedback import feedback_synthesizer

logger = logging.getLogger("interview_agent")


class InterviewAgent:
    """
    Central AI Interview Agent orchestrator integrating memory tracking,
    question generation, answer evaluation, and feedback report synthesis.
    """

    def __init__(self):
        self.memory_manager = session_memory_manager
        self.question_gen = question_generator
        self.evaluator = evaluator
        self.feedback_syn = feedback_synthesizer

    def start_interview(
        self,
        candidate_name: str,
        target_role: str,
        experience_level: str,
        preferred_topics: Optional[List[str]] = None
    ) -> StartInterviewResponse:
        from memory.breeth_memory import breeth_memory

        cand_profile = self.memory_manager.get_session(candidate_name)
        session = self.memory_manager.create_session(
            candidate_name=candidate_name,
            target_role=target_role,
            experience_level=experience_level
        )

        # Smart Feature - Check Breeth memory for past candidate sessions & weak topics
        past_sessions = breeth_memory.get_past_candidate_sessions(candidate_name)
        weak_topic = breeth_memory.get_candidate_weak_topic(candidate_name) if past_sessions else None
        
        # Check candidate journey profile if past Breeth session not found
        if not weak_topic and session.candidate_profile:
            missions = session.candidate_profile.get("missions", [])
            for m in missions:
                if m.get("skipped") or m.get("attempts", 0) >= 3:
                    m_title = m.get("title", "").lower()
                    if "vector" in m_title:
                        weak_topic = "Vector DB"
                    elif "rag" in m_title or "embedding" in m_title or "retrieval" in m_title:
                        weak_topic = "RAG"
                    elif "prompt" in m_title:
                        weak_topic = "Prompt Engineering"
                    elif "agent" in m_title or "mcp" in m_title:
                        weak_topic = "Agents"
                    if weak_topic:
                        break

        topic_order = preferred_topics or settings.TOPICS.copy()
        welcome_msg = f"Welcome {session.candidate_name}! Your technical interview for {session.target_role} has begun."

        if weak_topic and weak_topic in topic_order:
            topic_order.remove(weak_topic)
            topic_order.insert(0, weak_topic)
            welcome_msg = f"Welcome back! Last time your weakest area was {weak_topic}. Let's improve it today."

        first_question = self.question_gen.generate_next_question(
            session=session,
            preferred_topics=topic_order
        )

        if weak_topic:
            first_question.adaptive_context = f"Welcome back! Last time your weakest area was {weak_topic}. Let's improve it today. Starting with Day {first_question.day} ({first_question.topic}):"

        return StartInterviewResponse(
            session_id=session.session_id,
            candidate_name=session.candidate_name,
            target_role=session.target_role,
            message=welcome_msg,
            current_question=first_question
        )

    def process_answer(self, session_id: str, answer_text: str) -> SubmitAnswerResponse:
        session = self.memory_manager.get_session(session_id)
        if not session:
            raise KeyError(f"Interview session '{session_id}' not found.")

        if session.is_completed:
            raise ValueError(f"Interview session '{session_id}' has already been completed.")

        if not session.current_question:
            raise ValueError("No active question found for this session.")

        current_q = session.current_question
        turn_number = len(session.turns) + 1
        previous_answers = [t.get("candidate_answer") for t in session.turns if isinstance(t, dict) and t.get("candidate_answer")]

        # 1. Evaluate answer
        evaluation = self.evaluator.evaluate(
            question=current_q,
            candidate_answer=answer_text,
            turn_number=turn_number,
            previous_answers=previous_answers
        )

        # 2. Update memory state (synced with Breeth)
        session.add_turn(
            question=current_q,
            candidate_answer=answer_text,
            evaluation=evaluation
        )

        turns_completed = len(session.turns)
        is_complete = turns_completed >= session.total_questions

        if is_complete:
            feedback_report = self.feedback_syn.generate(session)
            session.current_question = None

            return SubmitAnswerResponse(
                session_id=session.session_id,
                question_number=turns_completed,
                total_questions=session.total_questions,
                is_complete=True,
                evaluation=evaluation,
                next_question=None,
                summary_message=f"Interview completed! All {session.total_questions} questions answered. Final Score: {feedback_report.overall_score}% ({feedback_report.recommendation})."
            )

        # Generate next adaptive question
        next_question = self.question_gen.generate_next_question(session=session)

        return SubmitAnswerResponse(
            session_id=session.session_id,
            question_number=turns_completed,
            total_questions=session.total_questions,
            is_complete=False,
            evaluation=evaluation,
            next_question=next_question,
            summary_message=f"Question {turns_completed}/{session.total_questions} answered. Next question prepared."
        )

    def get_feedback(self, session_id: str) -> FeedbackResponse:
        from memory.breeth_memory import breeth_memory

        session = self.memory_manager.get_session(session_id)

        # If session is in Breeth memory, ensure full continuity
        breeth_records = breeth_memory.get_interview(session_id)
        if breeth_records:
            logger.info(f"[InterviewAgent] Retrieved {len(breeth_records)} history records from Breeth memory for session {session_id}.")

        if not session:
            raise KeyError(f"Interview session '{session_id}' not found.")

        if not session.is_completed:
            if len(session.turns) < session.total_questions:
                raise ValueError(
                    f"Interview session '{session_id}' is still in progress ({len(session.turns)}/{session.total_questions} answered). Please complete all questions first."
                )
            return self.feedback_syn.generate(session)

        if session.final_feedback:
            return FeedbackResponse(**session.final_feedback)

        return self.feedback_syn.generate(session)

    def handle_api_interview(self, request_data: dict) -> dict:
        """
        Primary handler for POST /api/interview technical spec requirement.
        Integrates Breeth persistent memory and cross-session candidate personalization.
        """
        from models import ApiInterviewResponse
        from agent.curriculum_retriever import curriculum_retriever
        from memory.breeth_memory import breeth_memory

        session_id = request_data.get("sessionId") or request_data.get("session_id")
        if not session_id:
            import uuid
            session_id = str(uuid.uuid4())

        candidate_obj = request_data.get("candidate")
        message = request_data.get("message")

        session = self.memory_manager.get_session(session_id)

        # 1. Initialize session if not exists or if candidate payload is provided explicitly without message
        if not session or (candidate_obj and not message):
            candidate_name = "Candidate"
            target_role = "AI Systems Engineer"
            experience_level = "Mid-Level"
            cand_profile = None

            if candidate_obj:
                if isinstance(candidate_obj, dict):
                    member = candidate_obj.get("member", {})
                    candidate_name = member.get("name") or candidate_obj.get("name") or candidate_name
                    target_role = member.get("jobRole") or candidate_obj.get("jobRole") or target_role
                    exp_yrs = member.get("yearsExperience") or candidate_obj.get("yearsExperience")
                    experience_level = f"{exp_yrs} years exp" if exp_yrs else experience_level
                    cand_profile = candidate_obj
                elif isinstance(candidate_obj, str):
                    cand_profile = curriculum_retriever.get_candidate_profile(candidate_obj)
                    if cand_profile:
                        m = cand_profile.get("member", {})
                        candidate_name = m.get("name", candidate_name)
                        target_role = m.get("jobRole", target_role)

            session = self.memory_manager.create_session(
                candidate_name=candidate_name,
                target_role=target_role,
                experience_level=experience_level,
                session_id=session_id,
                candidate_profile=cand_profile
            )

            # Step 6: Retrieve past weak topic from Breeth memory or candidate journey
            past_sessions = breeth_memory.get_past_candidate_sessions(candidate_name)
            weak_topic = breeth_memory.get_candidate_weak_topic(candidate_name) if past_sessions else None

            if not weak_topic and cand_profile:
                missions = cand_profile.get("missions", [])
                for m in missions:
                    if m.get("skipped") or m.get("attempts", 0) >= 3:
                        m_title = m.get("title", "").lower()
                        if "vector" in m_title:
                            weak_topic = "Vector DB"
                        elif "rag" in m_title or "embedding" in m_title or "retrieval" in m_title:
                            weak_topic = "RAG"
                        elif "prompt" in m_title:
                            weak_topic = "Prompt Engineering"
                        elif "agent" in m_title or "mcp" in m_title:
                            weak_topic = "Agents"
                        if weak_topic:
                            break

            topic_order = settings.TOPICS.copy()
            revisit_prefix = ""

            if weak_topic and weak_topic in topic_order:
                topic_order.remove(weak_topic)
                topic_order.insert(0, weak_topic)
                revisit_prefix = f"Welcome back! Last time you struggled with {weak_topic}, let's revisit it."

            first_q = self.question_gen.generate_next_question(session=session, preferred_topics=topic_order)
            greeting = f"Welcome {session.candidate_name}. Let's begin your technical interview for {session.target_role}."
            
            if revisit_prefix:
                greeting = f"Welcome back {session.candidate_name}! Last time you struggled with {weak_topic}, let's revisit it."
                first_q.adaptive_context = f"Welcome back! Last time you struggled with {weak_topic}, let's revisit it. Starting with Day {first_q.day} ({first_q.topic}):"

            reply_text = f"{greeting}\n\n[Question 1/8 - Day {first_q.day} ({first_q.topic})]: {first_q.adaptive_context}\n{first_q.question_text}"

            return {
                "reply": reply_text,
                "done": False
            }

        # 2. Process conversation turn if message provided
        if not message:
            if session.current_question:
                q = session.current_question
                return {
                    "reply": f"[Question {len(session.turns)+1}/8 - Day {q.day} ({q.topic})]: {q.adaptive_context}\n{q.question_text}",
                    "done": False
                }
            raise ValueError("Parameter 'message' is required for conversation turns.")

        # Process candidate answer
        res = self.process_answer(session_id=session_id, answer_text=message)

        if res.is_complete:
            spec_feedback = self.feedback_syn.generate_spec_feedback(session)
            return {
                "reply": f"Interview completed. Thank you {session.candidate_name} for your time and technical responses! Your overall evaluation score is {session.final_feedback.get('overall_score', 80)}%.",
                "done": True,
                "feedback": spec_feedback.model_dump()
            }

        next_q = res.next_question
        eval_fb = res.evaluation.feedback or res.evaluation.reason
        turn_num = res.question_number + 1

        reply_text = (
            f"Thank you. {eval_fb}\n\n"
            f"[Question {turn_num}/8 - Day {next_q.day} ({next_q.topic})]: {next_q.adaptive_context}\n"
            f"{next_q.question_text}"
        )

        return {
            "reply": reply_text,
            "done": False
        }


interview_agent = InterviewAgent()
