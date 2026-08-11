from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class TopicEnum(str, Enum):
    RAG = "RAG"
    VECTOR_DB = "Vector DB"
    PROMPT_ENGINEERING = "Prompt Engineering"
    AGENTS = "Agents"
    MCP = "MCP"
    DEPLOYMENT = "Deployment"
    EVALUATION = "Evaluation"


class DifficultyEnum(str, Enum):
    EASY = "Easy"
    MEDIUM = "Medium"
    HARD = "Hard"


class EvaluationLevelEnum(str, Enum):
    WEAK = "weak"
    MEDIUM = "medium"
    STRONG = "strong"


class HiringRecommendation(str, Enum):
    STRONG_HIRE = "Strong Hire"
    HIRE = "Hire"
    LEAN_HIRE = "Lean Hire"
    NEEDS_IMPROVEMENT = "Needs Improvement"


class StartInterviewRequest(BaseModel):
    candidate_name: str = Field(default="Candidate", description="Name of the candidate")
    target_role: str = Field(default="AI Engineer", description="Target role applying for")
    experience_level: str = Field(default="Mid-Level", description="Experience level (Junior, Mid-Level, Senior, Lead)")
    preferred_topics: Optional[List[str]] = Field(
        default=None, description="Optional custom order of topics. Defaults to standard topics."
    )


class QuestionDetail(BaseModel):
    question_id: str
    question_number: int
    total_questions: int
    topic: str
    day: int = Field(default=7, description="Curriculum day (1-31)")
    difficulty: str
    question_text: str
    adaptive_context: Optional[str] = None


class StartInterviewResponse(BaseModel):
    session_id: str
    candidate_name: str
    target_role: str
    message: str
    current_question: QuestionDetail


class SubmitAnswerRequest(BaseModel):
    session_id: str = Field(..., description="Unique interview session identifier")
    answer: str = Field(..., min_length=1, description="Candidate's text response to the question")


class AnswerEvaluation(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0, description="Strict evaluation score between 0.0 and 1.0")
    level: str = Field(..., description="Evaluation level: 'weak', 'medium', or 'strong'")
    reason: str = Field(..., description="Short explanation covering correctness, depth, and clarity")
    explanation: Optional[str] = Field(default=None, description="Concise mentorship explanation of candidate's answer")
    teaching_hint: Optional[str] = Field(default=None, description="Short concept teaching hint explaining the core mechanism")
    technical_accuracy: Optional[str] = "Moderate"
    strengths: List[str] = Field(default_factory=list)
    missing_concepts: List[str] = Field(default_factory=list)
    feedback: Optional[str] = None
    suggested_follow_up: Optional[str] = None


class SubmitAnswerResponse(BaseModel):
    session_id: str
    question_number: int
    total_questions: int
    is_complete: bool
    evaluation: AnswerEvaluation
    next_question: Optional[QuestionDetail] = None
    summary_message: Optional[str] = None


class TopicFeedback(BaseModel):
    topic: str
    score: float = Field(..., ge=0.0, le=100.0, description="Topic percentage score")
    rating: str = Field(..., description="Expert, Proficient, Developing, or Basic")
    key_strengths: List[str]
    growth_areas: List[str]
    summary: str


class QuestionFeedbackDetail(BaseModel):
    question_number: int
    topic: str
    day: int = Field(default=7, description="Curriculum day (1-31)")
    difficulty: str
    question_text: str
    candidate_answer: str
    score: float
    evaluation_summary: str
    ideal_answer_highlights: List[str]


class FeedbackResponse(BaseModel):
    session_id: str
    candidate_name: str
    target_role: str
    experience_level: str
    total_questions_answered: int
    overall_score: float = Field(..., ge=0.0, le=100.0, description="Overall percentage score 0-100")
    strengths: List[str] = Field(default_factory=list, description="Candidate key strengths")
    weaknesses: List[str] = Field(default_factory=list, description="Candidate weak areas")
    recommendations: List[str] = Field(default_factory=list, description="Actionable recommendations")
    recommendation: str = Field(default="Hire", description="Hiring recommendation")
    topic_feedback: List[TopicFeedback] = Field(default_factory=list)
    overall_strengths: Optional[List[str]] = None
    areas_for_improvement: Optional[List[str]] = None
    question_history: List[QuestionFeedbackDetail] = Field(default_factory=list)
    generated_at: str


class ApiFeedbackSpec(BaseModel):
    summary: str
    strengths: List[str]
    gaps: List[str]
    next: List[str]


class ApiInterviewRequest(BaseModel):
    sessionId: str = Field(..., description="Interview session ID")
    candidate: Optional[Any] = Field(default=None, description="Candidate profile object or identifier when starting session")
    message: Optional[str] = Field(default=None, description="Candidate response message during turn")


class ApiInterviewResponse(BaseModel):
    reply: str
    done: bool
    feedback: Optional[ApiFeedbackSpec] = None


class SessionProgressSummary(BaseModel):
    session_id: str
    candidate_name: str
    target_role: str
    turns_completed: int
    total_questions: int
    covered_topics: List[str]
    covered_days: List[int] = Field(default_factory=list)
    is_completed: bool
    current_topic: Optional[str] = None
