import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from typing import List
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Load environment variables from .env file
load_dotenv()

from config import settings
from models import (
    StartInterviewRequest,
    StartInterviewResponse,
    SubmitAnswerRequest,
    SubmitAnswerResponse,
    FeedbackResponse,
    SessionProgressSummary,
    ApiInterviewRequest,
    ApiInterviewResponse
)
from agent.interview_agent import interview_agent
from agent.curriculum_retriever import curriculum_retriever
from memory.session_memory import session_memory_manager

# Validate BREETH_API_KEY from environment
breeth_api_key = os.getenv("BREETH_API_KEY") or settings.BREETH_API_KEY

if not breeth_api_key:
    print("[WARNING] BREETH_API_KEY environment variable is missing or empty!")
    print("Please set BREETH_API_KEY in your .env file or system environment.")
else:
    masked_key = f"{breeth_api_key[:7]}...{breeth_api_key[-4:]}" if len(breeth_api_key) > 12 else "***"
    print(f"[OK] BREETH_API_KEY loaded successfully from environment: {masked_key}")

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    description="""
### AI Technical Interview Agent (FastAPI)

Modular AI Technical Interview Agent conducting multi-turn technical interviews across AI Cohort Curriculum.

#### Primary Technical Spec Endpoint:
- `POST /api/interview` - Primary interview flow (start session, answer turn, final structured feedback)

#### Auxiliary Endpoints:
- `POST /interview/start` - Initialize session and receive Question 1
- `POST /interview/answer` - Submit answer, receive evaluation & next adaptive question
- `GET /interview/feedback` - Retrieve final structured report
"""
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Static Files for Dashboard
static_dir = os.path.join(os.path.dirname(__file__), "static")
if not os.path.exists(static_dir):
    alt_static = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ABTalksHackathon", "static")
    if os.path.exists(alt_static):
        static_dir = alt_static
    elif os.path.exists(os.path.join(os.getcwd(), "ABTalksHackathon", "static")):
        static_dir = os.path.join(os.getcwd(), "ABTalksHackathon", "static")
    elif os.path.exists(os.path.join(os.getcwd(), "static")):
        static_dir = os.path.join(os.getcwd(), "static")

if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.post(
    "/api/interview",
    response_model=ApiInterviewResponse,
    status_code=status.HTTP_200_OK,
    tags=["Technical Spec"],
    summary="Primary Technical Specification Endpoint"
)
def api_interview(request: ApiInterviewRequest):
    try:
        req_dict = request.model_dump()
        return interview_agent.handle_api_interview(req_dict)
    except KeyError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e).strip("'"))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get(
    "/api/candidates",
    tags=["Candidates"],
    summary="List all candidate profiles from candidates.json"
)
def list_candidates():
    return curriculum_retriever.list_all_candidates()


@app.post(
    "/interview/start",
    response_model=StartInterviewResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Interview"],
    summary="Start a new multi-turn technical interview session"
)
def start_interview(request: StartInterviewRequest):
    return interview_agent.start_interview(
        candidate_name=request.candidate_name,
        target_role=request.target_role,
        experience_level=request.experience_level,
        preferred_topics=request.preferred_topics
    )


@app.post(
    "/interview/answer",
    response_model=SubmitAnswerResponse,
    status_code=status.HTTP_200_OK,
    tags=["Interview"],
    summary="Submit answer to current question"
)
def submit_answer(request: SubmitAnswerRequest):
    try:
        return interview_agent.process_answer(
            session_id=request.session_id,
            answer_text=request.answer
        )
    except KeyError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e).strip("'"))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@app.get(
    "/interview/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_200_OK,
    tags=["Interview"],
    summary="Retrieve structured feedback report"
)
def get_interview_feedback(session_id: str = Query(..., description="Unique session identifier")):
    try:
        return interview_agent.get_feedback(session_id=session_id)
    except KeyError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e).strip("'"))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@app.get(
    "/interview/feedback/{session_id}",
    response_model=FeedbackResponse,
    include_in_schema=False
)
def get_interview_feedback_path(session_id: str):
    return get_interview_feedback(session_id=session_id)


@app.get(
    "/interview/sessions",
    response_model=List[SessionProgressSummary],
    tags=["Developer"],
    summary="List all active interview sessions"
)
def list_sessions():
    sessions = session_memory_manager.list_sessions()
    result = []
    for s_info in sessions:
        session = session_memory_manager.get_session(s_info["session_id"])
        if session:
            result.append(
                SessionProgressSummary(
                    session_id=session.session_id,
                    candidate_name=session.candidate_name,
                    target_role=session.target_role,
                    turns_completed=len(session.turns),
                    total_questions=session.total_questions,
                    covered_topics=session.get_covered_topics(),
                    covered_days=session.get_covered_days(),
                    is_completed=session.is_completed,
                    current_topic=session.current_question.topic if session.current_question else None
                )
            )
    return result


@app.get("/", include_in_schema=False)
def serve_index():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {
        "message": "AI Technical Interview Agent API is running.",
        "docs": "/docs",
        "endpoints": {
            "spec_interview": "POST /api/interview",
            "candidates": "GET /api/candidates",
            "start": "POST /interview/start",
            "answer": "POST /interview/answer",
            "feedback": "GET /interview/feedback?session_id={session_id}"
        }
    }


@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "version": settings.VERSION,
        "topics": settings.TOPICS,
        "min_questions": settings.MIN_QUESTIONS
    }
