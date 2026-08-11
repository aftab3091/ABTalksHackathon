# AI Technical Interview Agent (FastAPI)

A production-ready, modular AI Interview Agent built using FastAPI. The agent conducts adaptive, multi-turn technical interviews for AI Engineering roles, tracks candidate conversation memory across sessions, guarantees multi-topic coverage, and generates structured evaluation reports.

---

## Key Features

- 🧠 **Multi-Turn Technical Interviewing**: Asks at least 8 technical questions dynamically tailored to candidate responses.
- 🎯 **Multi-Topic Guarantee**: Covers at least 4 core AI domain topics across the session:
  1. **RAG** (Retrieval-Augmented Generation)
  2. **Vector DB** (Vector Databases, HNSW, IVF, similarity metrics)
  3. **Prompt Engineering** (Few-shot, CoT, ToT, guardrails, JSON schemas)
  4. **Agents** (ReAct loop, function calling, planning, multi-agent frameworks)
- 📈 **Adaptive Question Generation**: Dynamically steps up difficulty to "Hard" for high-scoring answers or adapts probing follow-ups for low-scoring answers.
- 💾 **Session Memory Tracking**: Thread-safe memory manager persisting turn history, topic progression, and intermediate scores.
- 📊 **Structured Feedback Engine**: Synthesizes final percentage score, topic-by-topic ratings, key strengths, growth areas, per-question analysis, and hiring recommendations (`Strong Hire`, `Hire`, `Lean Hire`, `Needs Improvement`).
- ⚡ **Flexible LLM Provider Interface**: Native support for **Gemini 2.5 API** (via `google-genai`) with an automatic offline **Smart Fallback Engine** for running tests and demonstrations out-of-the-box.
- 🎨 **Modern Interactive Web UI**: Includes a responsive web interface for taking interviews and inspecting real-time evaluations.

---

## API Specifications

### 1. `POST /interview/start`
Initializes a new interview session and returns Question 1.

**Request Body**:
```json
{
  "candidate_name": "Jane Doe",
  "target_role": "Senior AI Systems Engineer",
  "experience_level": "Senior"
}
```

**Response (201 Created)**:
```json
{
  "session_id": "c9b4f2e1-87a3-4f2b-9e12-876543210abc",
  "candidate_name": "Jane Doe",
  "target_role": "Senior AI Systems Engineer",
  "message": "Welcome Jane Doe! Your technical interview for Senior AI Systems Engineer has begun. Total questions: 8.",
  "current_question": {
    "question_id": "a1b2c3d4-...",
    "question_number": 1,
    "total_questions": 8,
    "topic": "RAG",
    "difficulty": "Medium",
    "question_text": "How would you address the 'Lost in the Middle' phenomenon when passing retrieved contexts into a Large Language Model?"
  }
}
```

---

### 2. `POST /interview/answer`
Submits candidate answer, evaluates response technical accuracy, updates session memory tracker, and returns the next question or completion signal.

**Request Body**:
```json
{
  "session_id": "c9b4f2e1-87a3-4f2b-9e12-876543210abc",
  "answer": "To fix 'Lost in the Middle', we use re-ranking algorithms (e.g. Cohere Rerank) to place the most relevant chunks at the extreme top and bottom of the context window..."
}
```

**Response (200 OK)**:
```json
{
  "session_id": "c9b4f2e1-87a3-4f2b-9e12-876543210abc",
  "question_number": 1,
  "total_questions": 8,
  "is_complete": false,
  "evaluation": {
    "score": 8.5,
    "technical_accuracy": "High",
    "strengths": [
      "Demonstrated clear technical understanding of RAG concepts",
      "Effectively referenced key mechanisms (rerank, context)"
    ],
    "missing_concepts": [],
    "feedback": "Excellent answer! You demonstrated solid depth on RAG concepts.",
    "suggested_follow_up": "Consider how this scales under enterprise production workloads."
  },
  "next_question": {
    "question_id": "e5f6g7h8-...",
    "question_number": 2,
    "total_questions": 8,
    "topic": "Vector DB",
    "difficulty": "Hard",
    "question_text": "Compare HNSW graphs with IVF indexing in terms of build speed, recall, and search latency under high-dimensional vector search."
  }
}
```

---

### 3. `GET /interview/feedback`
Retrieves the comprehensive structured feedback report for a completed session.

**Query Parameter**: `session_id={session_id}`

**Response (200 OK)**:
```json
{
  "session_id": "c9b4f2e1-87a3-4f2b-9e12-876543210abc",
  "candidate_name": "Jane Doe",
  "target_role": "Senior AI Systems Engineer",
  "experience_level": "Senior",
  "total_questions_answered": 8,
  "overall_score": 88.5,
  "recommendation": "Strong Hire",
  "topic_feedback": [
    {
      "topic": "RAG",
      "score": 90.0,
      "rating": "Expert",
      "key_strengths": ["Strong mastery of RAG design patterns"],
      "growth_areas": ["Explore multi-modal RAG extensions"],
      "summary": "Demonstrated high expertise in RAG concepts."
    },
    {
      "topic": "Vector DB",
      "score": 85.0,
      "rating": "Expert",
      "key_strengths": ["Solid practical understanding of Vector DB indexing"],
      "growth_areas": ["Deepen knowledge on binary quantization"],
      "summary": "Demonstrated high expertise in Vector DB concepts."
    }
  ],
  "overall_strengths": [
    "Technical depth in RAG",
    "Technical depth in Vector DB",
    "Clear communication style"
  ],
  "areas_for_improvement": [
    "Continue expanding multi-modal AI architectural knowledge"
  ],
  "question_history": [ ... ]
}
```

---

## Installation & Setup

### 1. Prerequisites
- Python 3.10+ installed

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Environment Configuration (Optional Gemini API Key)
Create a `.env` file in the project root if you wish to use live Gemini LLM APIs:
```env
GEMINI_API_KEY=your_gemini_api_key_here
MODEL_NAME=gemini-2.5-flash
MIN_QUESTIONS=8
```
*(Note: If `GEMINI_API_KEY` is omitted, the application automatically runs using its built-in Smart Fallback Engine).*

---

## Running the Server & Web Dashboard

Start the server using `uvicorn`:
```bash
python -m uvicorn app.main:app --reload
```

- **Interactive Web Interface**: Open `http://127.0.0.1:8000/` in your browser.
- **Swagger Interactive API Documentation**: Open `http://127.0.0.1:8000/docs`.

---

## Running Automated Tests

Run the full pytest suite:
```bash
python -m pytest -v
```

---

## Project Structure

```text
ABTalksHackathon/
├── app/
│   ├── __init__.py
│   ├── config.py              # Configuration & settings management
│   ├── main.py                # FastAPI entry point & CORS middleware
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py         # Pydantic models for requests/responses
│   ├── core/
│   │   ├── __init__.py
│   │   ├── llm_provider.py    # LLM Service interface, Gemini & Smart Fallback
│   │   ├── memory_tracker.py  # Session memory & topic progression tracking
│   │   ├── question_generator.py # Adaptive question generator
│   │   ├── answer_evaluator.py   # Answer technical evaluator engine
│   │   └── feedback_generator.py # Final feedback & report synthesizer
│   ├── routers/
│   │   ├── __init__.py
│   │   └── interview.py       # FastAPI routes (/interview/start, answer, feedback)
│   └── static/
│       └── index.html         # Interactive web user interface
├── tests/
│   ├── __init__.py
│   └── test_interview.py      # Automated pytest test suite
├── requirements.txt
└── README.md
```
