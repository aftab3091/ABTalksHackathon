import os
import json
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger("curriculum_retriever")


class CurriculumRetriever:
    """
    Lightweight, O(1) retrieval module using curriculum.json and candidates.json
    to retrieve curriculum objectives, tools, and candidate mission history.
    """

    TOPIC_MODULE_MAPPING = {
        "RAG": [3, 5],                 # Module 3 (Embeddings & Vector Search), Module 5 (Chatbot Application)
        "Vector DB": [3],              # Module 3 (Embeddings & Vector Search)
        "Prompt Engineering": [4],     # Module 4 (LLM Core, Prompting & Fine-Tuning)
        "Agents": [6, 7]               # Module 6 (Agentic AI & MCP), Module 7 (Security & Deployment)
    }

    TOPIC_DAY_KEYWORDS = {
        "RAG": ["retrieval", "embeddings", "matching", "rag", "chunks", "context"],
        "Vector DB": ["vector", "embeddings", "hnsw", "database", "index"],
        "Prompt Engineering": ["prompt", "function calling", "structured", "cot", "few-shot", "system"],
        "Agents": ["agent", "multi-agent", "orchestration", "mcp", "react", "tool"]
    }

    def __init__(
        self,
        curriculum_path: str = "data/curriculum.json",
        candidates_path: str = "data/candidates.json"
    ):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if not os.path.isabs(curriculum_path):
            alt_path = os.path.join(base_dir, curriculum_path)
            if not os.path.exists(curriculum_path) and os.path.exists(alt_path):
                curriculum_path = alt_path
        if not os.path.isabs(candidates_path):
            alt_path = os.path.join(base_dir, candidates_path)
            if not os.path.exists(candidates_path) and os.path.exists(alt_path):
                candidates_path = alt_path

        self.curriculum_path = curriculum_path
        self.candidates_path = candidates_path
        self.curriculum_data: Dict[str, Any] = {}
        self.candidates_data: Dict[str, Any] = {}
        self._load_knowledge_bases()

    def _load_knowledge_bases(self):
        """Loads JSON files into memory indexes."""
        if os.path.exists(self.curriculum_path):
            try:
                with open(self.curriculum_path, "r", encoding="utf-8") as f:
                    self.curriculum_data = json.load(f)
            except Exception as e:
                logger.warning(f"Could not load curriculum.json: {e}")

        if os.path.exists(self.candidates_path):
            try:
                with open(self.candidates_path, "r", encoding="utf-8") as f:
                    self.candidates_data = json.load(f)
            except Exception as e:
                logger.warning(f"Could not load candidates.json: {e}")

    def get_candidate_profile(self, candidate_identifier: Any) -> Optional[Dict[str, Any]]:
        """Retrieves candidate learning journey record from candidates.json by name, ID, or dictionary."""
        if isinstance(candidate_identifier, dict):
            return candidate_identifier

        if not self.candidates_data or "candidates" not in self.candidates_data:
            return None
        
        if not isinstance(candidate_identifier, str):
            return None

        clean_id = candidate_identifier.lower().strip()
        for cand in self.candidates_data["candidates"]:
            cand_member = cand.get("member", {})
            cand_id = str(cand_member.get("id", "")).lower().strip()
            cand_name = str(cand_member.get("name", "")).lower().strip()
            
            if clean_id == cand_id or clean_id in cand_name or cand_name in clean_id:
                return cand
        return None

    def list_all_candidates(self) -> List[Dict[str, Any]]:
        """Returns simplified list of all available candidate profiles for UI selection."""
        if not self.candidates_data or "candidates" not in self.candidates_data:
            return []
        
        result = []
        for cand in self.candidates_data["candidates"]:
            m = cand.get("member", {})
            result.append({
                "id": m.get("id"),
                "name": m.get("name"),
                "jobRole": m.get("jobRole"),
                "yearsExperience": m.get("yearsExperience"),
                "education": m.get("education"),
                "status": m.get("status")
            })
        return result

    def retrieve_context(self, topic: str, candidate_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Retrieves relevant curriculum objectives, tools, and candidate mission status for a topic.
        """
        # 1. Filter relevant days from curriculum
        days_info = self.curriculum_data.get("days", [])
        keywords = self.TOPIC_DAY_KEYWORDS.get(topic, [topic.lower()])
        
        matched_days = []
        tools_set = set()
        objectives_list = []

        for d in days_info:
            d_title = d.get("title", "").lower()
            d_tools = d.get("tools", [])
            d_objs = d.get("objectives", [])
            
            if any(kw in d_title for kw in keywords):
                matched_days.append({
                    "day": d.get("day"),
                    "title": d.get("title"),
                    "tools": d_tools
                })
                tools_set.update(d_tools)
                objectives_list.extend(d_objs[:2])

        # 2. Match candidate learning journey if candidate name/ID provided
        cand_journey = None
        if candidate_name:
            cand_profile = self.get_candidate_profile(candidate_name)
            if cand_profile:
                member = cand_profile.get("member", {})
                missions = cand_profile.get("missions", [])
                
                # Find candidate's passed/attempted/skipped missions related to this topic
                topic_missions = []
                for m in missions:
                    m_title = m.get("title", "").lower()
                    if any(kw in m_title for kw in keywords):
                        topic_missions.append(m)

                cand_journey = {
                    "id": member.get("id"),
                    "name": member.get("name"),
                    "job_role": member.get("jobRole"),
                    "years_experience": member.get("yearsExperience"),
                    "relevant_missions": topic_missions,
                    "signals": cand_profile.get("signals", {})
                }

        retrieved = {
            "topic": topic,
            "matched_curriculum_days": [d["day"] for d in matched_days],
            "recommended_tools": list(tools_set)[:6],
            "key_learning_objectives": objectives_list[:4],
            "candidate_journey": cand_journey,
            "context_summary": f"Curriculum Focus for {topic}: Tools ({', '.join(list(tools_set)[:4]) if tools_set else 'Standard AI Stack'}), Objectives ({objectives_list[0] if objectives_list else 'Core concepts'})."
        }

        return retrieved


curriculum_retriever = CurriculumRetriever()
