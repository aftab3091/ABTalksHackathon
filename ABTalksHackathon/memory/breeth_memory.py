import os
import json
import logging
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("breeth_memory")


class BreethMemoryManager:
    """
    Persistent memory store using BreethClient SDK with group_id = session_id.
    Handles persistent write, semantic retrieval, session data extraction,
    and cross-session candidate personalization.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("BREETH_API_KEY")
        self.client = None
        # Thread-safe local fallback store if network is unavailable
        self.local_store: Dict[str, List[Dict[str, Any]]] = {}

        if not self.api_key:
            logger.warning("[BreethMemory] BREETH_API_KEY environment variable missing! Running in local fallback mode.")
            print("[WARNING] BreethMemory: BREETH_API_KEY environment variable missing!")
        else:
            try:
                import breeth
                self.client = breeth.BreethClient(api_key=self.api_key)
                logger.info("[BreethMemory] BreethClient initialized successfully.")
            except Exception as e:
                logger.error(f"[BreethMemory] Failed to initialize BreethClient: {e}")
                self.client = None

    def save_interview(self, session_id: str, data: Any) -> bool:
        """
        Stores interview data (dictionary, list, or text string) to Breeth memory
        using group_id = session_id.
        """
        if not session_id:
            logger.warning("[BreethMemory] save_interview called without session_id.")
            return False

        content_str = json.dumps(data) if isinstance(data, (dict, list)) else str(data)

        # Store in local memory cache as backup
        if session_id not in self.local_store:
            self.local_store[session_id] = []
        self.local_store[session_id].append({
            "raw": content_str,
            "data": data
        })

        if not self.client:
            logger.info(f"[BreethMemory] Saved to local fallback cache for session '{session_id}'.")
            return True

        try:
            res = self.client.write(
                content=content_str,
                group_id=session_id,
                source_description="FastAPI AI Technical Interview Agent"
            )
            logger.info(f"[BreethMemory] Successfully saved data for session '{session_id}' to Breeth. Response ok={getattr(res, 'ok', True)}")
            return True
        except Exception as e:
            logger.error(f"[BreethMemory] Exception saving data for session '{session_id}' to Breeth: {e}")
            return False

    def get_interview(self, session_id: str, query: str = "technical interview questions answers evaluation score topic") -> List[Dict[str, Any]]:
        """
        Retrieves interview records for group_id = session_id from Breeth memory.
        Returns a list of structured interaction records.
        """
        if not session_id:
            return []

        results = []

        if self.client:
            try:
                retrieve_res = self.client.retrieve(query=query, group_id=session_id, limit=20)
                edges = getattr(retrieve_res, "edges", [])
                profile = getattr(retrieve_res, "director_profile", None)

                if edges:
                    for edge in edges:
                        fact_text = getattr(edge, "fact", str(edge))
                        results.append({
                            "content": fact_text,
                            "source": "breeth_edge"
                        })
                
                if profile:
                    results.append({
                        "content": str(profile),
                        "source": "breeth_profile"
                    })
            except Exception as e:
                logger.error(f"[BreethMemory] Error retrieving session '{session_id}' from Breeth: {e}")

        # Combine Breeth client retrieved edges with local store cache to ensure full real-time continuity
        cached = self.local_store.get(session_id, [])
        local_records = [{"content": c["raw"], "data": c["data"], "source": "local_store"} for c in cached]

        combined = list(results)
        for loc in local_records:
            if not any(loc["content"] == r.get("content") for r in combined):
                combined.append(loc)

        return combined

    def get_past_candidate_sessions(self, candidate_name: str) -> List[Dict[str, Any]]:
        """
        Searches Breeth memory across all sessions for past interview records of a candidate.
        Used to identify weak topics from past sessions for personalized interview start!
        """
        if not candidate_name:
            return []

        past_history = []
        query_str = f"candidate {candidate_name} weak score topic interview"

        if self.client:
            try:
                res = self.client.retrieve(query=query_str, limit=15)
                edges = getattr(res, "edges", [])
                for edge in edges:
                    past_history.append({"content": getattr(edge, "fact", str(edge))})
            except Exception as e:
                logger.warning(f"[BreethMemory] Could not retrieve past sessions for candidate '{candidate_name}': {e}")

        # Also search local store across all sessions for this candidate
        for sess_id, turns in self.local_store.items():
            for record in turns:
                d = record.get("data")
                if isinstance(d, dict):
                    c_name = d.get("candidate_name") or d.get("candidate", {}).get("name")
                    if c_name and candidate_name.lower() in str(c_name).lower():
                        past_history.append({"content": record["raw"], "data": d})

        return past_history

    def get_candidate_weak_topic(self, candidate_name: str) -> Optional[str]:
        """
        Identifies if candidate struggled with a topic in past sessions (score < 0.60, weak evaluation, or struggle flag).
        """
        past_records = self.get_past_candidate_sessions(candidate_name)
        topic_scores: Dict[str, List[float]] = {}

        for rec in past_records:
            d = rec.get("data")
            content_text = rec.get("content", "").lower()

            if isinstance(d, dict):
                ev = d.get("evaluation", {})
                q = d.get("question", {})
                topic = q.get("topic") or d.get("topic")
                score = ev.get("score") if isinstance(ev, dict) else d.get("score")
                is_struggle = d.get("is_struggle") or (ev.get("level") == "weak" if isinstance(ev, dict) else False)
                
                if topic:
                    if topic not in topic_scores:
                        topic_scores[topic] = []
                    val = float(score) if score is not None else (0.25 if is_struggle else 0.50)
                    topic_scores[topic].append(val)
            else:
                # Text fact parsing from Breeth edges
                for known_topic in ["Vector DB", "RAG", "Prompt Engineering", "Agents"]:
                    if known_topic.lower() in content_text:
                        if any(term in content_text for term in ["weak", "struggle", "missed", "low score", "0.25", "0.3", "0.4"]):
                            if known_topic not in topic_scores:
                                topic_scores[known_topic] = []
                            topic_scores[known_topic].append(0.30)

        # Return topic with lowest average score under 0.65
        weakest_topic = None
        min_avg = 1.0

        for topic, scores in topic_scores.items():
            avg = sum(scores) / len(scores)
            if avg < 0.65 and avg < min_avg:
                min_avg = avg
                weakest_topic = topic

        return weakest_topic


breeth_memory = BreethMemoryManager()
