"""Supervisor: routes a user request to specialist agents and synthesizes results."""
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from google import genai
from google.genai import types

from .movie_agent import MovieKnowledgeAgent
from .web_research_agent import WebResearchAgent
from .ratings_agent import RatingsAgent
from .recommendation_agent import RecommendationAgent
from .fact_checker_agent import FactCheckerAgent

BACKUP_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

class SupervisorAgent:
    def __init__(self, model=None, client=None, region=None):
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.client = client or genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.region = region or os.getenv("TMDB_REGION", "IN")
        self.movie_agent = MovieKnowledgeAgent()
        self.web_agent = WebResearchAgent()
        self.ratings_agent = RatingsAgent(region=self.region)
        self.recommendation_agent = RecommendationAgent()
        self.fact_checker_agent = FactCheckerAgent()

    def _generate(self, prompt, system_instruction, first_model=None):
        """Retry, then switch model, when Gemini is busy (503) or rate limited (429)."""
        models = list(dict.fromkeys([first_model or self.model, *BACKUP_MODELS]))
        last_error = None
        for model in models:
            for attempt in range(2):
                try:
                    response = self.client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.3
                        )
                    )
                    return response.text or "I couldn't generate a response. Please try again."
                except Exception as error:
                    code = getattr(error, "code", None)
                    if code not in (429, 500, 503):
                        raise
                    last_error = error
                    if code == 429:
                        break  # this model's limit is used up, so try the next one
                    time.sleep(2 * (attempt + 1))
        raise RuntimeError(
            f"Gemini is busy or your limit is reached. Try again later. Details: {last_error}"
        )

    def _find_title(self, query, history):
        """Pull out the movie, show or person name, because TMDB searches names."""
        try:
            name = self._generate(
                f"Conversation:\n{history[-4:]}\n\nQuestion: {query}",
                "Reply with only the movie title, TV show title or person name "
                "the question is about. If there is none, reply NONE.",
                first_model=BACKUP_MODELS[0],  # a light model is enough here
            ).strip()
        except Exception:
            return query
        return "" if name.upper() == "NONE" else name

    def run(self, query, history=None):
        """Run relevant agents and return the synthesized response plus trace."""
        history = history or []
        q = query.lower()

        # Always check the local collection for relevant catalogue knowledge.
        knowledge = self.movie_agent.run(query)

        # Only role and text: saved audio bytes must not go into the prompt.
        recent_history = [
            {"role": m["role"], "content": m["content"]} for m in history[-8:]
        ]

        # Search TMDB and the web at the same time, and time each step.
        start = time.perf_counter()

        def log(step):
            print(f"[MediaMind] {step}: {time.perf_counter() - start:.1f}s", flush=True)

        log("started")
        title = self._find_title(query, recent_history)
        log("name picked out")

        def search_tmdb():
            result = self.ratings_agent.run(query, title=title)
            log("TMDB finished")
            return result

        def search_web():
            result = self.web_agent.run(query)
            log("web search finished")
            return result

        with ThreadPoolExecutor(max_workers=2) as pool:
            tmdb_job = pool.submit(search_tmdb)
            web_job = pool.submit(search_web)
            ratings, web = tmdb_job.result(), web_job.result()

        recommendation = self.recommendation_agent.run(
            query, knowledge=knowledge, ratings=ratings, web=web
        )
        context = {
            "local_knowledge": knowledge,
            "tmdb": ratings,
            "web_research": web,
            "recommendation_guidance": recommendation
        }
        checked = self.fact_checker_agent.run(context)

        system = (
            "You are MediaMind, a helpful entertainment research assistant. "
            "Use the supplied research context as evidence. Clearly distinguish "
            "local reference-file information, TMDB data, and web-search results. "
            "Cite source names and URLs when present. Say when information is missing. "
            "Do not invent ratings, release dates, headlines, cast details, or "
            "streaming availability. TMDB vote_average is a TMDB user score, not IMDb. "
            "If the user asks a general question, answer naturally and concisely."
        )
        prompt = (
            f"Conversation history:\n{recent_history}\n\n"
            f"Today's date: {date.today()}\n\n"
            f"User question:\n{query}\n\n"
            f"Agent results and fact-checking instructions:\n{checked}\n\n"
            "Prepare the final answer. If a tool failed or an API key is missing, "
            "briefly disclose that limitation."
        )
        answer = self._generate(prompt, system)
        log("answer written")
        trace = {
            "Supervisor": "Completed routing and synthesis",
            "Movie Knowledge Agent": "Completed",
            "Ratings Agent": ratings["data"].get("error", "Completed"),
            "Web Research Agent": web["data"].get("error", "Completed"),
            "Recommendation Agent": "Prepared recommendation guidance",
            "Fact-checking Agent": "Prepared source and consistency checks"
        }
        return {"answer": answer, "agent_trace": trace, "research": context}
