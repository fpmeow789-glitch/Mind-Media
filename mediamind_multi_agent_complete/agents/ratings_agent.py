"""Agent for movie metadata and ratings from TMDB."""
from tools.tmdb import TMDBClient

class RatingsAgent:
    name = "Ratings & Movie Data Agent"

    def __init__(self, client=None, region="IN"):
        self.client = client or TMDBClient()
        self.region = region

    def run(self, query, title=None):
        q = query.lower()
        if any(term in q for term in ["upcoming", "coming soon", "next releases", "release calendar"]):
            data = self.client.upcoming_movies(region=self.region)
            mode = "upcoming"
        elif any(term in q for term in ["popular", "trending", "top movies"]):
            data = self.client.popular_movies(region=self.region)
            mode = "popular"
        elif title == "":
            data = {"results": []}
            mode = "none"
            return {"agent": self.name, "mode": mode, "data": data}
        else:
            data = self.client.search_multi(title or query)
            mode = "search"
        return {"agent": self.name, "mode": mode, "data": data}
