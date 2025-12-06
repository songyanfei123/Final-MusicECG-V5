from typing import List, Dict, Any
import requests


ITUNES_SEARCH_URL = "https://itunes.apple.com/search"


def search_tracks(term: str, limit: int = 5, country: str = "US") -> List[Dict[str, Any]]:
    """Search songs using the public iTunes Search API."""
    if not term.strip():
        return []
    params = {
        "term": term,
        "entity": "song",
        "limit": limit,
        "country": country,
    }
    resp = requests.get(ITUNES_SEARCH_URL, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    results: List[Dict[str, Any]] = []
    for item in data.get("results", []):
        results.append(
            {
                "track_id": item.get("trackId"),
                "track_name": item.get("trackName"),
                "artist_name": item.get("artistName"),
                "album_name": item.get("collectionName"),
                "release_date": item.get("releaseDate"),
                "artwork_url": item.get("artworkUrl100"),
                "preview_url": item.get("previewUrl"),
                "track_time_ms": item.get("trackTimeMillis"),
                "genre": item.get("primaryGenreName"),
            }
        )
    return results
