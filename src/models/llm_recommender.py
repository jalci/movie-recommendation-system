"""
LLM-powered movie recommendation system using questionnaire responses.
Integrates with the main recommendation engine for personalized suggestions.
"""

import json
import logging
import requests
from typing import Dict, List, Optional
from dataclasses import dataclass
from recommendation_engine import MovieRecommendationEngine

# Import configuration
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, LLM_MODEL, LLM_MAX_TOKENS, LLM_TEMPERATURE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class UserPreferences:
    """User preferences extracted from questionnaire responses."""
    favorite_genres: List[str]
    mood: str
    preferred_era: str
    content_preferences: List[str]
    viewing_context: str
    intensity_level: str
    length_preference: str
    language_preference: str
    ratings_tolerance: str
    rating_preference: str


class LLMMovieRecommender:
    """
    LLM-powered movie recommender using questionnaire responses.
    """
    
    def __init__(self, recommendation_engine: MovieRecommendationEngine):
        """
        Initialize LLM recommender with base recommendation engine.
        
        Args:
            recommendation_engine: Base recommendation engine instance
        """
        self.engine = recommendation_engine
        self.questionnaire = self.create_questionnaire()
        
    def create_questionnaire(self) -> Dict:
        """
        Create comprehensive movie preference questionnaire.
        
        Returns:
            Dictionary with questionnaire structure
        """
        return {
            "questions": [
                {
                    "id": "favorite_genres",
                    "question": "What are your favorite movie genres? (Select up to 3)",
                    "type": "multiple_choice",
                    "options": [
                        "Action", "Adventure", "Animation", "Comedy", "Crime", 
                        "Documentary", "Drama", "Family", "Fantasy", "History",
                        "Horror", "Music", "Mystery", "Romance", "Science Fiction",
                        "TV Movie", "Thriller", "War", "Western"
                    ],
                    "max_selections": 3
                },
                {
                    "id": "mood",
                    "question": "What's your current mood for watching a movie?",
                    "type": "single_choice",
                    "options": [
                        "Want to laugh and feel good",
                        "Looking for excitement and thrills",
                        "In the mood for deep thinking",
                        "Need something relaxing and calm",
                        "Want to be scared or surprised",
                        "Feeling nostalgic",
                        "Want to learn something new"
                    ]
                },
                {
                    "id": "preferred_era",
                    "question": "Which time period do you prefer for movies?",
                    "type": "single_choice",
                    "options": [
                        "Classic movies (before 1980)",
                        "80s and 90s films",
                        "2000s movies",
                        "Recent films (2010+)",
                        "No preference"
                    ]
                },
                {
                    "id": "content_preferences",
                    "question": "What elements do you enjoy in movies? (Select all that apply)",
                    "type": "multiple_choice",
                    "options": [
                        "Strong character development",
                        "Plot twists and surprises",
                        "Beautiful cinematography",
                        "Great dialogue and writing",
                        "Action sequences",
                        "Emotional depth",
                        "Humor and wit",
                        "Complex storylines",
                        "Romance",
                        "Social commentary"
                    ]
                },
                {
                    "id": "viewing_context",
                    "question": "What's your viewing situation?",
                    "type": "single_choice",
                    "options": [
                        "Watching alone",
                        "Date night",
                        "Family time",
                        "Friends gathering",
                        "Background viewing"
                    ]
                },
                {
                    "id": "intensity_level",
                    "question": "How intense do you want the movie to be?",
                    "type": "single_choice",
                    "options": [
                        "Light and easy",
                        "Moderate intensity",
                        "High intensity",
                        "Mind-bending complexity"
                    ]
                },
                {
                    "id": "length_preference",
                    "question": "How long do you want to watch?",
                    "type": "single_choice",
                    "options": [
                        "Short (under 90 minutes)",
                        "Standard (90-120 minutes)",
                        "Long (120+ minutes)",
                        "No preference"
                    ]
                },
                {
                    "id": "language_preference",
                    "question": "Language preference?",
                    "type": "single_choice",
                    "options": [
                        "English only",
                        "Subtitles are fine",
                        "Any language"
                    ]
                },
                {
                    "id": "ratings_tolerance",
                    "question": "Are you open to trying lesser-known movies?",
                    "type": "single_choice",
                    "options": [
                        "Only popular/well-known movies",
                        "Mix of popular and hidden gems",
                        "Love discovering hidden gems",
                        "Don't care about popularity"
                    ]
                },
                {
                    "id": "rating_preference",
                    "question": "What's your preference for movie ratings?",
                    "type": "single_choice",
                    "options": [
                        "Only highly-rated movies (8.0+ rating)",
                        "Good movies (7.0+ rating)",
                        "Decent movies (6.0+ rating)",
                        "Any rating is fine",
                        "Sometimes enjoy low-rated guilty pleasures"
                    ]
                }
            ]
        }
    
    def parse_questionnaire_responses(self, responses: Dict) -> UserPreferences:
        """
        Parse questionnaire responses into structured preferences.
        
        Args:
            responses: Dictionary of question_id -> response mapping
            
        Returns:
            UserPreferences object
        """
        return UserPreferences(
            favorite_genres=responses.get("favorite_genres", []),
            mood=responses.get("mood", ""),
            preferred_era=responses.get("preferred_era", ""),
            content_preferences=responses.get("content_preferences", []),
            viewing_context=responses.get("viewing_context", ""),
            intensity_level=responses.get("intensity_level", ""),
            length_preference=responses.get("length_preference", ""),
            language_preference=responses.get("language_preference", ""),
            ratings_tolerance=responses.get("ratings_tolerance", ""),
            rating_preference=responses.get("rating_preference", "")
        )
    
    def generate_llm_prompt(self, preferences: UserPreferences) -> str:
        """
        Generate LLM prompt based on user preferences.
        
        Args:
            preferences: User preferences from questionnaire
            
        Returns:
            Formatted prompt for LLM
        """
        prompt = f"""
Based on the following user preferences, provide movie recommendations:

User Profile:
- Favorite Genres: {', '.join(preferences.favorite_genres)}
- Current Mood: {preferences.mood}
- Preferred Era: {preferences.preferred_era}
- Content Preferences: {', '.join(preferences.content_preferences)}
- Viewing Context: {preferences.viewing_context}
- Intensity Level: {preferences.intensity_level}
- Length Preference: {preferences.length_preference}
- Language Preference: {preferences.language_preference}
- Ratings Tolerance: {preferences.ratings_tolerance}
- Rating Preference: {preferences.rating_preference}

Please analyze these preferences and suggest:
1. Your detailed reasoning process
2. Primary genres to focus on
3. Secondary/related genres to explore
4. Specific mood-based keywords to search for
5. Time period filters to apply
6. Rating/popularity filters based on their tolerance

Format your response as a JSON object with these keys:
- reasoning: [detailed explanation of your analysis process and decision-making logic]
- primary_genres: [list of main genres]
- secondary_genres: [list of related genres]
- mood_keywords: [list of mood-related search terms]
- era_filter: [decade range or "any"]
- min_rating: [minimum rating 0-10]
- popularity_weight: [0.0-1.0, higher for popular movies]
- runtime_filter: [min, max minutes or null]
- explanation: [brief explanation of recommendations]
"""
        return prompt
    
    def call_deepseek_api(self, prompt: str) -> str:
        """
        Make API call to DeepSeek model via OpenRouter.
        
        Args:
            prompt: The prompt to send to the model
            
        Returns:
            Model response as string
        """
        try:
            # Detailed logging for debugging
            logger.info(f"🔧 API Configuration:")
            logger.info(f"   Base URL: {OPENROUTER_BASE_URL}")
            logger.info(f"   Model: {LLM_MODEL}")
            logger.info(f"   Max Tokens: {LLM_MAX_TOKENS}")
            logger.info(f"   Temperature: {LLM_TEMPERATURE}")
            logger.info(f"   API Key (first 10 chars): {OPENROUTER_API_KEY[:10]}...")
            
            headers = {
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/eshanoor",  # Optional: for tracking
                "X-Title": "Movie Recommendation System"  # Optional: for tracking
            }
            
            payload = {
                "model": LLM_MODEL,
                "messages": [
                    {
                        "role": "system", 
                        "content": "You are an expert movie recommendation assistant. Analyze user preferences and provide structured recommendations in JSON format."
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                "max_tokens": LLM_MAX_TOKENS,
                "temperature": LLM_TEMPERATURE
            }
            
            logger.info(f"Making API request to OpenRouter...")
            logger.info(f"   Request URL: {OPENROUTER_BASE_URL}/chat/completions")
            logger.info(f"   Payload model: {payload['model']}")
            logger.info(f"   Prompt length: {len(prompt)} characters")
            
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                timeout=30
            )
            
            logger.info(f"API Response received:")
            logger.info(f"   Status Code: {response.status_code}")
            logger.info(f"   Response Headers: {dict(response.headers)}")
            
            # Store debug info for UI display
            self._last_api_debug = {
                "status_code": response.status_code,
                "response_headers": dict(response.headers),
                "model_used": LLM_MODEL,
                "api_url": f"{OPENROUTER_BASE_URL}/chat/completions"
            }
            
            if response.status_code == 200:
                result = response.json()
                logger.info(f"API call successful!")
                logger.info(f"   Response keys: {list(result.keys())}")
                
                self._last_api_debug["success"] = True
                self._last_api_debug["response_keys"] = list(result.keys())
                
                if "choices" in result and result["choices"]:
                    content = result["choices"][0]["message"]["content"]
                    logger.info(f"   Content length: {len(content)} characters")
                    logger.info(f"   Content preview: {content[:100]}...")
                    self._last_api_debug["content_length"] = len(content)
                    return content
                else:
                    logger.error(f"Invalid response structure: {result}")
                    self._last_api_debug["success"] = False
                    self._last_api_debug["error"] = "Invalid response structure"
                    self._last_api_debug["response_data"] = str(result)
                    return self.get_fallback_response()
            else:
                logger.error(f"API call failed:")
                logger.error(f"   Status: {response.status_code}")
                logger.error(f"   Response text: {response.text}")
                logger.error(f"   Response headers: {dict(response.headers)}")
                
                self._last_api_debug["success"] = False
                self._last_api_debug["error_response"] = response.text
                return self.get_fallback_response()
                
        except requests.exceptions.Timeout as e:
            logger.error(f"API request timeout: {e}")
            self._last_api_debug = {"success": False, "error": f"Timeout: {e}", "model_used": LLM_MODEL}
            return self.get_fallback_response()
        except requests.exceptions.ConnectionError as e:
            logger.error(f"Connection error: {e}")
            self._last_api_debug = {"success": False, "error": f"Connection error: {e}", "model_used": LLM_MODEL}
            return self.get_fallback_response()
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            self._last_api_debug = {"success": False, "error": f"Request failed: {e}", "model_used": LLM_MODEL}
            return self.get_fallback_response()
        except (KeyError, IndexError) as e:
            logger.error(f"Error parsing API response structure: {e}")
            self._last_api_debug = {"success": False, "error": f"Response parsing error: {e}", "model_used": LLM_MODEL}
            return self.get_fallback_response()
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error: {e}")
            logger.error(f"   Raw response: {response.text if 'response' in locals() else 'No response'}")
            self._last_api_debug = {"success": False, "error": f"JSON decode error: {e}", "model_used": LLM_MODEL}
            return self.get_fallback_response()
    
    def get_fallback_response(self) -> str:
        """
        Get fallback response when API call fails.
        
        Returns:
            Default JSON response
        """
        return json.dumps({
            "primary_genres": ["Drama", "Comedy"],
            "secondary_genres": ["Action", "Romance"],
            "mood_keywords": ["entertaining", "engaging"],
            "era_filter": "any",
            "min_rating": 6.0,
            "popularity_weight": 0.5,
            "runtime_filter": None,
            "explanation": "Using default recommendations due to API unavailability."
        })
    
    def process_llm_response(self, llm_response: str) -> Dict:
        """
        Process LLM response and extract recommendation parameters.
        
        Args:
            llm_response: JSON response from LLM
            
        Returns:
            Dictionary with processed recommendation parameters
        """
        try:
            logger.info(f"Processing LLM response:")
            logger.info(f"   Response type: {type(llm_response)}")
            logger.info(f"   Response length: {len(llm_response) if llm_response else 0}")
            logger.info(f"   Response preview: {llm_response[:200] if llm_response else 'Empty response'}...")
            
            if not llm_response or not llm_response.strip():
                logger.error(f"Empty or null LLM response received")
                return self.get_fallback_processed_response()
            
            # Try to find JSON in the response (sometimes LLM adds extra text)
            response_text = llm_response.strip()
            
            # Look for JSON block markers
            if "```json" in response_text:
                start = response_text.find("```json") + 7
                end = response_text.find("```", start)
                if end != -1:
                    response_text = response_text[start:end].strip()
                    logger.info(f"   Extracted JSON from code block")
            elif "{" in response_text and "}" in response_text:
                # Find the first complete JSON object
                start = response_text.find("{")
                end = response_text.rfind("}") + 1
                response_text = response_text[start:end]
                logger.info(f"   Extracted JSON object from response")
            
            logger.info(f"   JSON to parse: {response_text[:200]}...")
            
            # Parse JSON response
            response_data = json.loads(response_text)
            logger.info(f"JSON parsed successfully!")
            logger.info(f"   Parsed keys: {list(response_data.keys())}")
            
            # Validate and clean the response
            processed = {
                "reasoning": response_data.get("reasoning", "No reasoning provided"),
                "primary_genres": response_data.get("primary_genres", []),
                "secondary_genres": response_data.get("secondary_genres", []),
                "mood_keywords": response_data.get("mood_keywords", []),
                "era_filter": response_data.get("era_filter", "any"),
                "min_rating": float(response_data.get("min_rating") or 6.0),
                "popularity_weight": float(response_data.get("popularity_weight") or 0.5),
                "runtime_filter": response_data.get("runtime_filter"),
                "explanation": response_data.get("explanation", "")
            }
            
            logger.info(f"LLM response processed successfully:")
            logger.info(f"   Primary genres: {processed['primary_genres']}")
            logger.info(f"   Secondary genres: {processed['secondary_genres']}")
            logger.info(f"   Reasoning length: {len(processed['reasoning'])}")
            
            return processed
            
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error: {e}")
            logger.error(f"   Error position: {getattr(e, 'pos', 'unknown')}")
            logger.error(f"   Error line: {getattr(e, 'lineno', 'unknown')}")
            logger.error(f"   Error column: {getattr(e, 'colno', 'unknown')}")
            logger.error(f"   Raw response that failed to parse: {llm_response}")
            return self.get_fallback_processed_response()
        except (KeyError, ValueError) as e:
            logger.error(f"Error processing parsed response: {e}")
            logger.error(f"   Response data: {response_data if 'response_data' in locals() else 'Not available'}")
            return self.get_fallback_processed_response()
        except Exception as e:
            logger.error(f"Unexpected error processing LLM response: {e}")
            logger.error(f"   Error type: {type(e).__name__}")
            return self.get_fallback_processed_response()
    
    def get_fallback_processed_response(self) -> Dict:
        """Get fallback processed response when processing fails."""
        logger.info(f"Using fallback processed response")
        return {
            "reasoning": "Reasoning not available from this recommendation session.",
            "primary_genres": ["Drama", "Comedy"],
            "secondary_genres": [],
            "mood_keywords": [],
            "era_filter": "any",
            "min_rating": 6.0,
            "popularity_weight": 0.5,
            "runtime_filter": None,
            "explanation": "Using default recommendations due to processing error."
        }
    
    def get_personalized_recommendations(self, preferences: UserPreferences, 
                                       llm_response: str = None, 
                                       n_recommendations: int = 15) -> Dict:
        """
        Generate personalized recommendations using LLM guidance.
        
        Args:
            preferences: User preferences from questionnaire
            llm_response: Optional LLM response (simulate for now)
            n_recommendations: Number of recommendations to return
            
        Returns:
            Dictionary with recommendations and explanation
        """
        # Get LLM response
        if llm_response is None:
            # Generate prompt and call DeepSeek API
            prompt = self.generate_llm_prompt(preferences)
            llm_response = self.call_deepseek_api(prompt)
            logger.info("Generated recommendations using DeepSeek API")
        
        # Process LLM response
        params = self.process_llm_response(llm_response)
        
        # Get recommendations using processed parameters
        recommendations = []
        
        # Primary genre recommendations
        if params["primary_genres"]:
            primary_recs = self.engine.get_expanded_genre_recommendations(
                params["primary_genres"], 
                n_recommendations // 2
            )
            recommendations.extend(primary_recs)
        
        # Secondary genre recommendations
        if params["secondary_genres"]:
            secondary_recs = self.engine.get_genre_based_recommendations(
                params["secondary_genres"], 
                n_recommendations // 4
            )
            recommendations.extend(secondary_recs)
        
        # Mood-based search recommendations
        if params["mood_keywords"]:
            for keyword in params["mood_keywords"][:2]:  # Limit to 2 keywords
                search_recs = self.engine.search_movies(keyword, 3)
                recommendations.extend(search_recs)
        
        # Apply filters and ranking
        filtered_recs = self.apply_personalization_filters(
            recommendations, params, preferences
        )
        
        # Remove duplicates and limit results
        seen_ids = set()
        unique_recs = []
        for rec in filtered_recs:
            if rec['id'] not in seen_ids:
                seen_ids.add(rec['id'])
                unique_recs.append(rec)
                if len(unique_recs) >= n_recommendations:
                    break
        
        return {
            "recommendations": unique_recs,
            "explanation": params["explanation"],
            "llm_reasoning": params.get("reasoning", "Reasoning not available from this recommendation session."),
            "api_debug_info": getattr(self, '_last_api_debug', {}),  # Include debug info
            "preferences_used": {
                "genres": params["primary_genres"] + params["secondary_genres"],
                "mood_keywords": params["mood_keywords"],
                "filters_applied": {
                    "min_rating": params["min_rating"],
                    "era_filter": params["era_filter"],
                    "runtime_filter": params["runtime_filter"]
                }
            },
            "total_found": len(unique_recs)
        }
    
    def apply_personalization_filters(self, recommendations: List[Dict], 
                                    params: Dict, preferences: UserPreferences) -> List[Dict]:
        """
        Apply personalization filters to recommendations.
        
        Args:
            recommendations: List of movie recommendations
            params: LLM-processed parameters
            preferences: Original user preferences
            
        Returns:
            Filtered and ranked recommendations
        """
        filtered = []
        
        for rec in recommendations:
            # Rating filter
            if rec.get('vote_average') and rec['vote_average'] < params["min_rating"]:
                continue
            
            # Era filter
            if params["era_filter"] != "any" and rec.get('release_year'):
                if not self.matches_era_preference(rec['release_year'], params["era_filter"]):
                    continue
            
            # Runtime filter
            if params.get("runtime_filter") and rec.get('runtime'):
                min_runtime, max_runtime = params["runtime_filter"]
                if min_runtime and rec['runtime'] < min_runtime:
                    continue
                if max_runtime and rec['runtime'] > max_runtime:
                    continue
            
            # Add personalization score
            rec['personalization_score'] = self.calculate_personalization_score(
                rec, params, preferences
            )
            
            filtered.append(rec)
        
        # Sort by personalization score
        filtered.sort(key=lambda x: x.get('personalization_score', 0), reverse=True)
        
        return filtered
    
    def calculate_personalization_score(self, movie: Dict, params: Dict, 
                                      preferences: UserPreferences) -> float:
        """
        Calculate personalization score for a movie.
        
        Args:
            movie: Movie dictionary
            params: LLM parameters
            preferences: User preferences
            
        Returns:
            Personalization score (0-1)
        """
        score = 0.0
        
        # Genre preference score
        movie_genres = movie.get('genres', '').lower().split(', ')
        preferred_genres = [g.lower() for g in preferences.favorite_genres]
        genre_matches = sum(1 for g in movie_genres if g in preferred_genres)
        score += (genre_matches / max(len(preferred_genres), 1)) * 0.4
        
        # Rating score
        if movie.get('vote_average'):
            rating_score = min(movie['vote_average'] / 10.0, 1.0)
            score += rating_score * 0.3
        
        # Popularity score based on tolerance
        popularity_weight = params.get("popularity_weight", 0.5)
        if movie.get('vote_count'):
            # Normalize vote count (rough estimate)
            popularity_score = min(movie['vote_count'] / 1000.0, 1.0)
            score += popularity_score * popularity_weight * 0.3
        
        return min(score, 1.0)
    
    def matches_era_preference(self, release_year: int, era_filter: str) -> bool:
        """Check if movie matches era preference."""
        if era_filter == "Classic movies (before 1980)":
            return release_year < 1980
        elif era_filter == "80s and 90s films":
            return 1980 <= release_year < 2000
        elif era_filter == "2000s movies":
            return 2000 <= release_year < 2010
        elif era_filter == "Recent films (2010+)":
            return release_year >= 2010
        return True  # No preference
    
    def simulate_llm_response(self, preferences: UserPreferences) -> str:
        """
        Simulate LLM response for testing (replace with actual LLM call).
        
        Args:
            preferences: User preferences
            
        Returns:
            Simulated JSON response
        """
        # Simple rule-based simulation
        primary_genres = preferences.favorite_genres[:2] if preferences.favorite_genres else ["Drama"]
        
        # Add secondary genres based on mood
        secondary_genres = []
        if "excitement" in preferences.mood.lower():
            secondary_genres.extend(["Action", "Thriller"])
        elif "laugh" in preferences.mood.lower():
            secondary_genres.extend(["Comedy", "Family"])
        elif "thinking" in preferences.mood.lower():
            secondary_genres.extend(["Mystery", "Science Fiction"])
        
        # Mood keywords
        mood_keywords = []
        if "scared" in preferences.mood.lower():
            mood_keywords = ["suspense", "mystery"]
        elif "nostalgic" in preferences.mood.lower():
            mood_keywords = ["classic", "family"]
        elif "relaxing" in preferences.mood.lower():
            mood_keywords = ["peaceful", "beautiful"]
        
        simulated_response = {
            "primary_genres": primary_genres,
            "secondary_genres": secondary_genres,
            "mood_keywords": mood_keywords,
            "era_filter": preferences.preferred_era,
            "min_rating": 6.5 if "popular" in preferences.ratings_tolerance.lower() else 5.5,
            "popularity_weight": 0.8 if "popular" in preferences.ratings_tolerance.lower() else 0.3,
            "runtime_filter": self.get_runtime_filter(preferences.length_preference),
            "explanation": f"Based on your preference for {', '.join(primary_genres)} and your {preferences.mood} mood, I've selected movies that match your viewing context ({preferences.viewing_context}) and intensity level ({preferences.intensity_level})."
        }
        
        return json.dumps(simulated_response)
    
    def get_runtime_filter(self, length_preference: str) -> Optional[List[int]]:
        """Convert length preference to runtime filter."""
        if "Short" in length_preference:
            return [0, 90]
        elif "Standard" in length_preference:
            return [90, 120]
        elif "Long" in length_preference:
            return [120, 300]
        return None  # No preference


if __name__ == "__main__":
    # Example usage
    from recommendation_engine import MovieRecommendationEngine
    import sys
    import os
    
    # Add parent directory to path for imports
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Initialize engines
    base_engine = MovieRecommendationEngine('data/processed/processed_movies.csv')
    llm_recommender = LLMMovieRecommender(base_engine)
    
    # Example questionnaire responses
    sample_responses = {
        "favorite_genres": ["Science Fiction", "Action"],
        "mood": "Looking for excitement and thrills",
        "preferred_era": "Recent films (2010+)",
        "content_preferences": ["Action sequences", "Plot twists and surprises"],
        "viewing_context": "Watching alone",
        "intensity_level": "High intensity",
        "length_preference": "Standard (90-120 minutes)",
        "language_preference": "English only",
        "ratings_tolerance": "Mix of popular and hidden gems"
    }
    
    # Get personalized recommendations
    preferences = llm_recommender.parse_questionnaire_responses(sample_responses)
    recommendations = llm_recommender.get_personalized_recommendations(preferences)
    
    print("Personalized Recommendations:")
    print(f"Explanation: {recommendations['explanation']}")
    print(f"Found {recommendations['total_found']} movies:")
    
    for i, rec in enumerate(recommendations['recommendations'][:5], 1):
        print(f"{i}. {rec['title']} ({rec.get('release_year', 'N/A')}) - Rating: {rec.get('vote_average', 'N/A')}")
        print(f"   Genres: {rec.get('genres', 'N/A')}")
        print(f"   Personalization Score: {rec.get('personalization_score', 0):.2f}")
        print()
