"""
Movie Recommendation Engine with multiple recommendation strategies.
Implements content-based, genre-based, and rating-based recommendations.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
import logging
from typing import List, Dict, Tuple, Optional
import json
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MovieRecommendationEngine:
    """
    Comprehensive movie recommendation engine with multiple strategies.
    """
    
    def __init__(self, data_path: str):
        """
        Initialize the recommendation engine.
        
        Args:
            data_path: Path to processed movie dataset
        """
        self.data_path = data_path
        self.df = None
        self.tfidf_matrix = None
        self.content_similarity = None
        self.genre_similarity = None
        self.scaler = StandardScaler()
        self.genre_mlb = MultiLabelBinarizer()
        
        self.load_and_prepare_data()
    
    def load_and_prepare_data(self) -> None:
        """Load and prepare data for recommendations."""
        logger.info("Loading and preparing data for recommendations...")
        
        self.df = pd.read_csv(self.data_path)
        logger.info(f"Loaded {len(self.df)} movies")
        
        # Prepare features for recommendations
        self.prepare_content_features()
        self.prepare_genre_features()
        self.prepare_rating_features()
        
        logger.info("Data preparation completed")
    
    def prepare_content_features(self) -> None:
        """Prepare content-based features using TF-IDF."""
        logger.info("Preparing content-based features...")
        
        # Combine text features for content similarity
        self.df['content_features'] = (
            self.df['overview'].fillna('') + ' ' +
            self.df['genres_clean'].fillna('') + ' ' +
            self.df['keywords_clean'].fillna('') + ' ' +
            self.df['directors_clean'].fillna('') + ' ' +
            self.df['top_cast_clean'].fillna('')
        ).str.strip()
        
        # Filter out empty content
        content_mask = self.df['content_features'].str.len() > 0
        if not content_mask.any():
            logger.warning("No content features found, using fallback")
            self.df['content_features'] = self.df['title'].fillna('unknown movie')
        
        # Create TF-IDF matrix
        tfidf = TfidfVectorizer(
            max_features=min(5000, len(self.df)),
            stop_words='english',
            ngram_range=(1, 2),
            min_df=max(1, min(2, len(self.df) // 10)),
            max_df=0.8
        )
        
        try:
            self.tfidf_matrix = tfidf.fit_transform(self.df['content_features'])
            
            # Calculate content similarity matrix
            self.content_similarity = cosine_similarity(self.tfidf_matrix)
            
            logger.info(f"Content similarity matrix shape: {self.content_similarity.shape}")
        except Exception as e:
            logger.error(f"Error creating content features: {e}")
            # Fallback: create identity matrix
            n = len(self.df)
            self.content_similarity = np.eye(n)
            logger.info("Using identity matrix as fallback for content similarity")
    
    def prepare_genre_features(self) -> None:
        """Prepare genre-based features."""
        logger.info("Preparing genre-based features...")
        
        # Convert genre strings to lists - handle both string and list formats
        def parse_genres(x):
            if isinstance(x, list):
                return x
            elif isinstance(x, str):
                try:
                    # Try to parse as Python literal
                    import ast
                    return ast.literal_eval(x)
                except:
                    # Fallback: split by comma and clean
                    return [g.strip().strip("'\"") for g in x.split(',') if g.strip()]
            else:
                return []
        
        self.df['genre_list_processed'] = self.df['genres_list'].apply(parse_genres)
        
        # Ensure we have some genres
        all_genres = []
        for genre_list in self.df['genre_list_processed']:
            all_genres.extend(genre_list)
        
        if not all_genres:
            logger.warning("No genres found, using primary_genre as fallback")
            self.df['genre_list_processed'] = self.df['primary_genre'].apply(
                lambda x: [x] if pd.notna(x) and x else ['Unknown']
            )
        
        try:
            # Create genre binary matrix
            genre_matrix = self.genre_mlb.fit_transform(self.df['genre_list_processed'])
            
            if genre_matrix.shape[1] == 0:
                logger.warning("No genre features found, creating fallback")
                # Create a dummy genre matrix
                genre_matrix = np.ones((len(self.df), 1))
            
            # Calculate genre similarity
            self.genre_similarity = cosine_similarity(genre_matrix)
            
            # Create genre proximity mapping
            self.genre_proximity_map = self.build_genre_proximity_map(genre_matrix)
            
            logger.info(f"Genre similarity matrix shape: {self.genre_similarity.shape}")
            logger.info(f"Genre proximity map created with {len(self.genre_proximity_map)} genres")
        except Exception as e:
            logger.error(f"Error creating genre features: {e}")
            # Fallback: create identity matrix
            n = len(self.df)
            self.genre_similarity = np.eye(n)
            self.genre_proximity_map = {}
            logger.info("Using identity matrix as fallback for genre similarity")
    
    def prepare_rating_features(self) -> None:
        """Prepare rating-based features."""
        logger.info("Preparing rating-based features...")
        
        # Create rating score combining multiple factors
        self.df['rating_score'] = (
            self.df['vote_average'] * 0.7 +  # 70% weight on rating
            np.log1p(self.df['vote_count'].clip(lower=1)) * 0.2 +  # 20% weight on vote count
            self.df['popularity'] * 0.1  # 10% weight on popularity
        )
        
        # Normalize rating score
        self.df['rating_score_normalized'] = (
            self.df['rating_score'] - self.df['rating_score'].min()
        ) / (self.df['rating_score'].max() - self.df['rating_score'].min())
        
        logger.info("Rating features prepared")
    
    def build_genre_proximity_map(self, genre_matrix: np.ndarray) -> Dict[str, List[Dict]]:
        """
        Build a mapping of genre proximities based on co-occurrence and similarity.
        
        Args:
            genre_matrix: Binary matrix of genre occurrences
            
        Returns:
            Dictionary mapping genres to similar genres with scores
        """
        genres = self.genre_mlb.classes_
        genre_similarity = cosine_similarity(genre_matrix.T)  # Transpose for genre-to-genre similarity
        
        proximity_map = {}
        
        for i, genre in enumerate(genres):
            # Get similarity scores for this genre
            similarities = genre_similarity[i]
            
            # Create list of similar genres with scores
            similar_genres = []
            for j, other_genre in enumerate(genres):
                if i != j and similarities[j] > 0.1:  # Threshold for meaningful similarity
                    similar_genres.append({
                        'genre': other_genre,
                        'similarity_score': float(similarities[j]),
                        'co_occurrence_count': int(np.sum(genre_matrix[:, i] & genre_matrix[:, j]))
                    })
            
            # Sort by similarity score
            similar_genres.sort(key=lambda x: x['similarity_score'], reverse=True)
            proximity_map[genre] = similar_genres[:10]  # Keep top 10 similar genres
        
        return proximity_map
    
    def get_similar_genres(self, genre: str, n_genres: int = 5) -> List[Dict]:
        """
        Get genres similar to the specified genre.
        
        Args:
            genre: Genre to find similarities for
            n_genres: Number of similar genres to return
            
        Returns:
            List of similar genres with similarity scores
        """
        if genre not in self.genre_proximity_map:
            logger.warning(f"Genre '{genre}' not found in proximity map")
            return []
        
        return self.genre_proximity_map[genre][:n_genres]
    
    def get_expanded_genre_recommendations(self, genres: List[str], n_recommendations: int = 10) -> List[Dict]:
        """
        Get diverse recommendations including similar genres to expand the search.
        
        Args:
            genres: Primary genres to search for
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommended movies from primary and similar genres with diversity
        """
        # Start with primary genres
        expanded_genres = set(genres)
        
        # Add similar genres
        for genre in genres:
            similar_genres = self.get_similar_genres(genre, 3)  # Add top 3 similar genres
            for similar in similar_genres:
                if similar['similarity_score'] > 0.3:  # Only add highly similar genres
                    expanded_genres.add(similar['genre'])
        
        logger.info(f"Expanded genres from {genres} to {list(expanded_genres)}")
        
        # Get diverse recommendations using expanded genre list
        return self.get_diverse_genre_recommendations(list(expanded_genres), n_recommendations)
    
    def get_content_based_recommendations(self, movie_id: int, n_recommendations: int = 10) -> List[Dict]:
        """
        Get content-based recommendations for a movie.
        
        Args:
            movie_id: ID of the movie to base recommendations on
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommended movies with similarity scores
        """
        try:
            # Find movie index
            movie_idx = self.df[self.df['id'] == movie_id].index[0]
            
            # Get similarity scores
            sim_scores = list(enumerate(self.content_similarity[movie_idx]))
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
            
            # Get top recommendations (excluding the movie itself)
            movie_indices = [i[0] for i in sim_scores[1:n_recommendations + 1]]
            
            recommendations = []
            for i, idx in enumerate(movie_indices):
                movie = self.df.iloc[idx]
                # Get the correct similarity score from the sorted list
                similarity_score = sim_scores[i + 1][1]  # +1 because we excluded the movie itself
                recommendations.append({
                    'id': int(movie['id']),
                    'title': movie['title'],
                    'genres': movie['genres_clean'],
                    'vote_average': float(movie['vote_average']) if movie['vote_average'] != -1 else None,
                    'release_year': int(movie['release_year']) if not pd.isna(movie['release_year']) else None,
                    'similarity_score': float(similarity_score),
                    'directors': movie['directors_clean'],
                    'overview': movie['overview']
                })
            
            return recommendations
            
        except (IndexError, KeyError) as e:
            logger.error(f"Error getting content recommendations for movie {movie_id}: {e}")
            return []
    
    def get_genre_based_recommendations(self, genres: List[str], n_recommendations: int = 10) -> List[Dict]:
        """
        Get genre-based recommendations with basic diversity.
        
        Args:
            genres: List of genres to base recommendations on
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommended movies with basic diversity constraints
        """
        # Filter movies by genres
        genre_filter = self.df['genre_list_processed'].apply(
            lambda x: any(genre in x for genre in genres)
        )
        
        filtered_movies = self.df[genre_filter].copy()
        
        if filtered_movies.empty:
            logger.warning(f"No movies found for genres: {genres}")
            return []
        
        # Get larger pool for diversity selection
        candidate_pool = filtered_movies.nlargest(n_recommendations * 4, 'rating_score')
        
        # Apply basic diversity constraints
        recommendations = []
        used_titles = set()
        used_directors = set()
        
        for _, movie in candidate_pool.iterrows():
            if len(recommendations) >= n_recommendations:
                break
                
            title = movie['title']
            director = movie['directors_clean']
            
            # Skip if we already have this exact title
            if title in used_titles:
                continue
                
            # Limit movies from same director (max 1 per director)
            if director in used_directors and director != '':
                continue
                
            recommendations.append({
                'id': int(movie['id']),
                'title': title,
                'genres': movie['genres_clean'],
                'vote_average': float(movie['vote_average']) if movie['vote_average'] != -1 else None,
                'release_year': int(movie['release_year']) if not pd.isna(movie['release_year']) else None,
                'rating_score': float(movie['rating_score']),
                'directors': director,
                'overview': movie['overview']
            })
            
            used_titles.add(title)
            if director != '':
                used_directors.add(director)
        
        return recommendations
    
    def get_diverse_genre_recommendations(self, genres: List[str], n_recommendations: int = 10) -> List[Dict]:
        """
        Get diverse similarity-based recommendations to avoid repetitive results.
        
        Args:
            genres: List of genres to base recommendations on
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of diverse recommended movies based on genre similarity
        """
        # Filter movies by genres
        genre_filter = self.df['genre_list_processed'].apply(
            lambda x: any(genre in x for genre in genres)
        )
        
        filtered_movies = self.df[genre_filter].copy()
        
        if filtered_movies.empty:
            logger.warning(f"No movies found for genres: {genres}")
            return []
        
        # Calculate genre similarity scores for each movie
        target_genre_vector = np.zeros(len(self.genre_mlb.classes_))
        for genre in genres:
            if genre in self.genre_mlb.classes_:
                genre_idx = list(self.genre_mlb.classes_).index(genre)
                target_genre_vector[genre_idx] = 1
        
        # Calculate similarity for each filtered movie
        similarity_scores = []
        for idx, movie in filtered_movies.iterrows():
            movie_genres = movie['genre_list_processed']
            movie_vector = np.zeros(len(self.genre_mlb.classes_))
            
            for genre in movie_genres:
                if genre in self.genre_mlb.classes_:
                    genre_idx = list(self.genre_mlb.classes_).index(genre)
                    movie_vector[genre_idx] = 1
            
            # Calculate cosine similarity
            similarity = np.dot(target_genre_vector, movie_vector) / (
                np.linalg.norm(target_genre_vector) * np.linalg.norm(movie_vector) + 1e-8
            )
            
            # Combine similarity with rating for quality balance (normalize rating_score)
            max_rating = filtered_movies['rating_score'].max()
            normalized_rating = movie['rating_score'] / max_rating if max_rating > 0 else 0
            combined_score = similarity * 0.7 + normalized_rating * 0.3
            similarity_scores.append((idx, similarity, combined_score))
        
        # Sort by combined score (similarity + quality)
        similarity_scores.sort(key=lambda x: x[2], reverse=True)
        
        # Apply diversity constraints
        recommendations = []
        used_titles = set()
        used_directors = set()
        used_years = set()
        
        for idx, similarity, combined_score in similarity_scores:
            if len(recommendations) >= n_recommendations:
                break
            
            movie = self.df.loc[idx]
            title = movie['title']
            director = movie['directors_clean']
            year = movie['release_year']
            
            # Skip if we already have this exact title
            if title in used_titles:
                continue
                
            # Limit movies from same director (max 1 per director)
            if director in used_directors and director != '':
                continue
            
            # Limit movies from same year (max 2 per year for temporal diversity)
            if year in used_years and len([y for y in used_years if y == year]) >= 2:
                continue
                
            # Add movie to recommendations
            recommendations.append({
                'id': int(movie['id']),
                'title': title,
                'genres': movie['genres_clean'],
                'vote_average': float(movie['vote_average']) if movie['vote_average'] != -1 else None,
                'release_year': int(movie['release_year']) if not pd.isna(movie['release_year']) else None,
                'rating_score': float(movie['rating_score']),
                'similarity_score': float(similarity),
                'directors': director,
                'overview': movie['overview']
            })
            
            used_titles.add(title)
            if director != '':
                used_directors.add(director)
            used_years.add(year)
        
        logger.info(f"Generated {len(recommendations)} diverse similarity-based recommendations")
        return recommendations
    
    def get_top_rated_movies(self, genre: str = None, min_votes: int = 100, n_recommendations: int = 10) -> List[Dict]:
        """
        Get top-rated movies, optionally filtered by genre.
        
        Args:
            genre: Optional genre filter
            min_votes: Minimum vote count for inclusion
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of top-rated movies
        """
        # Filter by minimum votes
        filtered_movies = self.df[
            (self.df['vote_count'] >= min_votes) & 
            (self.df['vote_average'] != -1)
        ].copy()
        
        # Filter by genre if specified
        if genre:
            genre_filter = filtered_movies['genre_list_processed'].apply(
                lambda x: genre in x if isinstance(x, list) else False
            )
            filtered_movies = filtered_movies[genre_filter]
        
        if filtered_movies.empty:
            logger.warning(f"No movies found with criteria: genre={genre}, min_votes={min_votes}")
            return []
        
        # Sort by vote average
        top_movies = filtered_movies.nlargest(n_recommendations, 'vote_average')
        
        recommendations = []
        for _, movie in top_movies.iterrows():
            recommendations.append({
                'id': int(movie['id']),
                'title': movie['title'],
                'genres': movie['genres_clean'],
                'vote_average': float(movie['vote_average']),
                'vote_count': int(movie['vote_count']),
                'release_year': int(movie['release_year']) if not pd.isna(movie['release_year']) else None,
                'directors': movie['directors_clean'],
                'overview': movie['overview']
            })
        
        return recommendations
    
    def get_movies_by_cast_or_director(self, person_name: str, n_recommendations: int = 10) -> List[Dict]:
        """
        Get movies featuring a specific actor or director.
        
        Args:
            person_name: Name of actor or director
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of movies featuring the person
        """
        # Ensure person_name is a string and not None/NaN
        if not person_name or pd.isna(person_name) or not isinstance(person_name, str):
            logger.warning(f"Invalid person_name provided: {person_name}")
            return []
        
        # Clean person_name to handle potential regex special characters
        person_name = str(person_name).strip()
        if not person_name:
            return []
        
        # Search in both cast and director columns (using regex=False for literal string matching)
        cast_filter = self.df['top_cast_clean'].str.contains(person_name, case=False, na=False, regex=False)
        director_filter = self.df['directors_clean'].str.contains(person_name, case=False, na=False, regex=False)
        
        filtered_movies = self.df[cast_filter | director_filter].copy()
        
        if filtered_movies.empty:
            logger.warning(f"No movies found for person: {person_name}")
            return []
        
        # Sort by rating score
        top_movies = filtered_movies.nlargest(n_recommendations, 'rating_score')
        
        recommendations = []
        for _, movie in top_movies.iterrows():
            recommendations.append({
                'id': int(movie['id']),
                'title': movie['title'],
                'genres': movie['genres_clean'],
                'vote_average': float(movie['vote_average']) if movie['vote_average'] != -1 else None,
                'release_year': int(movie['release_year']) if not pd.isna(movie['release_year']) else None,
                'directors': movie['directors_clean'],
                'cast': movie['top_cast_clean'],
                'overview': movie['overview']
            })
        
        return recommendations
    
    def search_movies(self, query: str, n_results: int = 10) -> List[Dict]:
        """
        Search movies by title, overview, or keywords.
        
        Args:
            query: Search query
            n_results: Number of results to return
            
        Returns:
            List of matching movies
        """
        query_lower = query.lower()
        
        # Search in multiple fields
        title_match = self.df['title'].str.lower().str.contains(query_lower, na=False)
        overview_match = self.df['overview'].str.lower().str.contains(query_lower, na=False)
        keywords_match = self.df['keywords_clean'].str.lower().str.contains(query_lower, na=False)
        
        # Combine search results with scoring
        self.df['search_score'] = 0
        self.df.loc[title_match, 'search_score'] += 3  # Title matches get highest score
        self.df.loc[overview_match, 'search_score'] += 2  # Overview matches get medium score
        self.df.loc[keywords_match, 'search_score'] += 1  # Keyword matches get lowest score
        
        # Filter and sort results
        results = self.df[self.df['search_score'] > 0].copy()
        results = results.sort_values(['search_score', 'rating_score'], ascending=[False, False])
        results = results.head(n_results)
        
        search_results = []
        for _, movie in results.iterrows():
            search_results.append({
                'id': int(movie['id']),
                'title': movie['title'],
                'genres': movie['genres_clean'],
                'vote_average': float(movie['vote_average']) if movie['vote_average'] != -1 else None,
                'release_year': int(movie['release_year']) if not pd.isna(movie['release_year']) else None,
                'directors': movie['directors_clean'],
                'overview': movie['overview'],
                'search_score': int(movie['search_score'])
            })
        
        return search_results
    
    def get_movie_details(self, movie_id: int) -> Optional[Dict]:
        """
        Get detailed information for a specific movie.
        
        Args:
            movie_id: ID of the movie
            
        Returns:
            Dictionary with movie details or None if not found
        """
        try:
            movie = self.df[self.df['id'] == movie_id].iloc[0]
            
            return {
                'id': int(movie['id']),
                'title': movie['title'],
                'original_title': movie['original_title'],
                'overview': movie['overview'],
                'genres': movie['genres_clean'],
                'keywords': movie['keywords_clean'],
                'release_date': movie['release_date'],
                'release_year': int(movie['release_year']) if not pd.isna(movie['release_year']) else None,
                'runtime': int(movie['runtime']) if movie['runtime'] != -1 else None,
                'budget': int(movie['budget']) if movie['budget'] != -1 else None,
                'revenue': int(movie['revenue']) if movie['revenue'] != -1 else None,
                'vote_average': float(movie['vote_average']) if movie['vote_average'] != -1 else None,
                'vote_count': int(movie['vote_count']) if movie['vote_count'] != -1 else None,
                'popularity': float(movie['popularity']) if movie['popularity'] != -1 else None,
                'directors': movie['directors_clean'],
                'cast': movie['top_cast_clean'],
                'production_companies': movie['production_companies_clean'],
                'original_language': movie['original_language'],
                'is_profitable': bool(movie['is_profitable']),
                'profit': int(movie['profit']) if movie['profit'] != -1 else None,
                'rating_score': float(movie['rating_score'])
            }
            
        except (IndexError, KeyError) as e:
            logger.error(f"Error getting movie details for ID {movie_id}: {e}")
            return None
    
    def get_available_genres(self) -> List[str]:
        """Get list of all available genres."""
        all_genres = set()
        for genres_list in self.df['genre_list_processed']:
            if isinstance(genres_list, list):
                all_genres.update(genres_list)
        return sorted(list(all_genres))
    
    def get_movie_based_ml_recommendations(self, movie_title: str, n_recommendations: int = 10) -> List[Dict]:
        """
        Get ML recommendations based on a specific movie using multiple algorithms.
        
        Args:
            movie_title: Title of the movie to base recommendations on
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommended movies using hybrid approach
        """
        # Find the movie
        title_matches = self.df[self.df['title'].str.contains(movie_title, case=False, na=False)]
        
        if title_matches.empty:
            logger.warning(f"No movie found matching: {movie_title}")
            return []
        
        # Use the first match (most likely intended movie)
        reference_movie = title_matches.iloc[0]
        movie_id = reference_movie['id']
        movie_genres = reference_movie['genre_list_processed']
        
        logger.info(f"Found reference movie: {reference_movie['title']} ({reference_movie['release_year']})")
        
        # Get content-based recommendations (50% weight)
        content_recs = self.get_content_based_recommendations(movie_id, n_recommendations * 2)
        
        # Get genre-based recommendations (50% weight) 
        genre_recs = self.get_diverse_genre_recommendations(movie_genres, n_recommendations * 2)
        
        # Combine and score recommendations
        all_recs = {}
        
        # Add content-based recommendations with higher weight for content similarity
        for i, rec in enumerate(content_recs):
            movie_key = rec['id']
            base_score = rec.get('similarity_score', 0.5)
            position_bonus = (n_recommendations * 2 - i) / (n_recommendations * 2)  # Higher for top results
            all_recs[movie_key] = {
                **rec,
                'hybrid_score': base_score * 0.6 + position_bonus * 0.4,
                'recommendation_type': 'content_similarity'
            }
        
        # Add genre-based recommendations with genre relevance scoring
        for i, rec in enumerate(genre_recs):
            movie_key = rec['id']
            base_score = rec.get('rating_score', 0.5) / 10  # Normalize to 0-1
            position_bonus = (n_recommendations * 2 - i) / (n_recommendations * 2)
            
            if movie_key in all_recs:
                # Boost score if movie appears in both lists
                all_recs[movie_key]['hybrid_score'] = (
                    all_recs[movie_key]['hybrid_score'] * 0.7 + 
                    (base_score * 0.4 + position_bonus * 0.3) * 0.3
                )
                all_recs[movie_key]['recommendation_type'] = 'hybrid'
            else:
                all_recs[movie_key] = {
                    **rec,
                    'hybrid_score': base_score * 0.4 + position_bonus * 0.6,
                    'recommendation_type': 'genre_based'
                }
        
        # Sort by hybrid score and return top N
        sorted_recs = sorted(all_recs.values(), key=lambda x: x['hybrid_score'], reverse=True)
        
        # Add hybrid scores to the output for transparency
        final_recs = []
        for rec in sorted_recs[:n_recommendations]:
            rec_copy = rec.copy()
            rec_copy['hybrid_score'] = round(rec['hybrid_score'], 3)
            final_recs.append(rec_copy)
        
        logger.info(f"Generated {len(final_recs)} hybrid recommendations for {reference_movie['title']}")
        return final_recs
    
    def search_movies_by_title(self, query: str, n_results: int = 10) -> List[Dict]:
        """
        Search for movies by title with fuzzy matching.
        
        Args:
            query: Search query for movie title
            n_results: Number of results to return
            
        Returns:
            List of matching movies with relevance scores
        """
        if not query or len(query.strip()) < 2:
            return []
        
        query_lower = query.lower().strip()
        
        # Create relevance scores based on different match types
        self.df['relevance_score'] = 0
        
        # Exact title match (highest score)
        exact_match = self.df['title'].str.lower() == query_lower
        self.df.loc[exact_match, 'relevance_score'] = 100
        
        # Title starts with query (high score)
        starts_with = self.df['title'].str.lower().str.startswith(query_lower)
        self.df.loc[starts_with & ~exact_match, 'relevance_score'] = 80
        
        # Title contains query (medium score)
        contains = self.df['title'].str.lower().str.contains(query_lower, na=False)
        self.df.loc[contains & ~starts_with & ~exact_match, 'relevance_score'] = 60
        
        # Filter to only movies with relevance > 0
        matches = self.df[self.df['relevance_score'] > 0].copy()
        
        if matches.empty:
            logger.info(f"No movies found matching: {query}")
            return []
        
        # Sort by relevance score, then by rating score for tie-breaking
        matches = matches.sort_values(['relevance_score', 'rating_score'], ascending=[False, False])
        
        # Format results
        results = []
        for _, movie in matches.head(n_results).iterrows():
            results.append({
                'id': int(movie['id']),
                'title': movie['title'],
                'release_year': int(movie['release_year']) if not pd.isna(movie['release_year']) else None,
                'genres': movie['genres_clean'],
                'vote_average': float(movie['vote_average']) if movie['vote_average'] != -1 else None,
                'directors': movie['directors_clean'],
                'overview': movie['overview'],
                'relevance_score': int(movie['relevance_score'])
            })
        
        logger.info(f"Found {len(results)} movies matching '{query}'")
        return results
    
    def get_enhanced_movie_recommendations(self, movie_title: str, n_recommendations: int = 10) -> List[Dict]:
        """
        Get enhanced ML recommendations using multiple features beyond just genre.
        
        Args:
            movie_title: Title of the movie to base recommendations on
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommended movies using comprehensive feature analysis
        """
        # Find the reference movie
        title_matches = self.df[self.df['title'].str.contains(movie_title, case=False, na=False)]
        
        if title_matches.empty:
            logger.warning(f"No movie found matching: {movie_title}")
            return []
        
        reference_movie = title_matches.iloc[0]
        movie_id = reference_movie['id']
        
        logger.info(f"Analyzing features for: {reference_movie['title']} ({reference_movie['release_year']})")
        
        # Get content-based recommendations (40% weight)
        content_recs = self.get_content_based_recommendations(movie_id, n_recommendations * 3)
        
        # Get genre-based recommendations (30% weight)
        genre_recs = self.get_diverse_genre_recommendations(
            reference_movie['genre_list_processed'], n_recommendations * 3
        )
        
        # Get cast/director based recommendations (30% weight)
        # Extract main director name from directors_clean (handle comma-separated names)
        directors_str = reference_movie.get('directors_clean', '')
        main_director = ''
        if directors_str and pd.notna(directors_str) and isinstance(directors_str, str):
            # Take the first director if multiple
            main_director = directors_str.split(',')[0].strip()
        
        cast_director_recs = []
        if main_director:
            cast_director_recs = self.get_movies_by_cast_or_director(
                main_director, n_recommendations * 2
            )
        
        # Combine all recommendations with weighted scoring
        all_recs = {}
        
        # Process content-based recommendations (highest weight for content similarity)
        for i, rec in enumerate(content_recs):
            movie_key = rec['id']
            base_score = rec.get('similarity_score', 0.5)
            position_bonus = (len(content_recs) - i) / len(content_recs)
            
            all_recs[movie_key] = {
                **rec,
                'enhanced_score': base_score * 0.5 + position_bonus * 0.2,
                'recommendation_type': 'content_similarity',
                'features_matched': ['plot', 'themes', 'keywords']
            }
        
        # Process genre-based recommendations
        for i, rec in enumerate(genre_recs):
            movie_key = rec['id']
            base_score = rec.get('similarity_score', 0.5)
            position_bonus = (len(genre_recs) - i) / len(genre_recs)
            
            if movie_key in all_recs:
                # Boost existing recommendations
                all_recs[movie_key]['enhanced_score'] += base_score * 0.3 + position_bonus * 0.1
                all_recs[movie_key]['recommendation_type'] = 'hybrid'
                all_recs[movie_key]['features_matched'].append('genres')
            else:
                all_recs[movie_key] = {
                    **rec,
                    'enhanced_score': base_score * 0.4 + position_bonus * 0.2,
                    'recommendation_type': 'genre_based',
                    'features_matched': ['genres']
                }
        
        # Process cast/director recommendations
        for i, rec in enumerate(cast_director_recs):
            movie_key = rec['id']
            # Lower base score for cast/director similarity
            base_score = 0.6  # Fixed moderate score
            position_bonus = (len(cast_director_recs) - i) / len(cast_director_recs)
            
            if movie_key in all_recs:
                # Boost existing recommendations
                all_recs[movie_key]['enhanced_score'] += base_score * 0.2 + position_bonus * 0.1
                all_recs[movie_key]['recommendation_type'] = 'hybrid'
                all_recs[movie_key]['features_matched'].append('cast/director')
            else:
                all_recs[movie_key] = {
                    **rec,
                    'enhanced_score': base_score * 0.3 + position_bonus * 0.2,
                    'recommendation_type': 'cast_director',
                    'features_matched': ['cast/director']
                }
        
        # Apply diversity constraints and sort
        recommendations = []
        used_titles = set()
        used_directors = set()
        used_years = set()
        
        # Sort by enhanced score
        sorted_candidates = sorted(all_recs.values(), key=lambda x: x['enhanced_score'], reverse=True)
        
        for candidate in sorted_candidates:
            if len(recommendations) >= n_recommendations:
                break
            
            title = candidate['title']
            director = candidate.get('directors', '')
            year = candidate.get('release_year')
            
            # Exclude the reference movie itself
            if candidate['id'] == movie_id:
                continue
            
            # Apply diversity constraints
            if title in used_titles:
                continue
            if director in used_directors and director != '':
                continue
            if year in used_years and len([y for y in used_years if y == year]) >= 2:
                continue
            
            # Add to final recommendations
            final_rec = candidate.copy()
            final_rec['hybrid_score'] = round(candidate['enhanced_score'], 3)
            final_rec['features_explanation'] = ', '.join(candidate['features_matched'])
            
            recommendations.append(final_rec)
            
            used_titles.add(title)
            if director != '':
                used_directors.add(director)
            used_years.add(year)
        
        logger.info(f"Generated {len(recommendations)} enhanced recommendations with multi-feature analysis")
        return recommendations


if __name__ == "__main__":
    # Example usage
    engine = MovieRecommendationEngine('data/processed/processed_movies.csv')
    
    # Test content-based recommendations
    print("Content-based recommendations for Avatar (ID: 19995):")
    recommendations = engine.get_content_based_recommendations(19995, 5)
    for rec in recommendations:
        print(f"- {rec['title']} ({rec['release_year']}) - Similarity: {rec['similarity_score']:.3f}")
    
    print("\nTop-rated Action movies:")
    top_action = engine.get_top_rated_movies('Action', min_votes=500, n_recommendations=5)
    for movie in top_action:
        print(f"- {movie['title']} ({movie['release_year']}) - Rating: {movie['vote_average']}")
    
    print("\nGenre-based recommendations for Science Fiction:")
    genre_recs = engine.get_genre_based_recommendations(['Science Fiction'], 5)
    for rec in genre_recs:
        print(f"- {rec['title']} ({rec['release_year']}) - Rating Score: {rec['rating_score']:.2f}")
    
    print(f"\nAvailable genres: {engine.get_available_genres()[:10]}...")  # Show first 10
