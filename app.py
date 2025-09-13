"""
Movie Recommendation System - Streamlit Application
A comprehensive movie discovery and recommendation platform using ML and AI.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import logging
from typing import Dict, List, Optional
import sys
import os

# Add project directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src', 'models'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'src', 'utils'))

from recommendation_engine import MovieRecommendationEngine
from llm_recommender import LLMMovieRecommender
from config import PROCESSED_DATA_PATH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure Streamlit page
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon=":movie_camera:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2c3e50;
        margin: 1rem 0;
    }
    .movie-card {
        background: transparent;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .metric-card {
        background: transparent;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        color: white;
    }
    .dataset-overview {
        color: white;
    }
    .tech-stack {
        color: white;
    }
    .alt-recommendations {
        color: white;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and cache the movie dataset."""
    try:
        df = pd.read_csv(PROCESSED_DATA_PATH)
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

@st.cache_resource
def initialize_engines():
    """Initialize and cache the recommendation engines."""
    try:
        base_engine = MovieRecommendationEngine(PROCESSED_DATA_PATH)
        llm_engine = LLMMovieRecommender(base_engine)
        return base_engine, llm_engine
    except Exception as e:
        st.error(f"Error initializing engines: {e}")
        return None, None

# Clear cache when model changes - force refresh
def clear_cache_and_reinitialize():
    """Clear Streamlit cache and reinitialize engines."""
    st.cache_resource.clear()
    return initialize_engines()

def display_movie_card(movie_data: Dict, show_similarity: bool = False):
    """Display a movie in a card format."""
    with st.container():
        st.markdown('<div class="movie-card">', unsafe_allow_html=True)
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.markdown(f"**{movie_data.get('title', 'Unknown Title')}**")
            
            # Movie details
            details = []
            if movie_data.get('release_year'):
                details.append(f"{movie_data['release_year']}")
            if movie_data.get('vote_average') and movie_data['vote_average'] != -1:
                details.append(f"Rating: {movie_data['vote_average']:.1f}/10")
            if movie_data.get('runtime') and movie_data['runtime'] != -1:
                details.append(f"{movie_data['runtime']} min")
            
            if details:
                st.markdown(" | ".join(details))
            
            # Genres
            if movie_data.get('genres'):
                st.markdown(f"**Genres:** {movie_data['genres']}")
            
            # Directors
            if movie_data.get('directors'):
                st.markdown(f"**Director:** {movie_data['directors']}")
            
            # Cast
            if movie_data.get('cast'):
                st.markdown(f"**Cast:** {movie_data['cast']}")
            
            # Vote count
            if movie_data.get('vote_count') and movie_data['vote_count'] != -1:
                st.markdown(f"**Votes:** {movie_data['vote_count']:,}")
            
            # Overview
            if movie_data.get('overview'):
                overview = movie_data['overview']
                if len(overview) > 200:
                    overview = overview[:200] + "..."
                st.markdown(f"{overview}")
        
        with col2:
            if show_similarity and movie_data.get('similarity_score'):
                st.metric("Similarity", f"{movie_data['similarity_score']:.2f}")
            elif movie_data.get('personalization_score'):
                # Convert to percentage for LLM recommendations
                confidence_pct = movie_data['personalization_score'] * 100
                st.metric("AI Confidence", f"{confidence_pct:.0f}%")
            elif movie_data.get('hybrid_score'):
                # Show ML similarity score for ML recommendations
                st.metric("ML Similarity", f"{movie_data['hybrid_score']:.3f}")
            elif movie_data.get('rating_score'):
                # Fallback to composite rating score for other cases
                st.metric("Rating Score", f"{movie_data['rating_score']:.2f}")
        
        st.markdown('</div>', unsafe_allow_html=True)

def homepage():
    """Homepage tab content."""
    st.markdown('<h1 class="main-header">🎬 Movie Recommendation System</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    Welcome to my intelligent movie recommendation platform! This system combines advanced machine learning 
    and artificial intelligence to help you discover your next favorite movie.
    """)
    
    # Feature overview
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 🔍 Smart Search
        Filter movies by multiple criteria including:
        - **Genres** and **Keywords**
        - **Release Year** and **Rating**
        - **Runtime** and **Language**
        - **Director** and **Cast**
        """)
    
    with col2:
        st.markdown("""
        ### 🤖 ML Recommendations
        My machine learning engine provides:
        - **Genre-based** suggestions
        - **Content similarity** matching
        - **Related genre** discovery
        - **Top-rated** movie filtering
        """)
    
    with col3:
        st.markdown("""
        ### 🧠 AI Questionnaire
        Personalized recommendations through:
        - **10-question** preference survey
        - **Mistral AI** analysis
        - **Mood-based** suggestions
        - **Context-aware** filtering
        """)
    
    # System statistics
    df = load_data()
    if df is not None:
        st.markdown('<h2 class="section-header dataset-overview">📊 Dataset Overview</h2>', unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Total Movies", f"{len(df):,}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            year_range = f"{df['release_year'].min():.0f}-{df['release_year'].max():.0f}"
            st.metric("Year Range", year_range)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            unique_genres = len(df['primary_genre'].unique())
            st.metric("Unique Genres", unique_genres)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            avg_rating = df[df['vote_average'] != -1]['vote_average'].mean()
            st.metric("Avg Rating", f"{avg_rating:.1f}/10")
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Technology stack
    st.markdown('<h2 class="section-header tech-stack">⚙️ Technology Stack</h2>', unsafe_allow_html=True)
    
    tech_col1, tech_col2 = st.columns(2)
    
    with tech_col1:
        st.markdown("""
        <div class="tech-stack">
        <strong>Data Processing & ML:</strong><br>
        - Python & Pandas for data manipulation<br>
        - Scikit-learn for machine learning models<br>
        - TF-IDF vectorization for content analysis<br>
        - Cosine similarity for recommendations
        </div>
        """, unsafe_allow_html=True)
    
    with tech_col2:
        st.markdown("""
        <div class="tech-stack">
        <strong>AI & Visualization:</strong><br>
        - Mistral AI for personalized analysis<br>
        - Plotly for interactive visualizations<br>
        - Streamlit for web application<br>
        - OpenRouter API for LLM integration
        </div>
        """, unsafe_allow_html=True)

def filter_search():
    """Filter-based search tab content."""
    st.markdown('<h1 class="main-header">🔍 Advanced Movie Search</h1>', unsafe_allow_html=True)
    
    df = load_data()
    if df is None:
        st.error("Unable to load movie data.")
        return
    
    # Sidebar filters
    st.sidebar.markdown("### 🎛️ Search Filters")
    
    # Text search
    search_query = st.sidebar.text_input("🔍 Search by title or keywords:")
    
    # Cast/Director search
    person_search = st.sidebar.text_input("🎭 Search by actor or director:")
    
    # Genre filter - get all unique genres from the dataset
    all_genres = set()
    for genres_str in df['genres_clean'].dropna():
        if genres_str:
            genres_list = [g.strip() for g in genres_str.split(',')]
            all_genres.update(genres_list)
    all_genres = sorted([g for g in all_genres if g and g != ''])
    selected_genres = st.sidebar.multiselect("🎭 Genres:", all_genres)
    
    # Year range
    min_year = int(df['release_year'].min())
    max_year = int(df['release_year'].max())
    year_range = st.sidebar.slider("📅 Release Year Range:", min_year, max_year, (min_year, max_year))
    
    # Rating filter
    min_rating = st.sidebar.slider("⭐ Minimum Rating:", 0.0, 10.0, 0.0, 0.1)
    
    # Vote count filter
    min_votes = st.sidebar.number_input("🗳️ Minimum Vote Count:", min_value=0, max_value=10000, value=0, step=50)
    
    # Runtime filter
    runtime_filter = st.sidebar.selectbox("⏱️ Runtime:", 
        ["Any", "Short (< 90 min)", "Standard (90-120 min)", "Long (> 120 min)"])
    
    # Apply filters
    filtered_df = df.copy()
    
    # Text search filter
    if search_query:
        text_mask = (
            df['title'].str.contains(search_query, case=False, na=False) |
            df['overview'].str.contains(search_query, case=False, na=False) |
            df['keywords_clean'].str.contains(search_query, case=False, na=False)
        )
        filtered_df = filtered_df[text_mask]
    
    # Cast/Director search filter
    if person_search:
        person_mask = (
            df['top_cast_clean'].str.contains(person_search, case=False, na=False) |
            df['directors_clean'].str.contains(person_search, case=False, na=False)
        )
        filtered_df = filtered_df[person_mask]
    
    # Genre filter - check all genres, not just primary
    if selected_genres:
        # Check if any of the selected genres appear in the movie's genres
        genre_mask = filtered_df['genres_clean'].apply(
            lambda x: any(genre.lower() in x.lower() for genre in selected_genres) if pd.notna(x) and x else False
        )
        filtered_df = filtered_df[genre_mask]
    
    # Year filter
    filtered_df = filtered_df[
        (filtered_df['release_year'] >= year_range[0]) & 
        (filtered_df['release_year'] <= year_range[1])
    ]
    
    # Rating filter
    if min_rating > 0:
        filtered_df = filtered_df[
            (filtered_df['vote_average'] >= min_rating) & 
            (filtered_df['vote_average'] != -1)
        ]
    
    # Vote count filter
    if min_votes > 0:
        filtered_df = filtered_df[
            (filtered_df['vote_count'] >= min_votes) & 
            (filtered_df['vote_count'] != -1)
        ]
    
    # Runtime filter
    if runtime_filter != "Any":
        if runtime_filter == "Short (< 90 min)":
            filtered_df = filtered_df[(filtered_df['runtime'] < 90) & (filtered_df['runtime'] != -1)]
        elif runtime_filter == "Standard (90-120 min)":
            filtered_df = filtered_df[
                (filtered_df['runtime'] >= 90) & 
                (filtered_df['runtime'] <= 120) & 
                (filtered_df['runtime'] != -1)
            ]
        elif runtime_filter == "Long (> 120 min)":
            filtered_df = filtered_df[(filtered_df['runtime'] > 120) & (filtered_df['runtime'] != -1)]
    
    # Display results
    st.markdown(f"### 📋 Search Results: {len(filtered_df)} movies found")
    
    if len(filtered_df) == 0:
        st.warning("No movies match your search criteria. Try adjusting the filters.")
        return
    
    # Sort options
    sort_by = st.selectbox("📊 Sort by:", 
        ["Rating (High to Low)", "Rating (Low to High)", 
         "Release Year (Newest)", "Release Year (Oldest)", 
         "Title (A-Z)", "Title (Z-A)"])
    
    if sort_by == "Rating (High to Low)":
        filtered_df = filtered_df[filtered_df['vote_average'] != -1].sort_values('vote_average', ascending=False)
    elif sort_by == "Rating (Low to High)":
        filtered_df = filtered_df[filtered_df['vote_average'] != -1].sort_values('vote_average', ascending=True)
    elif sort_by == "Release Year (Newest)":
        filtered_df = filtered_df.sort_values('release_year', ascending=False)
    elif sort_by == "Release Year (Oldest)":
        filtered_df = filtered_df.sort_values('release_year', ascending=True)
    elif sort_by == "Title (A-Z)":
        filtered_df = filtered_df.sort_values('title', ascending=True)
    elif sort_by == "Title (Z-A)":
        filtered_df = filtered_df.sort_values('title', ascending=False)
    
    # Pagination
    movies_per_page = 10
    total_pages = (len(filtered_df) - 1) // movies_per_page + 1
    
    if total_pages > 1:
        page = st.selectbox(f"📄 Page (1-{total_pages}):", range(1, total_pages + 1))
        start_idx = (page - 1) * movies_per_page
        end_idx = start_idx + movies_per_page
        page_df = filtered_df.iloc[start_idx:end_idx]
    else:
        page_df = filtered_df.head(movies_per_page)
    
    # Display movies
    for _, movie in page_df.iterrows():
        movie_data = {
            'title': movie['title'],
            'release_year': movie['release_year'],
            'vote_average': movie['vote_average'],
            'runtime': movie['runtime'],
            'genres': movie['genres_clean'],
            'directors': movie['directors_clean'],
            'cast': movie['top_cast_clean'],
            'vote_count': movie['vote_count'],
            'overview': movie['overview']
        }
        display_movie_card(movie_data)

def ml_recommendations():
    """ML-based recommendations tab content."""
    st.markdown('<h1 class="main-header">🤖 ML Movie Recommendations</h1>', unsafe_allow_html=True)
    
    base_engine, _ = initialize_engines()
    if base_engine is None:
        st.error("Unable to initialize recommendation engine.")
        return
    
    # Movie-Based ML Recommendations (moved to top)
    st.markdown("### 🎬 Movie-Based ML Recommendations")
    st.markdown("""
    Search for any movie to get intelligent recommendations using our hybrid ML algorithm that combines 
    multiple features for comprehensive similarity analysis.
    """)
    
    with st.expander("🔍 How ML Scoring Works", expanded=False):
        st.markdown("""
        **Our ML algorithm calculates recommendations using:**
        
        **Content Similarity (50% weight):**
        - Plot descriptions and themes using TF-IDF vectorization
        - Keyword analysis and narrative elements
        - Cosine similarity between movie descriptions
        
        **Genre Relationships (30% weight):**
        - Genre proximity mapping (e.g., Action → Thriller, Drama → Romance)
        - Multi-genre movie analysis
        - Genre co-occurrence patterns
        
        **Cast & Director (20% weight):**
        - Shared actors between movies
        - Common directors and their styles
        - Creative team connections
        
        **Final Score Calculation:**
        ```
        ML Score = (Content × 0.5) + (Genre × 0.3) + (Cast/Director × 0.2) + Position Bonus
        ```
        
        **Note:** Due to our dataset size (~5K movies), genre relationships may be limited. 
        Larger datasets would improve accuracy significantly.
        """)
    
    movie_search = st.text_input("🔍 Enter movie title:", placeholder="e.g., The Shawshank Redemption, Avatar, Inception...")
    
    # Live suggestions when user types 3+ characters
    selected_movie = None
    if movie_search and len(movie_search.strip()) >= 3:
        # Search for movies using the enhanced search
        search_results = base_engine.search_movies_by_title(movie_search.strip(), 8)
        
        if search_results:
            # Create dropdown with movie suggestions
            movie_options = [f"{movie['title']} ({movie.get('release_year', 'Unknown')})" for movie in search_results]
            selected_option = st.selectbox(
                "Select a movie:", 
                [""] + movie_options,
                help="Choose from the suggestions below or continue typing to refine results"
            )
            
            if selected_option:
                # Find the selected movie from the search results
                for movie in search_results:
                    movie_title_year = f"{movie['title']} ({movie.get('release_year', 'Unknown')})"
                    if selected_option == movie_title_year:
                        selected_movie = movie
                        break
    
    st.markdown("---")
    
    if selected_movie:
        # Display selected movie info
        st.info(f"**Selected:** {selected_movie['title']} ({selected_movie.get('release_year', 'Unknown')})")
        top_match = selected_movie
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🤖 Get ML Recommendations", key="ml_recs", use_container_width=True):
                with st.spinner("🤖 Analyzing movie features and generating recommendations..."):
                    ml_recommendations = base_engine.get_enhanced_movie_recommendations(
                        top_match['title'], 8
                    )
                
                if ml_recommendations:
                    st.success(f"✨ Found {len(ml_recommendations)} recommendations based on **{top_match['title']}**")
                    st.markdown("*Based on: content similarity, genre relationships, cast, directors, and keywords*")
                    
                    for i, movie in enumerate(ml_recommendations, 1):
                        st.markdown(f"**#{i}** ({movie.get('recommendation_type', 'hybrid').title()} | Score: {movie.get('hybrid_score', 0):.3f})")
                        display_movie_card(movie, show_similarity=False)
                else:
                    st.warning("No recommendations found for this movie.")
        
        with col2:
            if st.button("🔍 Find Similar Movies", key="similar_movies", use_container_width=True):
                with st.spinner("🔍 Finding content-similar movies..."):
                    similar_movies = base_engine.get_content_based_recommendations(top_match['id'], 8)
                
                if similar_movies:
                    st.success(f"📋 Found {len(similar_movies)} similar movies")
                    st.markdown("*Based on: plot description, themes, keywords, and narrative elements*")
                    
                    for i, movie in enumerate(similar_movies, 1):
                        st.markdown(f"**#{i}** (Similarity: {movie.get('similarity_score', 0):.3f})")
                        display_movie_card(movie, show_similarity=True)
                else:
                    st.warning("No similar movies found.")
    elif movie_search and len(movie_search.strip()) >= 3:
        st.info("No movies found. Try different search terms or check spelling.")
    elif movie_search and len(movie_search.strip()) < 3:
        st.info("Type at least 3 characters to see movie suggestions...")
    
    # Genre Network Visualization
    st.markdown("### 🌐 Genre Relationship Network")
    st.markdown("Explore how different movie genres connect and relate to each other:")
    
    available_genres = base_engine.get_available_genres()
    selected_genre = st.selectbox("🎭 Choose a genre to explore:", [""] + available_genres)
    
    if selected_genre:
        similar_genres = base_engine.get_similar_genres(selected_genre, 8)
        
        if similar_genres:
            st.markdown(f"**Genres related to {selected_genre}:**")
            
            # Create a visual representation
            for i, genre_data in enumerate(similar_genres, 1):
                similarity = genre_data['similarity_score']
                # Create a simple bar visualization using Unicode
                bar_length = int(similarity * 20)
                bar = "█" * bar_length + "░" * (20 - bar_length)
                st.markdown(f"`{bar}` **{genre_data['genre']}** ({similarity:.3f})")
        else:
            st.info("No related genres found.")

def llm_questionnaire():
    """LLM questionnaire tab content."""
    st.markdown('<h1 class="main-header">🧠 AI-Powered Personalized Recommendations</h1>', unsafe_allow_html=True)
    
    _, llm_engine = clear_cache_and_reinitialize()
    if llm_engine is None:
        st.error("Unable to initialize LLM recommendation engine.")
        return
    
    st.markdown("""
    Answer a few questions about your movie preferences, and my AI will analyze your responses 
    to provide personalized recommendations tailored to your taste and current mood.
    """)
    
    # Initialize session state for questionnaire
    if 'questionnaire_responses' not in st.session_state:
        st.session_state.questionnaire_responses = {}
    
    # Get questionnaire structure
    questionnaire = llm_engine.create_questionnaire()
    
    st.markdown("### 📝 Movie Preference Questionnaire")
    
    # Create form for questionnaire
    with st.form("movie_questionnaire"):
        responses = {}
        
        for question in questionnaire["questions"]:
            st.markdown(f"**{question['question']}**")
            
            if question["type"] == "single_choice":
                response = st.radio(
                    "Select one option:",
                    question["options"],
                    key=question["id"],
                    label_visibility="collapsed"
                )
                responses[question["id"]] = response
                
            elif question["type"] == "multiple_choice":
                max_selections = question.get("max_selections", len(question["options"]))
                response = st.multiselect(
                    f"Select up to {max_selections} options:",
                    question["options"],
                    key=question["id"],
                    max_selections=max_selections
                )
                responses[question["id"]] = response
            
            st.markdown("---")
        
        submitted = st.form_submit_button("🎯 Get My Personalized Recommendations")
    
    if submitted:
        st.session_state.questionnaire_responses = responses
        
        # Parse responses and get recommendations
        preferences = llm_engine.parse_questionnaire_responses(responses)
        
        with st.spinner("🤖 AI is analyzing your preferences..."):
            try:
                recommendations = llm_engine.get_personalized_recommendations(preferences, n_recommendations=10)
                
                st.success("✨ Your personalized recommendations are ready!")
                
                # Display AI reasoning and explanation
                st.markdown("### 🧠 AI Analysis & Reasoning")
                
                # Show the LLM's rationale
                if "llm_reasoning" in recommendations:
                    with st.expander("🤖 View AI Reasoning Process", expanded=True):
                        st.markdown("**How the AI analyzed your preferences:**")
                        if recommendations["llm_reasoning"] == "Reasoning not available from this recommendation session.":
                            st.warning("AI reasoning not available - the API call failed and fallback recommendations were used.")
                            st.markdown("Check the debug information above for more details about the API issue.")
                        else:
                            st.write(recommendations["llm_reasoning"])
                
                # Display explanation
                st.markdown("### 🎯 Why These Movies?")
                st.info(recommendations["explanation"])
                
                # Display preferences used
                prefs = recommendations["preferences_used"]
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**🎭 Genres Considered:**")
                    st.write(", ".join(prefs["genres"][:5]))  # Show top 5
                
                with col2:
                    st.markdown("**⚙️ Filters Applied:**")
                    filters = prefs["filters_applied"]
                    st.write(f"Min Rating: {filters['min_rating']}")
                    if filters['era_filter'] != 'any':
                        st.write(f"Era: {filters['era_filter']}")
                
                # Display recommendations
                st.markdown("### 🎬 Your Personalized Movies")
                
                for i, movie in enumerate(recommendations["recommendations"], 1):
                    st.markdown(f"**#{i}**")
                    display_movie_card(movie)
                
            except Exception as e:
                st.error(f"Error generating recommendations: {e}")
                st.info("You can try again or check the other recommendation features.")

def data_visualizations():
    """Data visualization tab content."""
    st.markdown('<h1 class="main-header">📊 Data Analytics & Insights</h1>', unsafe_allow_html=True)
    
    df = load_data()
    if df is None:
        st.error("Unable to load movie data.")
        return
    
    # Data overview
    st.markdown("### 📈 Dataset Overview")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Movies", f"{len(df):,}")
    with col2:
        profitable_movies = df['is_profitable'].sum()
        st.metric("Profitable Movies", f"{profitable_movies:,}")
    with col3:
        avg_rating = df[df['vote_average'] != -1]['vote_average'].mean()
        st.metric("Average Rating", f"{avg_rating:.2f}/10")
    
    # Genre Distribution
    st.markdown("### 🎭 Genre Distribution")
    
    genre_counts = df['primary_genre'].value_counts().head(15)
    fig_genres = px.bar(
        x=genre_counts.values,
        y=genre_counts.index,
        orientation='h',
        title="Top 15 Movie Genres",
        labels={'x': 'Number of Movies', 'y': 'Genre'}
    )
    fig_genres.update_layout(height=500, yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig_genres, use_container_width=True)
    
    # Movies by Release Year
    st.markdown("### 📅 Movies by Release Year")
    
    # Group by decade for better visualization
    df['decade'] = (df['release_year'] // 10) * 10
    decade_counts = df.groupby('decade').size().reset_index(name='count')
    
    fig_years = px.bar(
        decade_counts,
        x='decade',
        y='count',
        title="Number of Movies by Decade",
        labels={'decade': 'Decade', 'count': 'Number of Movies'}
    )
    fig_years.update_layout(height=400)
    st.plotly_chart(fig_years, use_container_width=True)
    
    # Rating Analysis
    st.markdown("### ⭐ Rating Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Rating distribution
        rating_data = df[df['vote_average'] != -1]['vote_average']
        fig_rating_dist = px.histogram(
            rating_data,
            nbins=20,
            title="Distribution of Movie Ratings",
            labels={'value': 'Rating', 'count': 'Number of Movies'}
        )
        fig_rating_dist.update_layout(height=400)
        st.plotly_chart(fig_rating_dist, use_container_width=True)
    
    with col2:
        # Average rating by genre
        genre_ratings = df[df['vote_average'] != -1].groupby('primary_genre')['vote_average'].mean().sort_values(ascending=False).head(10)
        fig_genre_ratings = px.bar(
            x=genre_ratings.values,
            y=genre_ratings.index,
            orientation='h',
            title="Average Rating by Genre (Top 10)",
            labels={'x': 'Average Rating', 'y': 'Genre'}
        )
        fig_genre_ratings.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_genre_ratings, use_container_width=True)
    
    # ML-Related Visualizations
    st.markdown("### 🤖 ML Model Insights")
    
    # Initialize engine for genre similarity data
    base_engine, _ = initialize_engines()
    if base_engine is not None:
        # Genre similarity heatmap
        st.markdown("#### 🔗 Genre Similarity Network")
        
        selected_genre_viz = st.selectbox("Select a genre to see its relationships:", 
                                         base_engine.get_available_genres())
        
        if selected_genre_viz:
            similar_genres = base_engine.get_similar_genres(selected_genre_viz, 8)
            
            if similar_genres:
                # Create network visualization
                genres = [selected_genre_viz] + [g['genre'] for g in similar_genres]
                similarities = [1.0] + [g['similarity_score'] for g in similar_genres]
                
                fig_network = px.bar(
                    x=similarities,
                    y=genres,
                    orientation='h',
                    title=f"Genres Similar to {selected_genre_viz}",
                    labels={'x': 'Similarity Score', 'y': 'Genre'},
                    color=similarities,
                    color_continuous_scale='viridis'
                )
                fig_network.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig_network, use_container_width=True)
    
    # Revenue vs Budget Analysis
    st.markdown("### 💰 Financial Performance")
    
    # Filter data for meaningful analysis
    financial_data = df[(df['budget'] > 0) & (df['revenue'] > 0) & (df['budget'] != -1) & (df['revenue'] != -1)]
    
    if len(financial_data) > 100:
        fig_financial = px.scatter(
            financial_data.sample(1000),  # Sample for performance
            x='budget',
            y='revenue',
            color='vote_average',
            title="Budget vs Revenue (Sample of 1000 movies)",
            labels={'budget': 'Budget ($)', 'revenue': 'Revenue ($)', 'vote_average': 'Rating'},
            hover_data=['title']
        )
        fig_financial.update_layout(height=500)
        st.plotly_chart(fig_financial, use_container_width=True)
    
    # Summary Statistics
    st.markdown("### 📋 Summary Statistics")
    
    numeric_columns = ['vote_average', 'vote_count', 'popularity', 'runtime', 'budget', 'revenue']
    summary_stats = df[numeric_columns].describe()
    
    # Filter out -1 values for display
    display_stats = summary_stats.copy()
    for col in numeric_columns:
        mask = df[col] != -1
        if mask.any():
            display_stats[col] = df[mask][col].describe()
    
    st.dataframe(display_stats.round(2))

def main():
    """Main application function."""
    # App title and navigation
    st.sidebar.markdown("# 🎬 Movie Recommender")
    st.sidebar.markdown("---")
    
    # Initialize session state for navigation
    if 'current_tab' not in st.session_state:
        st.session_state.current_tab = "🏠 Homepage"
    
    # Tab selection with clickable buttons
    tab_options = [
            "🏠 Homepage", 
            "🔍 Filter Search", 
            "🤖 ML Recommendations", 
            "🧠 AI Questionnaire", 
            "📊 Data Analytics"
        ]
    
    st.sidebar.markdown("### Navigate to:")
    for tab_option in tab_options:
        if st.sidebar.button(tab_option, key=f"nav_{tab_option}", use_container_width=True):
            st.session_state.current_tab = tab_option
    
    tab = st.session_state.current_tab
    
    # Route to appropriate function
    if tab == "🏠 Homepage":
        homepage()
    elif tab == "🔍 Filter Search":
        filter_search()
    elif tab == "🤖 ML Recommendations":
        ml_recommendations()
    elif tab == "🧠 AI Questionnaire":
        llm_questionnaire()
    elif tab == "📊 Data Analytics":
        data_visualizations()

if __name__ == "__main__":
    main()