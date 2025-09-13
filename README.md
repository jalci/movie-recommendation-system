# Movie Recommendation System

A basic movie discovery and recommendation platform combining machine learning, artificial intelligence, and interactive data analytics.

## Project Overview

This capstone project demonstrates end-to-end data science workflow, from raw data processing to production-ready web application. Built with Python, Scikit-learn, and Streamlit, it features multiple recommendation algorithms, AI-powered personalization, and comprehensive data analytics.

**Dataset**: TMDB 5000 Movies (4,803 movies spanning 1916-2017)  
**Technology Stack**: Python, Scikit-learn, Streamlit, Mistral AI, Plotly

### Dataset Characteristics & Limitations

**Size Considerations:**
- Working with ~5K movies provides good demonstration capabilities
- Larger datasets (50K+ movies) would significantly improve ML accuracy
- Genre relationships may be limited due to dataset size
- Production systems benefit from extensive movie catalogs

**Data Quality:**
- ~15% movies have incomplete cast information
- Some older films missing director data
- Plot descriptions vary in detail and completeness
- Budget/revenue gaps for independent films
- Language field inconsistencies across entries

## Core Features

### **Smart Movie Search**
- **Advanced Filtering**: Title, keywords, cast, director search
- **Multiple Criteria**: Genre, year range, rating, vote count, runtime
- **Enhanced Display**: Movie cards with cast, directors, vote count, and ratings
- **Pagination**: Organized results with 10 movies per page

### **Advanced ML Recommendations**
- **Movie-Based ML System**: Primary recommendation engine with hybrid approach
- **Multi-Component Analysis**: Content similarity (50%) + Genre relationships (30%) + Cast/Director (20%)
- **Enhanced Features**:
  - TF-IDF vectorization with cosine similarity for content analysis
  - Genre proximity mapping with co-occurrence patterns
  - Cast and director connection analysis
  - Automatic exclusion of searched movie
  - Diversity constraints (unique directors, temporal diversity)
- **Dual Modes**: 
  - ML Recommendations (hybrid multi-feature analysis)
  - Similar Movies (pure content-based similarity)
- **Genre Network Visualization**: Interactive genre relationship explorer
- **Transparent Scoring**: Detailed explanations of ML algorithm components

### **AI Questionnaire**
- **10-Question Survey**: Comprehensive preference analysis including rating preferences
- **Mistral AI Integration**: Intelligent recommendation generation with transparent reasoning
- **Context-Aware**: Mood and situation-based suggestions

### **Data Analytics Dashboard**
- **Interactive Visualizations**: Genre distribution, rating analysis, financial insights
- **ML Model Insights**: Genre similarity networks and relationships

## Technical Architecture

### Project Structure
```
movie-recommendation-system/
├── app.py                      # Main Streamlit application
├── run_app.py                  # Application launcher
├── data/
│   ├── raw/                    # Original dataset
│   │   ├── tmdb_5000_movies.csv
│   │   └── tmdb_5000_credits.csv
│   └── processed/              # Cleaned data
│       └── processed_movies.csv
├── src/
│   ├── data_processing/        # Data cleaning and processing
│   │   ├── data_cleaner.py
│   ├── models/                 # ML models and recommendation engines
│   │   ├── recommendation_engine.py
│   │   └── llm_recommender.py
│   └── utils/                  # Configuration and utilities
│       └── config.py
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

### Data Processing Pipeline
1. **JSON Parsing**: Complex nested metadata extraction
2. **Feature Engineering**: 50+ ML-optimized features
3. **Missing Value Handling**: Strategic approach with -1/empty string markers
4. **Data Integration**: Intelligent movie-credits merging
5. **Quality Assurance**: Duplicate removal and validation

## Installation & Setup

### Prerequisites
```bash
# Install Python dependencies
pip install -r requirements.txt
```

### Quick Start
```bash
# Launch the application
python run_app.py

# Or run directly with Streamlit
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

### Configuration
- **Development**: Uses hardcoded API keys for demonstration
- **Production**: Configure environment variables in `.env` file
- **API Setup**: OpenRouter API key required for AI questionnaire feature

## Machine Learning Algorithms

### 1. Content-Based Filtering
```python
# TF-IDF vectorization for content similarity
features = overview + genres + keywords + directors + cast
tfidf_matrix = TfidfVectorizer(max_features=5000, stop_words='english')
similarity = cosine_similarity(tfidf_matrix)
```

### 2. Enhanced Genre Proximity System
```python
# Similarity-based recommendations with diversity constraints
target_vector = create_genre_vector(selected_genres)
similarity_scores = calculate_cosine_similarity(movie_vectors, target_vector)
combined_score = similarity * 0.7 + normalized_rating * 0.3
apply_diversity_constraints(recommendations)
```

### 3. Movie-Based ML Recommendations
- **Streamlined Interface**: Direct search → Auto-detect → Recommend
- **Multi-Component Analysis**: Content similarity (50%) + Genre relationships (30%) + Cast/Director (20%)
- **Enhanced Features**:
  - TF-IDF vectorization with cosine similarity for content analysis
  - Genre proximity mapping with co-occurrence patterns
  - Cast and director connection analysis
  - Automatic exclusion of searched movie
  - Diversity constraints (unique directors, temporal diversity)
- **Dual Modes**: 
  - ML Recommendations (hybrid multi-feature analysis)
  - Similar Movies (pure content-based similarity)
- **Genre Network Visualization**: Interactive genre relationship explorer

### 4. Hybrid Scoring System
```python
# Multi-factor recommendation scoring
rating_score = (vote_average * 0.7 + 
                log(vote_count) * 0.2 + 
                popularity * 0.1)
```

## AI Integration

### Mistral AI Implementation
- **Model**: `mistralai/mistral-7b-instruct:free`
- **Capabilities**: Natural language preference analysis
- **Features**: Context-aware recommendation generation with transparent reasoning
- **Reliability**: Fallback system ensures 100% availability

### Questionnaire System
- **10 Comprehensive Questions**: Genre preferences, mood, era, content type, rating preferences
- **Multi-Choice Support**: Single and multiple selection options
- **Intelligent Parsing**: Preference extraction and analysis
- **Personalized Results**: Tailored recommendations with detailed AI reasoning