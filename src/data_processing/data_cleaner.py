"""
Data cleaning and preprocessing module for movie recommendation system.
Handles loading, cleaning, and merging of TMDB movie and credits datasets.
"""

import pandas as pd
import numpy as np
import json
import re
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCleaner:
    """
    Comprehensive data cleaning and preprocessing class for movie datasets.
    """
    
    def __init__(self, movies_path: str, credits_path: str):
        """
        Initialize DataCleaner with file paths.
        
        Args:
            movies_path: Path to movies CSV file
            credits_path: Path to credits CSV file
        """
        self.movies_path = movies_path
        self.credits_path = credits_path
        self.movies_df = None
        self.credits_df = None
        self.combined_df = None
        
    def load_data(self) -> None:
        """Load movie and credits datasets."""
        try:
            logger.info("Loading datasets...")
            self.movies_df = pd.read_csv(self.movies_path)
            self.credits_df = pd.read_csv(self.credits_path)
            logger.info(f"Movies dataset shape: {self.movies_df.shape}")
            logger.info(f"Credits dataset shape: {self.credits_df.shape}")
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def parse_json_column(self, df: pd.DataFrame, column: str, key: str = 'name') -> pd.Series:
        """
        Parse JSON string column and extract specific key values.
        
        Args:
            df: DataFrame containing the column
            column: Column name to parse
            key: Key to extract from JSON objects
            
        Returns:
            Series with extracted values as lists
        """
        def extract_values(json_str):
            if pd.isna(json_str) or json_str == '[]':
                return []
            try:
                data = json.loads(json_str.replace("'", '"'))
                return [item[key] for item in data if key in item]
            except (json.JSONDecodeError, TypeError, KeyError):
                return []
        
        return df[column].apply(extract_values)
    
    def clean_movies_data(self) -> pd.DataFrame:
        """
        Clean and preprocess movies dataset.
        
        Returns:
            Cleaned movies DataFrame
        """
        logger.info("Cleaning movies dataset...")
        df = self.movies_df.copy()
        
        # Convert release_date to datetime
        df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
        df['release_year'] = df['release_date'].dt.year
        
        # Parse JSON columns to lists first
        df['genres_list'] = self.parse_json_column(df, 'genres')
        df['keywords_list'] = self.parse_json_column(df, 'keywords')
        df['production_companies_list'] = self.parse_json_column(df, 'production_companies')
        df['production_countries_list'] = self.parse_json_column(df, 'production_countries')
        df['spoken_languages_list'] = self.parse_json_column(df, 'spoken_languages')
        
        # Create comma-separated string versions for ML processing
        df['genres_clean'] = df['genres_list'].apply(
            lambda x: ', '.join(x) if isinstance(x, list) and x else ''
        )
        df['keywords_clean'] = df['keywords_list'].apply(
            lambda x: ', '.join(x) if isinstance(x, list) and x else ''
        )
        df['production_companies_clean'] = df['production_companies_list'].apply(
            lambda x: ', '.join(x) if isinstance(x, list) and x else ''
        )
        df['production_countries_clean'] = df['production_countries_list'].apply(
            lambda x: ', '.join(x) if isinstance(x, list) and x else ''
        )
        df['spoken_languages_clean'] = df['spoken_languages_list'].apply(
            lambda x: ', '.join(x) if isinstance(x, list) and x else ''
        )
        
        # Create primary genre (empty string for missing)
        df['primary_genre'] = df['genres_list'].apply(lambda x: x[0] if x else '')
        
        # Clean numeric columns
        numeric_columns = ['budget', 'revenue', 'runtime', 'vote_average', 'vote_count', 'popularity']
        for col in numeric_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Calculate profit and ROI
        df['profit'] = df['revenue'] - df['budget']
        df['roi'] = np.where(df['budget'] > 0, df['profit'] / df['budget'], 0)
        
        # Clean text columns
        df['title'] = df['title'].str.strip()
        df['original_title'] = df['original_title'].str.strip()
        df['overview'] = df['overview'].fillna('').str.strip()
        
        # Create decade feature
        df['decade'] = (df['release_year'] // 10) * 10
        
        # Handle missing values with ML-friendly approaches
        # Use -1 for missing numerical values to distinguish from 0
        df['budget'] = df['budget'].fillna(-1)
        df['revenue'] = df['revenue'].fillna(-1)
        df['runtime'] = df['runtime'].fillna(-1)  # Keep as -1 for missing, median imputation in ML pipeline
        df['vote_average'] = df['vote_average'].fillna(-1)  # Keep as -1 for missing
        df['vote_count'] = df['vote_count'].fillna(-1)
        df['popularity'] = df['popularity'].fillna(-1)
        
        logger.info(f"Movies dataset cleaned. Shape: {df.shape}")
        return df
    
    def clean_credits_data(self) -> pd.DataFrame:
        """
        Clean and preprocess credits dataset.
        
        Returns:
            Cleaned credits DataFrame
        """
        logger.info("Cleaning credits dataset...")
        df = self.credits_df.copy()
        
        # Parse cast and crew JSON columns
        df['cast_list'] = self.parse_json_column(df, 'cast')
        df['crew_list'] = self.parse_json_column(df, 'crew')
        
        # Extract specific roles
        def extract_directors(crew_str):
            if pd.isna(crew_str) or crew_str == '[]':
                return []
            try:
                crew_data = json.loads(crew_str.replace("'", '"'))
                return [person['name'] for person in crew_data if person.get('job') == 'Director']
            except (json.JSONDecodeError, TypeError, KeyError):
                return []
        
        def extract_top_cast(cast_str, n=5):
            if pd.isna(cast_str) or cast_str == '[]':
                return []
            try:
                cast_data = json.loads(cast_str.replace("'", '"'))
                sorted_cast = sorted(cast_data, key=lambda x: x.get('order', 999))
                return [person['name'] for person in sorted_cast[:n]]
            except (json.JSONDecodeError, TypeError, KeyError):
                return []
        
        df['directors'] = df['crew'].apply(extract_directors)
        df['top_cast'] = df['cast'].apply(extract_top_cast)
        df['primary_director'] = df['directors'].apply(lambda x: x[0] if x else '')
        
        # Create clean string versions for cast and crew
        df['directors_clean'] = df['directors'].apply(
            lambda x: ', '.join(x) if isinstance(x, list) and x else ''
        )
        df['top_cast_clean'] = df['top_cast'].apply(
            lambda x: ', '.join(x) if isinstance(x, list) and x else ''
        )
        
        # Clean title
        df['title'] = df['title'].str.strip()
        
        logger.info(f"Credits dataset cleaned. Shape: {df.shape}")
        return df
    
    def merge_datasets(self, movies_clean: pd.DataFrame, credits_clean: pd.DataFrame) -> pd.DataFrame:
        """
        Merge movies and credits datasets.
        
        Args:
            movies_clean: Cleaned movies DataFrame
            credits_clean: Cleaned credits DataFrame
            
        Returns:
            Merged DataFrame
        """
        logger.info("Merging datasets...")
        
        # Primary merge on movie_id
        merged = movies_clean.merge(
            credits_clean[['movie_id', 'cast_list', 'crew_list', 'directors', 'top_cast', 'primary_director', 
                          'directors_clean', 'top_cast_clean']],
            left_on='id',
            right_on='movie_id',
            how='left'
        )
        
        # Secondary merge on title for unmatched records
        unmatched_movies = merged[merged['movie_id'].isna()]
        if not unmatched_movies.empty:
            title_merge = unmatched_movies.drop(columns=['movie_id', 'cast_list', 'crew_list', 'directors', 'top_cast', 'primary_director', 'directors_clean', 'top_cast_clean'])
            title_merge = title_merge.merge(
                credits_clean[['title', 'cast_list', 'crew_list', 'directors', 'top_cast', 'primary_director', 'directors_clean', 'top_cast_clean']],
                on='title',
                how='left'
            )
            title_merge['movie_id'] = title_merge['id']
            
            # Combine matched and title-merged records
            matched_movies = merged[merged['movie_id'].notna()]
            merged = pd.concat([matched_movies, title_merge], ignore_index=True)
        
        # Fill missing cast/crew information with empty lists
        merged['cast_list'] = merged['cast_list'].apply(lambda x: x if isinstance(x, list) else [])
        merged['crew_list'] = merged['crew_list'].apply(lambda x: x if isinstance(x, list) else [])
        merged['directors'] = merged['directors'].apply(lambda x: x if isinstance(x, list) else [])
        merged['top_cast'] = merged['top_cast'].apply(lambda x: x if isinstance(x, list) else [])
        merged['primary_director'] = merged['primary_director'].fillna('')
        
        # Fill missing clean string versions
        merged['directors_clean'] = merged['directors_clean'].fillna('')
        merged['top_cast_clean'] = merged['top_cast_clean'].fillna('')
        
        logger.info(f"Datasets merged. Final shape: {merged.shape}")
        return merged
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create additional features for modeling.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with additional features
        """
        logger.info("Creating additional features...")
        
        # Cast and crew count features
        df['cast_count'] = df['cast_list'].apply(len)
        df['crew_count'] = df['crew_list'].apply(len)
        df['director_count'] = df['directors'].apply(len)
        
        # Genre count
        df['genre_count'] = df['genres_list'].apply(len)
        
        # Success metrics
        df['is_profitable'] = (df['profit'] > 0).astype(int)
        df['is_blockbuster'] = (df['revenue'] > df['revenue'].quantile(0.9)).astype(int)
        df['is_critical_success'] = (df['vote_average'] > df['vote_average'].quantile(0.75)).astype(int)
        
        # Content features
        df['has_overview'] = (df['overview'] != '').astype(int)
        df['overview_length'] = df['overview'].str.len()
        
        # Budget categories
        df['budget_category'] = pd.cut(
            df['budget'], 
            bins=[0, 1000000, 10000000, 50000000, float('inf')],
            labels=['Low', 'Medium', 'High', 'Blockbuster']
        )
        
        # Runtime categories
        df['runtime_category'] = pd.cut(
            df['runtime'],
            bins=[0, 90, 120, 150, float('inf')],
            labels=['Short', 'Medium', 'Long', 'Very Long']
        )
        
        # Add ML-specific features
        df = self.create_ml_features(df)
        
        logger.info("Additional features created")
        return df
    
    def create_ml_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create ML-specific features for better model performance.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with ML-specific features
        """
        # Text features for embeddings
        df['combined_text'] = (
            df['title'].fillna('') + ' ' +
            df['overview'].fillna('') + ' ' +
            df['tagline'].fillna('')
        ).str.strip()
        
        # Genre encoding for ML
        df['genre_encoding'] = df['genres_list'].apply(
            lambda x: '|'.join(x) if isinstance(x, list) and x else ''
        )
        
        # Keywords encoding
        df['keywords_encoding'] = df['keywords_list'].apply(
            lambda x: '|'.join(x[:10]) if isinstance(x, list) and x else ''  # Top 10 keywords
        )
        
        # Cast encoding (top 5 cast members)
        df['cast_encoding'] = df['top_cast'].apply(
            lambda x: '|'.join(x) if isinstance(x, list) and x else ''
        )
        
        # Director encoding
        df['director_encoding'] = df['directors'].apply(
            lambda x: '|'.join(x) if isinstance(x, list) and x else ''
        )
        
        # Missing data indicators (useful for ML models)
        df['has_budget'] = (df['budget'] != -1).astype(int)
        df['has_revenue'] = (df['revenue'] != -1).astype(int)
        df['has_runtime'] = (df['runtime'] != -1).astype(int)
        df['has_votes'] = (df['vote_count'] != -1).astype(int)
        
        # Categorical features for one-hot encoding
        df['language_main'] = df['original_language'].fillna('unknown')
        df['status_clean'] = df['status'].fillna('unknown')
        
        return df
    
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove duplicate movies based on title and release year.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame without duplicates
        """
        logger.info("Removing duplicates...")
        initial_count = len(df)
        
        # Convert list columns to strings for duplicate detection
        list_columns = ['genres_list', 'keywords_list', 'production_companies_list', 
                       'production_countries_list', 'spoken_languages_list', 'cast_list', 
                       'crew_list', 'directors', 'top_cast']
        
        # Create a copy with string representations for duplicate detection
        df_for_dup_check = df.copy()
        for col in list_columns:
            if col in df_for_dup_check.columns:
                df_for_dup_check[col] = df_for_dup_check[col].astype(str)
        
        # Remove exact duplicates using string representations
        duplicate_mask = df_for_dup_check.duplicated()
        df = df[~duplicate_mask]
        
        # Remove duplicates based on title and release year, keeping the one with more information
        df['info_score'] = (
            df['has_overview'] + 
            (df['cast_count'] > 0).astype(int) + 
            (df['budget'] > 0).astype(int) + 
            (df['revenue'] > 0).astype(int)
        )
        
        df = df.sort_values(['title', 'release_year', 'info_score'], ascending=[True, True, False])
        df = df.drop_duplicates(subset=['title', 'release_year'], keep='first')
        df = df.drop(columns=['info_score'])
        
        final_count = len(df)
        logger.info(f"Removed {initial_count - final_count} duplicates. Final count: {final_count}")
        
        return df
    
    def process_all(self) -> pd.DataFrame:
        """
        Execute complete data cleaning pipeline.
        
        Returns:
            Final cleaned and processed DataFrame
        """
        logger.info("Starting complete data processing pipeline...")
        
        # Load data
        self.load_data()
        
        # Clean individual datasets
        movies_clean = self.clean_movies_data()
        credits_clean = self.clean_credits_data()
        
        # Merge datasets
        combined = self.merge_datasets(movies_clean, credits_clean)
        
        # Create features
        combined = self.create_features(combined)
        
        # Remove duplicates
        combined = self.remove_duplicates(combined)
        
        # Drop unnecessary columns
        combined = self.drop_unused_columns(combined)
        
        # Final cleanup
        combined = combined.reset_index(drop=True)
        
        self.combined_df = combined
        logger.info("Data processing pipeline completed successfully")
        
        return combined
    
    def drop_unused_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop raw JSON columns and other unnecessary columns for final dataset.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with unnecessary columns removed
        """
        logger.info("Dropping unnecessary columns...")
        
        # Columns to drop (raw JSON, redundant, or not needed for ML)
        columns_to_drop = [
            'genres',  # Raw JSON - we have genres_clean and genres_list
            'keywords',  # Raw JSON - we have keywords_clean and keywords_list
            'production_companies',  # Raw JSON - we have production_companies_clean
            'production_countries',  # Raw JSON - we have production_countries_clean
            'spoken_languages',  # Raw JSON - we have spoken_languages_clean
            'cast',  # Raw JSON from credits - we have cast_list and top_cast_clean
            'crew',  # Raw JSON from credits - we have crew_list and directors_clean
            'homepage',  # Not useful for recommendations
            'status',  # Mostly 'Released', not useful for recommendations
            'tagline',  # Already included in combined_text
            'movie_id',  # Redundant with id
            'genre_encoding',  # Redundant with genres_clean
            'keywords_encoding',  # Redundant with keywords_clean
            'cast_encoding',  # Redundant with top_cast_clean
            'director_encoding'  # Redundant with directors_clean
        ]
        
        # Only drop columns that exist in the dataframe
        existing_columns_to_drop = [col for col in columns_to_drop if col in df.columns]
        
        df_cleaned = df.drop(columns=existing_columns_to_drop)
        
        logger.info(f"Dropped {len(existing_columns_to_drop)} columns. New shape: {df_cleaned.shape}")
        logger.info(f"Remaining columns: {len(df_cleaned.columns)}")
        
        return df_cleaned
    
    def save_processed_data(self, output_path: str) -> None:
        """
        Save processed data to CSV file.
        
        Args:
            output_path: Path to save the processed data
        """
        if self.combined_df is not None:
            self.combined_df.to_csv(output_path, index=False)
            logger.info(f"Processed data saved to {output_path}")
        else:
            logger.error("No processed data to save. Run process_all() first.")
    
    def get_data_summary(self) -> Dict:
        """
        Get summary statistics of processed data.
        
        Returns:
            Dictionary with data summary
        """
        if self.combined_df is None:
            return {}
        
        df = self.combined_df
        
        summary = {
            'total_movies': len(df),
            'date_range': f"{df['release_year'].min()} - {df['release_year'].max()}",
            'genres': df['primary_genre'].value_counts().to_dict(),
            'missing_data': df.isnull().sum().to_dict(),
            'numeric_stats': df.describe().to_dict(),
            'profitable_movies': df['is_profitable'].sum(),
            'blockbusters': df['is_blockbuster'].sum(),
            'critical_successes': df['is_critical_success'].sum()
        }
        
        return summary


if __name__ == "__main__":
    # Example usage
    cleaner = DataCleaner('data/raw/tmdb_5000_movies.csv', 'data/raw/tmdb_5000_credits.csv')
    processed_data = cleaner.process_all()
    cleaner.save_processed_data('data/processed/processed_movies.csv')
    
    # Print summary
    summary = cleaner.get_data_summary()
    print("\nData Processing Summary:")
    print(f"Total movies: {summary['total_movies']}")
    print(f"Date range: {summary['date_range']}")
    print(f"Top genres: {dict(list(summary['genres'].items())[:5])}")
