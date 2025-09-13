"""
Configuration settings for the Movie Recommendation System.
"""

import os

# API Configuration
OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY')

OPENROUTER_BASE_URL = os.getenv('OPENROUTER_BASE_URL', 'https://openrouter.ai/api/v1')

# Model Configuration
LLM_MODEL = os.getenv('LLM_MODEL', 'mistralai/mistral-7b-instruct:free')

LLM_MAX_TOKENS = int(os.getenv('LLM_MAX_TOKENS', '1000'))

LLM_TEMPERATURE = float(os.getenv('LLM_TEMPERATURE', '0.7'))

# Application Configuration
APP_NAME = os.getenv('APP_NAME', 'Movie Recommendation System')

DEBUG_MODE = os.getenv('DEBUG_MODE', 'True').lower() == 'true'

# Data Paths
RAW_DATA_PATH = "data/raw/"
PROCESSED_DATA_PATH = "data/processed/processed_movies.csv"
