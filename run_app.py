"""
Script to run the Streamlit Movie Recommendation System.
"""

import subprocess
import sys
import os

def main():
    """Run the Streamlit application."""
    print("Starting Movie Recommendation System...")
    print("Make sure you're in the project directory")
    print("The app will open in your default browser")
    print("Press Ctrl+C to stop the server")
    print("-" * 50)
    
    try:
        # Run streamlit
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"], check=True)
    except KeyboardInterrupt:
        print("\nShutting down the server...")
    except subprocess.CalledProcessError as e:
        print(f"Error running Streamlit: {e}")
        print("Make sure Streamlit is installed: pip install streamlit")
    except Exception as e:
        print(f"Unexpected error: {e}")

if __name__ == "__main__":
    main()
ess