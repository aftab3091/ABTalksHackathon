import os
import sys

# Ensure ABTalksHackathon subfolder is in sys.path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
subfolder = os.path.join(base_dir, "ABTalksHackathon")
if subfolder not in sys.path:
    sys.path.insert(0, subfolder)

from main import app
