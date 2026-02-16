"""
Advanced PHM Training Generator
Uses Grok/Groq API to generate additional questions and clarifications
Expands training dataset with AI-generated PHM scenarios
"""

import os
import json
from typing import List, Dict
from datetime import datetime
from dotenv import load_dotenv
from unified_llm_wrapper import UnifiedLLM

load_dotenv()


class AdvancedPHMTrainingGenerator:
    """Generate comprehensive PHM training data using LLM"""
    
    def __init__(self, provider='groq'):
        """Initialize with LLM provider (groq or grok)"""
        self.provider = provider
        
        if provider == 'grok':
            api_key = os.getenv('GROK_API