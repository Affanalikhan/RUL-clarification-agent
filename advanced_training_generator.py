"""
Advanced Training Generator using Groq/Grok API
Generates comprehensive training questions for all PHM categories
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
        """
        Initialize generator
        
        Args:
            provider: 'groq' or 'grok' (xAI)
        """
        self.provider = provider
        
        if provider == 'grok':
            api_key = os.getenv('GROK_API_KEY')
            if not api_key or api_key == 'your-grok-api-key-here':
                print("⚠️  Grok API key not configured, falling back to Groq")
                provider = 'groq'
                api_key = os.getenv('GROQ_API_KEY')
        else:
            api_key = os.getenv('GROQ_API_KEY')
        
        self.llm = UnifiedLLM(provider=provider, api_key=api_key)
        print(f"✅ Initialized {provider.upper()} for training generation")
        
        # PHM Categories
        self.categories = {
            'expected_life': {
                'name': 'Expected Engine Life',
                'description': 'Life stage categorization and RUL distribution',
                'keywords': ['life stage', 'healthy', 'degrading', 'critical', 'RUL distribution']
            },
            'cost_based': {
                'name': 'Cost-Based Decision',
                'description': 'Economic impact and cost optimization',
                'keywords': ['cost', 'savings', 'economic', 'preventive', 'failure cost']
            },
            'risk_categorization': {
                'name': 'Risk Assessment',
                'description': 'Risk-based engine categorization',
                'keywords': ['risk', 'failure probability', 'high risk', 'safety']
            },
            'maintenance_decision': {
                'name': 'Maintenance Decision',
                'description': 'Actionable maintenance decisions',
                'keywords': ['maintenance', 'schedule', 'timing', 'urgent', 'priority']
            },
            'prognostic_horizon': {
                'name': 'Prognostic Horizon',
                'description': 'Prediction reliability and timing',
                'keywords': ['prediction reliability', 'early warning', 'accuracy', 'horizon']
            },
            'error_penalty': {
                'name': 'Error Penalty Preference',
                'description': 'Asymmetric error cost and bias',
                'keywords': ['late prediction', 'early prediction', 'penalty', 'bias', 'NASA scoring']
            },
            'health_state': {
                'name': 'Health State Classification',
                'description': 'Discrete health categories and sensor analysis',
                'keywords': ['health state', 'classification', 'sensor', 'degradation', 'normal']
            },
            'operational_readiness': {
                'name': 'Operational Readiness',
                'description': 'Flight readiness and mission capability',
                'keywords': ['mission ready', 'flight ready', 'operational', 'fleet', 'readiness']
            }
        }
    
    def generate_questions_for_category(
        self, 
        category_id: str, 
        num_questions: int = 5
    ) -> List[Dict]:
        """Generate questions for a specific PHM category"""
        
        category = self.categories[category_id]
        
        print(f"\n📝 Generating {num_questions} questions for: {category['name']}")
        
        prompt = f"""You are an expert in NASA Turbofan RUL (Remaining Useful Life) prediction and PHM (Prognostics & Health Management).

Generate {num_questions} diverse, realistic user questions for the following PHM category:

**Category**: {category['name']}
**Description**: {category['description']}
**Keywords**: {', '.join(category['keywords'])}

For EACH question, provide:
1. A realistic user query (what a user would actually ask)
2. 3-5 clarification questions that would help gather necessary information
3. For each clarification, provide 4-5 specific answer options
4. Expected context that would be gathered

Requirements:
- Questions should be practical and realistic
- Clarifications should be specific to this PHM category
- Options should be concrete and actionable
- Cover different aspects of the category
- Vary complexity (simple to advanced)

Return as JSON array:
[
  {{
    "user_query": "the user's question",
    "category": "{category_id}",
    "concepts": ["list", "of", "concepts"],
    "clarifications": [
      {{
        "question": "clarification question text",
        "question_id": "q_descriptive_id",
        "priority": "critical|high|medium|low",
        "options": [
          "Option 1 — description",
          "Option 2 — description",
          "Option 3 — description",
          "Option 4 — description"
        ],
        "expected_answer": "most likely answer"
      }}
    ],
    "expected_context": {{
      "key": "value"
    }}
  }}
]

Generate diverse, high-quality questions. Return ONLY the JSON array, no other text."""

        try:
            response = self.llm.generate(prompt, temperature=0.8, max_tokens=3000)
            
            # Clean response
            response = response.strip()
            if response.startswith("```json"):
                response = response[7:]
            if response.startswith("```"):
                response = response[3:]
            if response.endswith("```"):
                response = response[:-3]
            response = response.strip()
            
            # Parse JSON
            questions = json.loads(response)
            
            if isinstance(questions, list):
                print(f"   ✅ Generated {len(questions)} questions")
                return questions
            else:
                print(f"   ⚠️  Unexpected format, returning empty list")
                return []
        
        except json.JSONDecodeError as e:
            print(f"   ❌ JSON parse error: {e}")
            print(f"   Response preview: {response[:200]}...")
            return []
        except Exception as e:
            print(f"   ❌ Generation error: {e}")
            return []
    
    def generate_comprehensive_training(
        self, 
        questions_per_category: int = 5
    ) -> Dict:
        """Generate comprehensive training data for all categories"""
        
        print("\n" + "=" * 80)
        print(f"🎓 GENERATING COMPREHENSIVE PHM TRAINING DATA")
        print(f"   Provider: {self.provider.upper()}")
        print(f"   Questions per category: {questions_per_category}")
        print(f"   Total categories: {len(self.categories)}")
        print(f"   Expected total: {questions_per_category * len(self.categories)} questions")
        print("=" * 80)
        
        all_questions = []
        
        for category_id, category_info in self.categories.items():
            questions = self.generate_questions_for_category(
                category_id, 
                questions_per_category
            )
            
            # Add metadata
            for q in questions:
                q['generated_at'] = datetime.now().isoformat()
                q['generator'] = f'{self.provider}_llm'
                q['category'] = category_id
            
            all_questions.extend(questions)
        
        training_data = {
            'metadata': {
                'generated_at': datetime.now().isoformat(),
                'total_questions': len(all_questions),
                'categories': len(self.categories),
                'questions_per_category': questions_per_category,
                'generator': f'{self.provider}_llm',
                'provider': self.provider
            },
            'conversations': all_questions
        }
        
        return training_data
    
    def save_training_data(
        self, 
        training_data: Dict, 
        filename: str = None
    ) -> str:
        """Save training data to file"""
        
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'phm_training_{self.provider}_{timestamp}.json'
        
        with open(filename, 'w') as f:
            json.dump(training_data, f, indent=2)
        
        print(f"\n💾 Saved {len(training_data['conversations'])} questions to: {filename}")
        return filename
    
    def display_summary(self, training_data: Dict):
        """Display summary of generated training data"""
        
        print("\n" + "=" * 80)
        print("📊 TRAINING DATA SUMMARY")
        print("=" * 80)
        
        conversations = training_data['conversations']
        
        print(f"\n✅ Total Questions Generated: {len(conversations)}")
        
        # Count by category
        category_counts = {}
        for conv in conversations:
            cat = conv.get('category', 'unknown')
            category_counts[cat] = category_counts.get(cat, 0) + 1
        
        print(f"\n📈 Questions by Category:")
        for cat_id, count in sorted(category_counts.items()):
            cat_name = self.categories.get(cat_id, {}).get('name', cat_id)
            print(f"   • {cat_name}: {count} questions")
        
        # Count clarifications
        total_clarifications = sum(
            len(conv.get('clarifications', [])) 
            for conv in conversations
        )
        print(f"\n❓ Total Clarification Questions: {total_clarifications}")
        
        # Count options
        total_options = sum(
            len(clarif.get('options', []))
            for conv in conversations
            for clarif in conv.get('clarifications', [])
        )
        print(f"🎯 Total Answer Options: {total_options}")
        
        # Show sample
        print(f"\n📋 Sample Questions:")
        for i, conv in enumerate(conversations[:3], 1):
            print(f"\n{i}. {conv['user_query']}")
            print(f"   Category: {self.categories.get(conv['category'], {}).get('name', conv['category'])}")
            print(f"   Clarifications: {len(conv.get('clarifications', []))}")
            print(f"   Concepts: {', '.join(conv.get('concepts', []))}")
    
    def merge_with_existing(
        self, 
        new_data: Dict, 
        existing_file: str = 'phm_training_questions.json'
    ) -> Dict:
        """Merge new training data with existing"""
        
        print(f"\n🔄 Merging with existing training data...")
        
        try:
            with open(existing_file, 'r') as f:
                existing = json.load(f)
            
            initial_count = len(existing.get('conversations', []))
            print(f"   Existing questions: {initial_count}")
            
            # Merge conversations
            existing['conversations'].extend(new_data['conversations'])
            
            # Update metadata
            existing['metadata']['total_questions'] = len(existing['conversations'])
            existing['metadata']['last_updated'] = datetime.now().isoformat()
            existing['metadata'][f'{self.provider}_generated'] = len(new_data['conversations'])
            
            print(f"   New questions: {len(new_data['conversations'])}")
            print(f"   Total after merge: {len(existing['conversations'])}")
            
            return existing
        
        except FileNotFoundError:
            print(f"   ℹ️  No existing file found, using new data only")
            return new_data
        except Exception as e:
            print(f"   ⚠️  Error merging: {e}, using new data only")
            return new_data


def main():
    """Main execution"""
    
    print("\n" + "=" * 80)
    print("🚀 ADVANCED PHM TRAINING DATA GENERATOR")
    print("=" * 80)
    
    # Configuration
    provider = os.getenv('LLM_PROVIDER', 'groq')  # 'groq' or 'grok'
    questions_per_category = 5  # Adjust as needed
    
    print(f"\n⚙️  Configuration:")
    print(f"   Provider: {provider.upper()}")
    print(f"   Questions per category: {questions_per_category}")
    print(f"   Total expected: {questions_per_category * 8} questions")
    
    # Initialize generator
    generator = AdvancedPHMTrainingGenerator(provider=provider)
    
    # Generate training data
    training_data = generator.generate_comprehensive_training(
        questions_per_category=questions_per_category
    )
    
    # Display summary
    generator.display_summary(training_data)
    
    # Save to file
    filename = generator.save_training_data(training_data)
    
    # Merge with existing (optional)
    print(f"\n🔄 Merge with existing training data? (y/n)")
    merge = input().strip().lower()
    
    if merge == 'y':
        merged_data = generator.merge_with_existing(training_data)
        
        # Save merged data
        with open('phm_training_questions.json', 'w') as f:
            json.dump(merged_data, f, indent=2)
        
        print(f"✅ Merged data saved to: phm_training_questions.json")
        
        # Load into knowledge graph
        print(f"\n📚 Load into knowledge graph? (y/n)")
        load_kg = input().strip().lower()
        
        if load_kg == 'y':
            print("\nRun: python load_phm_training_to_kg.py")
    
    print("\n" + "=" * 80)
    print("✅ TRAINING DATA GENERATION COMPLETE")
    print("=" * 80)
    
    print(f"\n📁 Files created:")
    print(f"   • {filename} (new questions)")
    if merge == 'y':
        print(f"   • phm_training_questions.json (merged)")
    
    print(f"\n🚀 Next steps:")
    print(f"   1. Review generated questions in {filename}")
    print(f"   2. Load into knowledge graph: python load_phm_training_to_kg.py")
    print(f"   3. Rebuild KG: python rebuild_knowledge_graph.py")
    print(f"   4. Test: python test_phm_categories.py")
    print(f"   5. Run agent: streamlit run turbofan_learning_agent.py")
    
    print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()
