"""
Test PHM Category-Based Clarification System
"""

from turbofan_learning_agent import TurbofanKnowledgeGraph

def test_category_detection():
    """Test category detection from user queries"""
    
    print("\n" + "=" * 80)
    print("🧪 TESTING PHM CATEGORY-BASED CLARIFICATION SYSTEM")
    print("=" * 80)
    
    # Initialize knowledge graph
    print("\n1️⃣ Initializing Knowledge Graph...")
    kg = TurbofanKnowledgeGraph()
    
    print(f"   ✅ Loaded {len(kg.conversations)} conversations")
    print(f"   ✅ Tracking {len(kg.concepts)} concepts")
    print(f"   ✅ {len(kg.questions)} questions in database")
    print(f"   ✅ {len(kg.decision_categories)} PHM decision categories")
    
    # Test queries with expected categories
    test_cases = [
        {
            'query': 'Which engines are at high risk of failure in the next 30 cycles?',
            'expected_categories': ['risk_categorization', 'operational_readiness'],
            'expected_concepts': ['risk', 'fleet', 'probability']
        },
        {
            'query': 'Analyze the entire fleet and predict remaining useful life for all engines',
            'expected_categories': ['operational_readiness', 'expected_life'],
            'expected_concepts': ['fleet', 'rul']
        },
        {
            'query': 'What are the cost savings of predictive maintenance versus reactive maintenance?',
            'expected_categories': ['cost_based', 'maintenance_decision'],
            'expected_concepts': ['cost', 'maintenance']
        },
        {
            'query': 'When should I schedule maintenance for engine 15 to maximize operational life?',
            'expected_categories': ['maintenance_decision', 'expected_life'],
            'expected_concepts': ['maintenance', 'rul']
        },
        {
            'query': 'What is the probability that engine 78 will fail before reaching 150 cycles?',
            'expected_categories': ['prognostic_horizon', 'risk_categorization'],
            'expected_concepts': ['probability', 'risk', 'rul']
        },
        {
            'query': 'Which sensor readings are most predictive of engine failure?',
            'expected_categories': ['health_state'],
            'expected_concepts': ['sensors']
        }
    ]
    
    print("\n2️⃣ Testing Category Detection...")
    print("=" * 80)
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n📝 Test Case {i}:")
        print(f"   Query: \"{test['query']}\"")
        
        # Detect categories
        detected_categories = kg.detect_decision_category(test['query'])
        print(f"\n   Detected Categories: {detected_categories}")
        print(f"   Expected Categories: {test['expected_categories']}")
        
        # Check if at least one expected category was detected
        match = any(cat in detected_categories for cat in test['expected_categories'])
        print(f"   Category Match: {'✅ PASS' if match else '❌ FAIL'}")
        
        # Detect concepts
        detected_concepts = kg.extract_concepts(test['query'])
        print(f"\n   Detected Concepts: {detected_concepts}")
        print(f"   Expected Concepts: {test['expected_concepts']}")
        
        # Check if at least one expected concept was detected
        concept_match = any(con in detected_concepts for con in test['expected_concepts'])
        print(f"   Concept Match: {'✅ PASS' if concept_match else '❌ FAIL'}")
        
        # Get recommended questions
        recommended = kg.get_recommended_questions(detected_concepts, {}, detected_categories)
        
        print(f"\n   Recommended Questions ({len(recommended)}):")
        for j, q in enumerate(recommended[:3], 1):
            category = q.get('category', 'general')
            priority = q.get('priority', 'medium')
            # Handle both 'text' and 'question' keys (entity-based questions use 'question')
            question_text = q.get('text') or q.get('question', 'N/A')
            print(f"      {j}. [{priority}] [{category}] {question_text}")
        
        print("-" * 80)
    
    # Test category-specific question filtering
    print("\n3️⃣ Testing Category-Specific Question Filtering...")
    print("=" * 80)
    
    for category_id, category_info in kg.decision_categories.items():
        print(f"\n📊 Category: {category_info['name']}")
        print(f"   Description: {category_info['description']}")
        
        # Get questions for this category
        category_questions = [q for q in kg.questions if q.get('category') == category_id]
        print(f"   Questions: {len(category_questions)}")
        
        for q in category_questions[:2]:
            print(f"      • [{q['priority']}] {q['text']}")
    
    # Test complete flow
    print("\n4️⃣ Testing Complete Clarification Flow...")
    print("=" * 80)
    
    test_query = "Which engines are at high risk of failure in the next 30 cycles?"
    print(f"\n📝 User Query: \"{test_query}\"")
    
    # Step 1: Detect categories and concepts
    categories = kg.detect_decision_category(test_query)
    concepts = kg.extract_concepts(test_query)
    
    print(f"\n   Step 1: Detection")
    print(f"      Categories: {categories}")
    print(f"      Concepts: {concepts}")
    
    # Step 2: Find similar conversations
    similar = kg.find_similar_conversations(concepts, limit=3)
    
    print(f"\n   Step 2: Similar Conversations")
    print(f"      Found: {len(similar)} similar conversations")
    
    # Step 3: Get recommended questions
    context = {}
    recommended = kg.get_recommended_questions(concepts, context, categories)
    
    print(f"\n   Step 3: Recommended Questions")
    print(f"      Total: {len(recommended)} questions")
    print(f"\n      Top 5 Questions:")
    
    for i, q in enumerate(recommended[:5], 1):
        category = q.get('category', 'general')
        priority = q.get('priority', 'medium')
        in_category = '🎯' if category in categories else '  '
        print(f"      {in_category} {i}. [{priority}] [{category}] {q['text']}")
    
    # Step 4: Simulate answering questions
    print(f"\n   Step 4: Simulating Answers")
    
    # Answer first question
    if recommended:
        q1 = recommended[0]
        context[q1['id'].replace('q_', '')] = "30 cycles"
        print(f"      Answered: {q1['text']}")
        print(f"      Answer: 30 cycles")
        
        # Get next question
        recommended2 = kg.get_recommended_questions(concepts, context, categories)
        if recommended2:
            q2 = recommended2[0]
            print(f"\n      Next Question: {q2['text']}")
            print(f"      Category: {q2.get('category', 'general')}")
    
    # Summary
    print("\n" + "=" * 80)
    print("✅ PHM CATEGORY TESTING COMPLETE")
    print("=" * 80)
    
    print(f"\n📊 Summary:")
    print(f"   • Total PHM Categories: {len(kg.decision_categories)}")
    print(f"   • Total Questions: {len(kg.questions)}")
    print(f"   • Category-Specific Questions: {len([q for q in kg.questions if q.get('category') != 'general'])}")
    print(f"   • General Questions: {len([q for q in kg.questions if q.get('category') == 'general'])}")
    
    print(f"\n🎯 PHM Decision Categories:")
    for cat_id, cat_info in kg.decision_categories.items():
        num_questions = len([q for q in kg.questions if q.get('category') == cat_id])
        print(f"   • {cat_info['name']}: {num_questions} questions")
    
    print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    test_category_detection()
