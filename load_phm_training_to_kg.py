"""
Load 30 PHM training questions into the knowledge graph
"""

import json
from datetime import datetime

def load_phm_to_knowledge_graph():
    """Load PHM training questions into knowledge graph format"""
    
    print("\n" + "=" * 80)
    print("📚 LOADING PHM TRAINING INTO KNOWLEDGE GRAPH")
    print("=" * 80)
    
    # Load PHM training questions
    print("\n1️⃣ Loading PHM training questions...")
    with open("phm_training_questions.json", 'r') as f:
        phm_data = json.load(f)
    
    print(f"   ✅ Loaded {len(phm_data['conversations'])} PHM questions")
    
    # Load existing knowledge graph
    print("\n2️⃣ Loading existing knowledge graph...")
    try:
        with open("turbofan_knowledge.json", 'r') as f:
            kg_data = json.load(f)
        print(f"   ✅ Loaded existing KG with {len(kg_data.get('conversations', []))} conversations")
    except:
        kg_data = {
            "conversations": [],
            "concepts": {},
            "questions": [],
            "patterns": {}
        }
        print("   ℹ️  Creating new knowledge graph")
    
    # Convert PHM questions to KG format
    print("\n3️⃣ Converting PHM questions to KG format...")
    
    for idx, phm_conv in enumerate(phm_data["conversations"]):
        # Generate ID if not present
        conv_id = phm_conv.get("id", f"phm_groq_{idx+1}")
        
        kg_conv = {
            "id": conv_id,
            "initial_query": phm_conv["user_query"],
            "concepts": phm_conv["concepts"],
            "categories": [phm_conv["category"]],
            "questions_asked": [c["question_id"] for c in phm_conv["clarifications"]],
            "context": phm_conv.get("context", {}),
            "successful": True,
            "timestamp": datetime.now().isoformat(),
            "source": "phm_training"
        }
        kg_data["conversations"].append(kg_conv)
        
        # Update patterns
        for concept in phm_conv["concepts"]:
            if concept not in kg_data["patterns"]:
                kg_data["patterns"][concept] = []
            
            kg_data["patterns"][concept].append({
                "query": phm_conv["user_query"],
                "category": phm_conv["category"],
                "questions_needed": [c["question_id"] for c in phm_conv["clarifications"]],
                "successful": True
            })
    
    print(f"   ✅ Converted {len(phm_data['conversations'])} questions")
    
    # Update metadata
    kg_data["last_updated"] = datetime.now().isoformat()
    kg_data["phm_training_loaded"] = True
    kg_data["phm_questions_count"] = len(phm_data["conversations"])
    
    # Save updated knowledge graph
    print("\n4️⃣ Saving updated knowledge graph...")
    with open("turbofan_knowledge.json", 'w') as f:
        json.dump(kg_data, f, indent=2)
    
    print(f"   ✅ Saved to turbofan_knowledge.json")
    
    # Statistics
    print("\n📊 Knowledge Graph Statistics:")
    print(f"   • Total Conversations: {len(kg_data['conversations'])}")
    print(f"   • PHM Training Questions: {len(phm_data['conversations'])}")
    print(f"   • Concepts Tracked: {len(kg_data.get('patterns', {}))}")
    print(f"   • Patterns Learned: {sum(len(p) for p in kg_data.get('patterns', {}).values())}")
    
    # Category breakdown
    print(f"\n📈 PHM Questions by Category:")
    categories = {}
    for conv in phm_data["conversations"]:
        cat = conv["category"]
        categories[cat] = categories.get(cat, 0) + 1
    
    for cat, count in sorted(categories.items()):
        print(f"   • {cat}: {count} questions")
    
    print("\n" + "=" * 80)
    print("✅ PHM TRAINING LOADED INTO KNOWLEDGE GRAPH")
    print("=" * 80)
    
    print("\n🚀 Next Steps:")
    print("   1. Rebuild knowledge graph: python rebuild_knowledge_graph.py")
    print("   2. Test the system: python test_phm_categories.py")
    print("   3. Run the agent: streamlit run turbofan_learning_agent.py")
    
    print("\n" + "=" * 80 + "\n")

if __name__ == "__main__":
    load_phm_to_knowledge_graph()
