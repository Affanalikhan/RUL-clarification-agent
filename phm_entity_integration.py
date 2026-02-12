"""
PHM Entity-Relationship Integration Module
Enhances clarification system with structured domain knowledge
"""

import json
from typing import Dict, List, Optional, Set, Tuple


class PHMEntityKnowledge:
    """Entity-relationship knowledge for PHM domain"""
    
    def __init__(self, schema_file: str = "phm_entity_schema.json"):
        """Load entity-relationship schema"""
        with open(schema_file, 'r') as f:
            self.schema = json.load(f)
        
        self.entities = self.schema['entities']
        self.relationships = self.schema['relationships']
        self.category_mappings = self.schema['phm_category_mappings']
        self.clarification_enhancement = self.schema['clarification_enhancement']
    
    def get_relevant_entities(self, category: str) -> List[str]:
        """Get relevant entities for a PHM category"""
        if category in self.category_mappings:
            return self.category_mappings[category]['primary_entities']
        return []
    
    def get_relevant_relationships(self, category: str) -> List[str]:
        """Get relevant relationships for a PHM category"""
        if category in self.category_mappings:
            return self.category_mappings[category]['key_relationships']
        return []
    
    def get_entity_attributes(self, entity: str) -> List[str]:
        """Get attributes for an entity"""
        if entity in self.entities:
            return self.entities[entity]['attributes']
        return []
    
    def get_entity_examples(self, entity: str) -> Dict:
        """Get example values for entity attributes"""
        if entity in self.entities:
            return self.entities[entity].get('examples', {})
        return {}
    
    def get_entity_based_questions(self, entity: str) -> List[str]:
        """Get clarification questions for an entity"""
        entity_questions = self.clarification_enhancement['entity_based_questions']
        return entity_questions.get(entity, [])
    
    def get_relationship_based_questions(self, relationship: str) -> List[str]:
        """Get clarification questions for a relationship"""
        rel_questions = self.clarification_enhancement['relationship_based_questions']
        return rel_questions.get(relationship, [])
    
    def identify_missing_entities(self, context: Dict, category: str) -> List[str]:
        """Identify which entities are missing from context"""
        relevant_entities = self.get_relevant_entities(category)
        missing = []
        
        for entity in relevant_entities:
            # Check if any attribute of this entity is in context
            attributes = self.get_entity_attributes(entity)
            has_entity = any(attr in context for attr in attributes)
            
            if not has_entity:
                missing.append(entity)
        
        return missing
    
    def suggest_questions_for_entity(self, entity: str, category: str) -> List[Dict]:
        """Suggest clarification questions for a missing entity"""
        questions = []
        
        # Get entity-based questions
        entity_questions = self.get_entity_based_questions(entity)
        
        # Get entity attributes and examples
        attributes = self.get_entity_attributes(entity)
        examples = self.get_entity_examples(entity)
        
        for question_text in entity_questions:
            # Create question with options from examples
            question = {
                'question': question_text,
                'entity': entity,
                'category': category,
                'priority': self._determine_priority(entity, category),
                'options': self._generate_options_from_examples(entity, examples)
            }
            questions.append(question)
        
        return questions
    
    def _determine_priority(self, entity: str, category: str) -> str:
        """Determine question priority based on entity importance"""
        # Core entities are critical
        core_entities = ['Machine', 'RULPrediction', 'Component']
        if entity in core_entities:
            return 'critical'
        
        # Category-specific priorities
        category_mapping = self.category_mappings.get(category, {})
        primary_entities = category_mapping.get('primary_entities', [])
        
        if entity in primary_entities[:2]:  # First 2 are most important
            return 'high'
        elif entity in primary_entities:
            return 'medium'
        
        return 'low'
    
    def _generate_options_from_examples(self, entity: str, examples: Dict) -> List[str]:
        """Generate answer options from entity examples"""
        options = []
        
        # Use examples to create realistic options
        for attr, example_values in examples.items():
            if isinstance(example_values, str):
                # Split comma-separated examples
                values = [v.strip() for v in example_values.split(',')]
                options.extend(values[:3])  # Take first 3
        
        # Add generic options
        if entity == 'Machine':
            options.extend(['All engines', 'Specific engine ID', 'Fleet subset'])
        elif entity == 'Component':
            options.extend(['All components', 'Critical components only'])
        elif entity == 'Sensor':
            options.extend(['All sensors', 'Top 5 sensors', 'Custom selection'])
        
        # Remove duplicates and limit
        options = list(dict.fromkeys(options))[:5]
        
        return options if options else ['Yes', 'No', 'Not sure']
    
    def enhance_context_with_entities(self, context: Dict, category: str) -> Dict:
        """Enhance context by organizing it into entity structure"""
        enhanced = {
            'entities': {},
            'relationships': [],
            'category': category,
            'completeness': 0.0
        }
        
        relevant_entities = self.get_relevant_entities(category)
        
        for entity in relevant_entities:
            entity_data = {}
            attributes = self.get_entity_attributes(entity)
            
            # Extract entity attributes from context
            for attr in attributes:
                if attr in context:
                    entity_data[attr] = context[attr]
            
            if entity_data:
                enhanced['entities'][entity] = entity_data
        
        # Calculate completeness
        total_entities = len(relevant_entities)
        filled_entities = len(enhanced['entities'])
        enhanced['completeness'] = filled_entities / total_entities if total_entities > 0 else 0.0
        
        return enhanced
    
    def get_relationship_info(self, relationship: str) -> Dict:
        """Get information about a relationship"""
        return self.relationships.get(relationship, {})
    
    def traverse_relationships(self, start_entity: str, max_depth: int = 2) -> List[Tuple[str, str, str]]:
        """Traverse relationships from a starting entity"""
        # Returns list of (from_entity, relationship, to_entity)
        paths = []
        visited = set()
        
        def _traverse(entity: str, depth: int):
            if depth > max_depth or entity in visited:
                return
            
            visited.add(entity)
            
            for rel_name, rel_info in self.relationships.items():
                if rel_info['from'] == entity:
                    to_entity = rel_info['to']
                    paths.append((entity, rel_name, to_entity))
                    _traverse(to_entity, depth + 1)
        
        _traverse(start_entity, 0)
        return paths
    
    def get_entity_description(self, entity: str) -> str:
        """Get human-readable description of entity"""
        if entity in self.entities:
            return self.entities[entity].get('description', entity)
        return entity
    
    def validate_context_value(self, entity: str, attribute: str, value: str) -> bool:
        """Validate if a value is reasonable for an entity attribute"""
        examples = self.get_entity_examples(entity)
        
        if attribute in examples:
            example_str = examples[attribute]
            # Check if value matches any example pattern
            return any(ex.lower() in value.lower() or value.lower() in ex.lower() 
                      for ex in example_str.split(','))
        
        return True  # Accept if no examples to validate against


class EntityEnhancedClarification:
    """Enhanced clarification system using entity knowledge"""
    
    def __init__(self, entity_knowledge: PHMEntityKnowledge):
        self.entity_knowledge = entity_knowledge
    
    def generate_entity_based_questions(
        self, 
        category: str, 
        context: Dict,
        max_questions: int = 5
    ) -> List[Dict]:
        """Generate clarification questions based on missing entities"""
        
        # Identify missing entities
        missing_entities = self.entity_knowledge.identify_missing_entities(context, category)
        
        questions = []
        
        # Generate questions for missing entities
        for entity in missing_entities[:max_questions]:
            entity_questions = self.entity_knowledge.suggest_questions_for_entity(entity, category)
            questions.extend(entity_questions)
        
        # Sort by priority
        priority_order = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}
        questions.sort(key=lambda q: priority_order.get(q['priority'], 4))
        
        return questions[:max_questions]
    
    def build_entity_context(self, answers: Dict, category: str) -> Dict:
        """Build structured entity context from user answers"""
        return self.entity_knowledge.enhance_context_with_entities(answers, category)
    
    def get_context_completeness(self, context: Dict, category: str) -> float:
        """Calculate how complete the context is for a category"""
        enhanced = self.entity_knowledge.enhance_context_with_entities(context, category)
        return enhanced['completeness']
    
    def suggest_next_question(self, context: Dict, category: str) -> Optional[Dict]:
        """Suggest the next most important question to ask"""
        questions = self.generate_entity_based_questions(category, context, max_questions=1)
        return questions[0] if questions else None


# Example usage
if __name__ == "__main__":
    print("=" * 80)
    print("PHM ENTITY-RELATIONSHIP INTEGRATION TEST")
    print("=" * 80)
    
    # Initialize
    entity_knowledge = PHMEntityKnowledge()
    clarification = EntityEnhancedClarification(entity_knowledge)
    
    # Test 1: Get relevant entities for a category
    print("\n1️⃣ Relevant Entities for 'risk_categorization':")
    entities = entity_knowledge.get_relevant_entities('risk_categorization')
    for entity in entities:
        desc = entity_knowledge.get_entity_description(entity)
        print(f"   • {entity}: {desc}")
    
    # Test 2: Identify missing entities
    print("\n2️⃣ Missing Entities (empty context):")
    context = {}
    missing = entity_knowledge.identify_missing_entities(context, 'risk_categorization')
    print(f"   Missing: {', '.join(missing)}")
    
    # Test 3: Generate entity-based questions
    print("\n3️⃣ Generated Questions:")
    questions = clarification.generate_entity_based_questions('risk_categorization', context, max_questions=3)
    for i, q in enumerate(questions, 1):
        print(f"\n   Q{i}: [{q['priority'].upper()}] {q['question']}")
        print(f"       Entity: {q['entity']}")
        print(f"       Options: {', '.join(q['options'][:3])}...")
    
    # Test 4: Context completeness
    print("\n4️⃣ Context Completeness:")
    context_with_data = {
        'machine_id': 'ENG-042',
        'predicted_hours': 150,
        'failure_type': 'HPC Degradation'
    }
    completeness = clarification.get_context_completeness(context_with_data, 'risk_categorization')
    print(f"   Completeness: {completeness:.1%}")
    
    # Test 5: Relationship traversal
    print("\n5️⃣ Relationship Paths from 'Machine':")
    paths = entity_knowledge.traverse_relationships('Machine', max_depth=2)
    for from_e, rel, to_e in paths[:5]:
        print(f"   {from_e} --[{rel}]--> {to_e}")
    
    print("\n" + "=" * 80)
    print("✅ ENTITY INTEGRATION TEST COMPLETE")
    print("=" * 80)
