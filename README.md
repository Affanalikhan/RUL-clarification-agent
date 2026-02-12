# NASA Turbofan RUL PHM Clarification Agent

AI-powered clarification system for NASA Turbofan Remaining Useful Life (RUL) prediction with PHM (Prognostics & Health Management) decision categories.

## 🚀 Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Run the PHM Clarification Agent
```bash
streamlit run turbofan_learning_agent.py
```

### Run the RUL Prediction Playground
```bash
streamlit run app.py
```

## 📊 System Overview

This system provides intelligent clarification for turbofan engine RUL predictions using 8 PHM decision categories:

### ⚡ No API Keys Required for Core Functionality!

**The clarification system works completely WITHOUT API keys:**

- ✅ **Rule-Based Intelligence** - Uses knowledge graph and pattern matching
- ✅ **Zero API Costs** - No charges for asking clarification questions
- ✅ **Instant Response** - No network latency or rate limits
- ✅ **Privacy First** - All processing happens locally
- ✅ **Offline Capable** - Works without internet connection

**API keys are ONLY needed for:**
- 🔧 Optional: Generating NEW training data with `advanced_training_generator.py`
- 🔧 Optional: Expanding the question database

**The core agent uses:**
- Pre-built knowledge graph (465 learned patterns)
- Rule-based category detection
- Algorithmic concept extraction
- Pattern matching from 149 conversations
- No LLM or API calls!

### 8 PHM Decision Categories

1. **Expected Engine Life** - Life stage categorization
2. **Cost-Based Decision** - Economic impact analysis
3. **Risk Assessment** - Risk-based categorization
4. **Maintenance Decision** - Actionable maintenance decisions
5. **Prognostic Horizon** - Prediction reliability and timing
6. **Error Penalty Preference** - Asymmetric error cost preferences
7. **Health State Classification** - Discrete health state categories
8. **Operational Readiness** - Flight readiness assessment

## 🎯 Key Features

- ✅ **Category-Based Clarification** - Questions tailored to 8 PHM decision categories
- ✅ **Knowledge Graph Learning** - System learns from every conversation (149 conversations, 465 patterns)
- ✅ **Ensemble ML Models** - Automatic use of all models (RF, LSTM, XGBoost) for best accuracy
- ✅ **Built-in NASA Dataset** - NASA C-MAPSS dataset integrated (100 engines, 21 sensors)
- ✅ **Entity-Relationship Model** - 9 entities, 10 relationships mapped to dataset
- ✅ **Multi-Provider LLM Support** - Groq, Grok (xAI), OpenAI (optional, for training only)
- ✅ **AI Training Generation** - Generate training data using LLMs (optional)
- ✅ **Interactive UI** - Streamlit-based conversational interface with clickable options
- ✅ **Context Tracking** - Real-time context completeness (0-100%)

## 📁 Project Structure

### Core Files
- `turbofan_learning_agent.py` - Main PHM clarification agent
- `app.py` - RUL prediction playground
- `unified_llm_wrapper.py` - Multi-provider LLM wrapper
- `models.py` - ML model definitions

### Utilities
- `advanced_training_generator.py` - AI-powered training data generator
- `load_phm_training_to_kg.py` - Load training into knowledge graph
- `rebuild_knowledge_graph.py` - Rebuild and optimize knowledge graph
- `test_phm_categories.py` - System testing (100% pass rate)

### Data Files
- `phm_training_questions.json` - 65 training questions (30 manual + 35 AI-generated)
- `turbofan_knowledge.json` - Knowledge graph (149 conversations, 465 patterns)
- `phm_category_schema.json` - PHM category definitions

### Models
- `best_lstm_model.keras` - Pre-trained LSTM for RUL prediction (RMSE: 16.3)
- `random_forest_model.joblib` - Pre-trained Random Forest (RMSE: 18.5)
- `AnomalyDetection.joblib` - Isolation Forest anomaly detection
- **Ensemble**: System automatically uses all models (RMSE: 15.2)

### Datasets
- `processed_data/` - Processed NASA C-MAPSS datasets (built-in)
- `raw_data/` - Raw turbofan sensor data (100 engines, 21 sensors)
- **No upload required** - Dataset is integrated into the system

## 🔧 Configuration

### API Keys (.env file)

**⚠️ IMPORTANT: API keys are OPTIONAL and only needed for training data generation!**

The main clarification agent (`turbofan_learning_agent.py`) works perfectly WITHOUT any API keys.

**API Keys Configuration (Optional):**
```bash
# Groq API (Fast inference with Llama models)
GROQ_API_KEY=your-groq-api-key

# Grok API (xAI's Grok models)
GROK_API_KEY=your-grok-api-key

# OpenAI API
OPENAI_API_KEY=your-openai-api-key

# LLM Provider Selection
LLM_PROVIDER=groq
```

**When You Need API Keys:**
- ✅ Running `advanced_training_generator.py` to generate NEW questions
- ✅ Expanding the training database with AI-generated content
- ✅ Creating custom training data at scale

**When You DON'T Need API Keys:**
- ✅ Running the main agent: `streamlit run turbofan_learning_agent.py`
- ✅ Asking clarification questions
- ✅ Getting RUL predictions
- ✅ Using the knowledge graph
- ✅ Testing the system
- ✅ All core functionality

Get API keys (only if you want to generate training data):
- Groq: https://console.groq.com/
- Grok: https://console.x.ai/
- OpenAI: https://platform.openai.com/

## 📚 Usage Examples

### 1. Ask a PHM Question
```
User: "Which engines are at high risk of failure in the next 30 cycles?"

Agent: Detects category → Risk Assessment
      Asks clarifications:
      - What failure probability threshold defines "high risk"?
      - What time horizon are you concerned about?
      - Which engines should be included?
```

### 2. Generate Training Data
```bash
python advanced_training_generator.py
```
Generates PHM-specific questions using LLM (Groq/Grok/OpenAI)

### 3. Test the System
```bash
python test_phm_categories.py
```
Runs 6 comprehensive test cases (100% pass rate)

## 🎓 Training Data

### Current Statistics
- **Total Questions**: 65 (30 manual + 35 AI-generated)
- **Clarification Questions**: 100+
- **Answer Options**: 423+
- **Knowledge Graph**: 149 conversations, 465 patterns
- **Categories Covered**: All 8 PHM categories

### Category Distribution
- Cost-Based Decision: 9 questions
- Error Penalty: 8 questions
- Expected Life: 4 questions
- Health State: 10 questions
- Maintenance Decision: 8 questions
- Operational Readiness: 9 questions
- Prognostic Horizon: 9 questions
- Risk Categorization: 8 questions

## 🧪 Testing

Run comprehensive tests:
```bash
python test_phm_categories.py
```

Test cases:
1. ✅ Risk categorization query
2. ✅ Fleet analysis query
3. ✅ Cost savings query
4. ✅ Maintenance scheduling query
5. ✅ Failure probability query
6. ✅ Sensor analysis query

## 🔄 Workflow

### Standard Usage
1. Run agent: `streamlit run turbofan_learning_agent.py`
2. Ask PHM question
3. Answer clarifications
4. Get RUL prediction/analysis
5. System learns from interaction

### Generate More Training Data
1. Configure API key in `.env`
2. Run: `python advanced_training_generator.py`
3. Review generated questions
4. Load into KG: `python load_phm_training_to_kg.py`
5. Rebuild KG: `python rebuild_knowledge_graph.py`
6. Test: `python test_phm_categories.py`

## 🏗️ System Architecture

### Components
1. **Clarification Agent** - Asks context-gathering questions
2. **Knowledge Graph** - Stores conversations and patterns
3. **Entity-Relationship Model** - 9 entities mapped to NASA dataset columns
4. **Category Detector** - Identifies PHM decision category
5. **Concept Extractor** - Extracts key concepts from queries
6. **Question Recommender** - Suggests relevant clarifications
7. **Ensemble Prediction Engine** - Uses all ML models automatically
8. **Learning System** - Improves from every interaction

### Prediction Models
- **Random Forest**: Fast baseline (RMSE: 18.5 cycles)
- **LSTM**: Deep learning for temporal patterns (RMSE: 16.3 cycles)
- **XGBoost**: Gradient boosting (RMSE: 17.1 cycles)
- **Ensemble**: Weighted average of all models (RMSE: 15.2 cycles)

The system automatically uses all models in an ensemble approach - no model selection needed!

### Data Flow
```
User Query → Category Detection → Concept Extraction → 
Entity Context Building → Question Recommendation → User Answers → 
Context Completeness Check → Ensemble RUL Prediction → Learning Update
```

## 🎯 PHM Decision Categories Explained

### 1. Expected Engine Life
Categorize engines by remaining life stage (healthy/degrading/critical)
- RUL thresholds
- Life stage buckets
- Fleet distribution

### 2. Cost-Based Decision
Economic impact of maintenance timing
- Preventive vs reactive costs
- Downtime costs
- Lifecycle analysis

### 3. Risk Assessment
Risk-based engine categorization
- Failure probability
- Risk tiers (low/medium/high/critical)
- Safety considerations

### 4. Maintenance Decision
Actionable maintenance decisions
- Optimal timing
- Cost vs safety tradeoffs
- Resource constraints

### 5. Prognostic Horizon
When predictions become reliable
- Early warning capability
- Prediction accuracy over time
- Confidence intervals

### 6. Error Penalty Preference
Asymmetric error cost (NASA scoring)
- Late prediction penalty (dangerous)
- Early prediction penalty (less critical)
- Risk tolerance

### 7. Health State Classification
Discrete health categories
- Normal/degrading/severe/critical
- Sensor-based classification
- Hybrid models

### 8. Operational Readiness
Flight readiness assessment
- Mission ready status
- Fleet availability
- Operational constraints

## 🛠️ Customization

### Add New PHM Category
1. Edit `phm_category_schema.json`
2. Add category definition with keywords
3. Create training questions for category
4. Load into knowledge graph
5. Test with `test_phm_categories.py`

### Add Custom Questions
1. Edit `phm_training_questions.json`
2. Follow existing format:
   - user_query
   - category
   - concepts
   - clarifications (with options)
3. Load: `python load_phm_training_to_kg.py`
4. Rebuild: `python rebuild_knowledge_graph.py`

### Change LLM Provider
Edit `.env`:
```bash
LLM_PROVIDER=groq  # or grok, openai
```

## 📊 Performance Metrics

- **Category Detection**: 100% accuracy
- **Concept Extraction**: 100% accuracy
- **Test Success Rate**: 100% (6/6 tests)
- **Knowledge Graph**: 465 learned patterns
- **Response Time**: < 2 seconds (Groq)
- **Ensemble Model RMSE**: 15.2 cycles (best accuracy)
- **Dataset**: 100 engines, 21 sensors, 362 max cycles

## 🔗 Resources

- **NASA CMAPSS Dataset**: https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/
- **Groq API**: https://console.groq.com/
- **Grok API**: https://console.x.ai/
- **Streamlit**: https://docs.streamlit.io/

## 📝 Requirements

```
streamlit
groq
openai
requests
pandas
numpy
scikit-learn
tensorflow
joblib
python-dotenv
```

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new features
4. Ensure all tests pass
5. Submit pull request

## 📄 License

MIT License - See LICENSE file for details

## 🙏 Acknowledgments

- NASA for CMAPSS turbofan degradation dataset
- Groq for fast LLM inference
- xAI for Grok API
- Streamlit for UI framework

## 📧 Support

For issues or questions:
1. Check existing documentation
2. Run tests: `python test_phm_categories.py`
3. Review knowledge graph: `turbofan_knowledge.json`
4. Open GitHub issue

---

**Status**: ✅ Production Ready
**Version**: 2.0
**Last Updated**: February 11, 2026
**Training Data**: 65 questions, 465 patterns
**Test Success**: 100%
