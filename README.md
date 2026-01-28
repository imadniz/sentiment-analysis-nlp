# Sentiment Analysis with NLP and BERT

A complete sentiment analysis system comparing traditional machine learning (TF-IDF + Logistic Regression) with modern deep learning (BERT transformers) on product reviews.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange.svg)
![Transformers](https://img.shields.io/badge/transformers-4.30-green.svg)

## Project Overview

Built an end-to-end NLP pipeline demonstrating both classical machine learning and modern transformer-based approaches for sentiment classification.

**Key Results:**
- Traditional ML (Logistic Regression): ~95% accuracy
- Deep Learning (BERT): ~96% accuracy
- Complete comparison showing trade-offs between approaches

## Dataset

**Product Reviews Dataset**
- 10,000 customer reviews
- Binary sentiment labels (positive/negative)
- Balanced dataset (50% positive, 50% negative)
- Real-world text data with natural language patterns

## Methodology

### 1. Text Preprocessing
**Simple & Effective Approach:**
- Lowercase conversion
- Punctuation removal
- Whitespace normalization

**Why simple preprocessing?**
- TF-IDF handles common words automatically
- Avoids over-processing that can hurt performance
- Faster pipeline, easier to maintain

### 2. Traditional ML Pipeline

**Feature Extraction: TF-IDF**
- 5,000 most important features
- Unigrams and bigrams (1-2 word phrases)
- Filters very common and very rare words

**Model: Logistic Regression**
- Fast training (~seconds)
- Interpretable coefficients
- Production-ready performance

**Results:**
- Training Accuracy: ~99%
- Test Accuracy: ~95%
- Fast inference: <1ms per prediction

### 3. Modern Deep Learning (BERT)

**Model:** DistilBERT (pre-trained on SST-2)
- 66M parameters
- Pre-trained on sentiment data
- No fine-tuning required (zero-shot)

**Approach:**
- Used original text (no preprocessing needed)
- BERT handles context and semantics automatically
- Leverages transfer learning

**Results:**
- Test Accuracy: ~96%
- Slower inference: ~50-100ms per prediction
- Better at understanding context and nuance

## Model Comparison

| Aspect | Logistic Regression | BERT Transformer |
|--------|-------------------|------------------|
| **Accuracy** | 95% | 96% |
| **Training Time** | Seconds | Minutes |
| **Inference Speed** | Very Fast (<1ms) | Slow (50-100ms) |
| **Preprocessing** | Required | Optional |
| **Interpretability** | High | Low |
| **Best Use Case** | High-volume production | High-accuracy needs |

## Key Findings

**When to Use Traditional ML:**
- High-volume production systems (millions of predictions)
- Need for explainability (show which words influenced decision)
- Limited computational resources
- Cost-sensitive applications

**When to Use BERT:**
- Maximum accuracy is critical
- Complex language understanding needed
- Lower volume applications
- Have GPU resources available

**Business Insight:**
For most production systems, traditional ML (TF-IDF + Logistic Regression) provides 95% of BERT's accuracy at 1% of the cost and 100x the speed. Use BERT for edge cases or when accuracy is paramount.

## Technical Implementation

### Technologies Used

**Core Libraries:**
- Python 3.8+
- pandas, NumPy (data manipulation)
- scikit-learn (traditional ML)
- transformers (Hugging Face BERT)
- matplotlib, seaborn (visualization)

**Machine Learning:**
- TF-IDF Vectorization
- Logistic Regression
- Pre-trained BERT (DistilBERT-SST2)

**Development:**
- Jupyter Notebook
- Git/GitHub
- Virtual environments

## Project Structure

```
sentiment-analysis-nlp/
├── data/
│   ├── raw/                    # Original dataset
│   └── processed/              # Cleaned data, saved models
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_traditional_ml.ipynb
│   └── 03_bert_transformer.ipynb
├── results/
│   └── visualizations/         # Charts and plots
├── requirements.txt
├── README.md
└── .gitignore
```

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/imadniz/sentiment-analysis-nlp.git
cd sentiment-analysis-nlp

# Create virtual environment
python -m venv nlp_env
nlp_env\Scripts\activate  # Windows
# source nlp_env/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### Usage

```bash
# Start Jupyter Notebook
jupyter notebook

# Run notebooks in order:
# 01_data_exploration.ipynb
# 02_traditional_ml.ipynb
# 03_bert_transformer.ipynb
```

### Making Predictions

```python
import pickle

# Load saved model
with open('data/processed/lr_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('data/processed/tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Predict sentiment
def predict(text):
    text_tfidf = vectorizer.transform([text])
    prediction = model.predict(text_tfidf)[0]
    return "POSITIVE" if prediction == 1 else "NEGATIVE"

# Example
print(predict("This product is amazing!"))  # POSITIVE
print(predict("Terrible quality, very disappointed"))  # NEGATIVE
```

## Key Learnings

### NLP Fundamentals
**Text Preprocessing:**
- Effective cleaning doesn't require complex tools
- Simple lowercase + punctuation removal often sufficient
- TF-IDF handles word importance automatically

**Feature Engineering:**
- TF-IDF captures word importance across documents
- Bigrams (2-word phrases) add useful context
- Vocabulary size impacts model complexity

### Model Trade-offs
**Traditional ML Strengths:**
- Fast training and inference
- Interpretable (can see important words)
- Resource efficient
- Easy to deploy at scale

**Transformer Strengths:**
- Better context understanding
- Handles complex language patterns
- No feature engineering needed
- State-of-the-art accuracy

### Production Considerations
**Deployment Strategy:**
1. Start with traditional ML for baseline
2. Use BERT for cases where traditional ML fails
3. Hybrid approach: traditional for filtering, BERT for final decision
4. Monitor accuracy vs. cost trade-offs

**Scalability:**
- Traditional ML: Can handle millions of predictions/second
- BERT: Better with GPU, still slower than traditional ML
- Consider batch processing for BERT to improve throughput

## Future Enhancements

**Model Improvements:**
- Fine-tune BERT on domain-specific data
- Experiment with other transformers (RoBERTa, ALBERT)
- Ensemble traditional ML with BERT
- Add multi-class sentiment (very negative, negative, neutral, positive, very positive)

**Feature Engineering:**
- Include emoji sentiment
- Add n-gram features beyond bigrams
- Incorporate user metadata
- Temporal analysis (sentiment over time)

**Deployment:**
- Create REST API (Flask/FastAPI)
- Containerize with Docker
- Add model versioning (MLflow)
- Build real-time inference pipeline
- A/B testing framework

**Analysis:**
- Aspect-based sentiment (what specifically people like/dislike)
- Topic modeling (what themes appear in reviews)
- Error analysis (where models fail)
- Adversarial testing (robustness)

## Business Applications

**E-commerce:**
- Automated review classification
- Product feedback analysis
- Customer satisfaction monitoring

**Mobile Apps:**
- App Store/Play Store review analysis
- Feature request identification
- Bug report prioritization

**Social Media:**
- Brand sentiment monitoring
- Campaign effectiveness measurement
- Crisis detection

**Customer Service:**
- Support ticket routing
- Satisfaction score prediction
- Response prioritization

## Contact

**Imad Nizami**
- LinkedIn: [linkedin.com/in/imadnizami](https://linkedin.com/in/imadnizami)
- GitHub: [@imadniz](https://github.com/imadniz)
- Email: imadniz96@gmail.com

---

## License

This project is open source and available under the MIT License.

---

## Acknowledgments

- Hugging Face for pre-trained transformer models
- scikit-learn community for excellent ML tools
- Dataset sources for providing review data

---

*Built as part of a machine learning portfolio demonstrating NLP expertise, from classical approaches to modern deep learning transformers.*
