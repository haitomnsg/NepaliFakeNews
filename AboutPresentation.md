# 🇳🇵 Nepali Fake News Detection using mBERT

## Cloud Computing Project Presentation

---

## 👥 Project Overview

**Objective:** Build a deep learning model to detect fake news in Nepali language using Multilingual BERT (mBERT)

**Model:** `bert-base-multilingual-cased` - Pre-trained on 104 languages including Nepali

**Dataset:** [Nepali Fake News Detection Dataset](https://www.kaggle.com/datasets/ashoknepal/nepali-fake-news-detection)

---

## 📋 Project Pipeline

```
┌─────────────┐    ┌──────────────────┐    ┌─────────────────┐    ┌───────────────────┐
│   Dataset   │ → │  Data Cleaning   │ → │  Train-Val-Test │ → │     Feature       │
│   Loading   │    │  & Preprocessing │    │     Split       │    │   Engineering     │
└─────────────┘    └──────────────────┘    └─────────────────┘    └───────────────────┘
                                                                           ↓
┌─────────────┐    ┌──────────────────┐    ┌─────────────────┐    ┌───────────────────┐
│ Comparison  │ ← │   Explainable    │ ← │   Evaluation    │ ← │     Model         │
│ & Analysis  │    │    AI (XAI)      │    │                 │    │    Training       │
└─────────────┘    └──────────────────┘    └─────────────────┘    └───────────────────┘
```

---

## 📊 Dataset Overview

### Source Files
- **8 CSV files** (`nepali_news_part_0001.csv` to `nepali_news_part_0008.csv`)
- Combined into a single DataFrame for processing

### Dataset Features
| Column | Description |
|--------|-------------|
| `news_id` | Unique identifier for each news article |
| `news_context` | The actual news text in Nepali |
| `label` | 0 = Real News, 1 = Fake News |
| `category` | News category (politics, sports, etc.) |
| `source_type` | Source of the news article |

### Data Cleaning Steps
1. ✅ Removed duplicate entries based on `news_id`
2. ✅ Dropped rows with missing `news_context` or `label`
3. ✅ Converted labels to integer type
4. ✅ Reset index for clean DataFrame

---

## 📈 Exploratory Data Analysis (EDA)

### Key Findings

#### 1. Label Distribution
- **Binary Classification Task**: Real (0) vs Fake (1)
- Examined class balance for potential imbalance issues

#### 2. Category Analysis
- Top 10 news categories identified
- Distribution of real/fake news across categories analyzed
- Stacked bar chart shows label distribution per category

#### 3. Text Statistics
| Metric | Description |
|--------|-------------|
| `text_length` | Character count per article |
| `word_count` | Word count per article |
| Average text length | Computed across all samples |
| Average word count | Computed across all samples |

#### 4. Visualizations Created
- 📊 Label Distribution Bar Chart
- 📊 Top Categories Bar Chart
- 📊 Label by Category (Stacked Bar)
- 📊 Text Length Distribution by Label (Histogram)
- 📊 Word Count Distribution by Label (Histogram)

---

## ✂️ Data Splitting Strategy

### Stratified Split Configuration
```
Total Dataset
     │
     ├── Training Set:    70%
     ├── Validation Set:  15%
     └── Test Set:        15%
```

### Why Stratified Split?
- ✅ Maintains label distribution across all sets
- ✅ Prevents data leakage
- ✅ Ensures representative samples in each split
- ✅ Reproducible with fixed random seed (SEED=42)

---

## 🔧 Feature Engineering & Tokenization

### mBERT Tokenizer
- **Model:** `bert-base-multilingual-cased`
- **Max Length:** 256 tokens
- **Truncation:** Enabled for longer texts
- **Padding:** Dynamic (handled by DataCollator)

### HuggingFace Datasets
```python
DatasetDict({
    'train':      Dataset(...),
    'validation': Dataset(...),
    'test':       Dataset(...)
})
```

### Tokenization Process
1. Input: Raw Nepali text (`news_context`)
2. Output: Token IDs, Attention Masks
3. Removed original text column after encoding

---

## 🧠 Model Architecture

### Multilingual BERT (mBERT)

```
┌──────────────────────────────────────────────────┐
│           bert-base-multilingual-cased           │
├──────────────────────────────────────────────────┤
│  • 12 Transformer Layers                         │
│  • 768 Hidden Size                               │
│  • 12 Attention Heads                            │
│  • ~110M Parameters                              │
│  • Trained on 104 Languages (including Nepali)   │
└──────────────────────────────────────────────────┘
                        ↓
┌──────────────────────────────────────────────────┐
│         Classification Head (2 Labels)           │
├──────────────────────────────────────────────────┤
│  • Linear Layer: 768 → 2                         │
│  • Softmax Activation                            │
│  • Output: [P(Real), P(Fake)]                    │
└──────────────────────────────────────────────────┘
```

### Why mBERT?
- ✅ Pre-trained on multilingual data including Nepali
- ✅ Strong transfer learning capabilities
- ✅ Handles low-resource languages well
- ✅ State-of-the-art for text classification

---

## ⚙️ Training Configuration

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| **Epochs** | 2 |
| **Batch Size** | 8 |
| **Learning Rate** | 2e-5 |
| **Weight Decay** | 0.01 |
| **Warmup Ratio** | 0.1 |
| **Optimizer** | AdamW (default) |

### Training Strategy
- **Evaluation:** After each epoch
- **Best Model:** Selected based on F1-score
- **Checkpointing:** Save best 2 checkpoints
- **Early Stopping:** Load best model at end

### Reproducibility
```python
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
set_seed(SEED)
```

---

## 📊 Evaluation Metrics

### Metrics Computed

| Metric | Description | Formula |
|--------|-------------|---------|
| **Accuracy** | Overall correctness | (TP + TN) / Total |
| **Precision** | Positive predictive value | TP / (TP + FP) |
| **Recall** | True positive rate | TP / (TP + FN) |
| **F1-Score** | Harmonic mean | 2 × (P × R) / (P + R) |
| **ROC-AUC** | Area under ROC curve | Discrimination ability |

### Confusion Matrix
```
              Predicted
              Real    Fake
Actual Real   TN      FP
       Fake   FN      TP
```

### Visualizations
- 📈 **Confusion Matrix Heatmap** - Shows prediction distribution
- 📈 **ROC Curve** - Plots TPR vs FPR with AUC score
- 📈 **Precision-Recall Curve** - Shows precision-recall tradeoff

---

## 🔍 Explainable AI (XAI)

### Why XAI?
- Understanding **why** the model makes specific predictions
- Building trust in model decisions
- Identifying potential biases
- Debugging model behavior

### 1. SHAP (SHapley Additive exPlanations)

**Concept:** Based on game theory - calculates contribution of each feature (token) to the prediction

**Implementation:**
```python
explainer = shap.Explainer(shap_predict_proba, tokenizer)
shap_values = explainer(sample_texts)
shap.plots.text(shap_values)
```

**Output:**
- Token-level attribution scores
- Red = Contributes to FAKE prediction
- Blue = Contributes to REAL prediction

### 2. LIME (Local Interpretable Model-agnostic Explanations)

**Concept:** Explains individual predictions by approximating the model locally with an interpretable model

**Implementation:**
```python
lime_explainer = LimeTextExplainer(class_names=["Real", "Fake"])
explanation = lime_explainer.explain_instance(text, predict_fn, num_features=10)
```

**Output:**
- Top 10 most influential words/features
- Feature importance weights
- Direction of influence (→ Fake or → Real)

---

## 📁 Test Dataset Creation

### Requirements
- 100 balanced samples for group testing
- 50 Real news + 50 Fake news

### Implementation
```python
def create_test_dataset(df, n_per_class=50):
    real_samples = df[df["label"] == 0].sample(n=n_per_class)
    fake_samples = df[df["label"] == 1].sample(n=n_per_class)
    test_data = pd.concat([real_samples, fake_samples])
    return test_data.sample(frac=1)  # Shuffle
```

### Output File
- **Filename:** `test_dataset_100.csv`
- **Columns:** `news_id`, `news_context`, `label`, `category`, `source_type`

---

## 💾 Model Persistence

### Local Storage
```python
OUTPUT_DIR = "outputs/mbert-nepali-fake-news"
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
```

### Google Drive Integration (for Colab)
```python
DRIVE_MODEL_PATH = "/content/drive/MyDrive/NepaliNewsModel"
model.save_pretrained(DRIVE_MODEL_PATH)
tokenizer.save_pretrained(DRIVE_MODEL_PATH)
```

### Saved Artifacts
- ✅ Model weights (`pytorch_model.bin` / `model.safetensors`)
- ✅ Tokenizer files
- ✅ Model config (`config.json`)
- ✅ Label mapping (`label_map.json`)

---

## 🎮 Interactive Demo

### Inference Function
```python
def predict_texts(texts):
    # Tokenize → Model Forward Pass → Softmax → Predictions
    return [{"text": t, "fake_prob": p, "pred_label": label} for ...]
```

### Demo Function Features
- 📰 Displays input text (truncated)
- 🎯 Shows prediction label (REAL/FAKE)
- 📊 Displays probability scores
- 📊 Visual confidence bar
- ⚠️ Warning message for fake news

### Usage
```python
demo_predict("पाठ यहाँ राख्नुहोस्...")
```

---

## ✅ Project Completion Checklist

| Component | Status |
|-----------|:------:|
| Dataset Loading & Preprocessing | ✅ |
| Exploratory Data Analysis (EDA) | ✅ |
| Train-Validation-Test Split | ✅ |
| Feature Engineering (Tokenization) | ✅ |
| mBERT Model Training | ✅ |
| Evaluation Metrics | ✅ |
| Confusion Matrix | ✅ |
| ROC Curve & PR Curve | ✅ |
| SHAP Explainability | ✅ |
| LIME Explainability | ✅ |
| Google Drive Save/Load | ✅ |
| 100-Sample Test Dataset | ✅ |
| Interactive Demo | ✅ |

---

## 🔮 Future Improvements

1. **Extended Training**
   - Train for more epochs (3-5)
   - Larger batch sizes with gradient accumulation

2. **Model Comparison**
   - XLM-RoBERTa for comparison
   - IndicBERT for Indic languages

3. **Advanced Preprocessing**
   - Nepali-specific text normalization
   - Handle Unicode variations

4. **Deployment**
   - Web application with Gradio/Streamlit
   - REST API with FastAPI
   - Mobile app integration

5. **Data Augmentation**
   - Back-translation
   - Synonym replacement for Nepali

---

## 🛠️ Technical Stack

| Category | Technology |
|----------|------------|
| **Language** | Python 3.x |
| **Deep Learning** | PyTorch |
| **Transformers** | HuggingFace Transformers |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **XAI** | SHAP, LIME |
| **ML Utilities** | Scikit-learn |
| **Environment** | Jupyter Notebook / Google Colab |

---

## 📚 References

1. **mBERT Paper:** Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
2. **SHAP:** Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions"
3. **LIME:** Ribeiro et al., "Why Should I Trust You?: Explaining the Predictions of Any Classifier"
4. **Dataset:** Kaggle - Nepali Fake News Detection Dataset

---

## 🙏 Thank You!

### Questions?

---

*Cloud Computing Project - Nepali Fake News Detection using mBERT*
