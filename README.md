# IMDb Movie Review Sentiment Analysis

An Introduction to Machine Learning project for **AINT 3411** at Prince Mohammad Bin Fahd University.

## Project Overview

This project classifies IMDb movie reviews as either **positive** or **negative**. It compares traditional machine-learning models using TF-IDF features and includes an completed DistilBERT subset experiment.

The completed models are:

- Multinomial Naive Bayes
- Logistic Regression
- Tuned Logistic Regression
- DistilBERT 

## Team Members

| Student | ID |
|---|---:|
| Reem Abdulrahman | 202300733 |
| Joudi Alanazi | 202300669 |
| Lamar Alghamdi | 202301039 |
| Reyoof AlQanass | 202300424 |

## Dataset

The project uses the **IMDb Dataset of 50K Movie Reviews**.

**Download URL:**  
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

**Original academic source:**  
https://ai.stanford.edu/~amaas/data/sentiment/

The Kaggle page lists the license as **Other (specified in description)**.

### Dataset Summary

- Original records: 50,000
- Columns: `review` and `sentiment`
- Positive reviews: 25,000
- Negative reviews: 25,000
- Missing values: 0
- Exact duplicate rows: 418
- Records after duplicate removal: 49,582
- Final positive reviews: 24,884
- Final negative reviews: 24,698

## Dataset Setup

1. Download the ZIP file from Kaggle.
2. Extract `IMDB Dataset.csv`.
3. Upload the CSV file to the Google Colab `/content/` directory.
4. Make sure the dataset-loading cell contains:

```python
import pandas as pd

data = pd.read_csv("/content/IMDB Dataset.csv")
data.head()
```

We did not upload the dataset to GitHub because of its file size. To reproduce the project, download it from the provided Kaggle URL.

## Data Exploration

The exploration stage examined:

- Dataset dimensions and column types
- Missing values
- Exact duplicate rows
- Positive and negative sentiment counts
- Sentiment percentages
- Review-length statistics in words

The original dataset was exactly balanced, with 25,000 reviews in each class. Review lengths were strongly right-skewed, with a median of 173 words and a maximum of 2,470 words.

Three visualizations were produced:

1. Sentiment-count chart
2. Review-length histogram
3. Review-length boxplot by sentiment

## Data Preprocessing

The following preprocessing steps were applied:

- Removed 418 exact duplicate records
- Checked for missing and empty reviews
- Decoded HTML entities
- Removed HTML tags
- Converted text to lowercase
- Normalized unnecessary whitespace
- Encoded sentiment labels:
  - Negative = `0`
  - Positive = `1`

Negation words such as *not* and *never* were preserved because they can change the sentiment of a review.

## Train-Test Split

The cleaned dataset was divided using a reproducible stratified split:

- Training records: 39,665
- Testing records: 9,917
- Test size: 20%
- Random state: 42
- Stratification: Sentiment label

```python
train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

## Feature Extraction

TF-IDF converted the cleaned reviews into numerical features.

```python
TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.9,
    max_features=100000,
    sublinear_tf=True
)
```

The vectorizer used unigrams and bigrams and was fitted on the training data only to prevent data leakage.

- Vocabulary size: 100,000
- Training matrix: 39,665 × 100,000
- Testing matrix: 9,917 × 100,000
- Sparsity: approximately 99.75%

## Model Training

### Multinomial Naive Bayes

The Naive Bayes model used Laplace smoothing with `alpha=1.0`.

### Logistic Regression

The baseline Logistic Regression model used:

```python
LogisticRegression(
    C=1.0,
    max_iter=1000,
    solver="liblinear",
    random_state=42
)
```

### Hyperparameter Tuning

Five-fold stratified cross-validation tested:

```python
C = [0.1, 1.0, 3.0, 10.0]
```

The optimization metric was macro F1. The selected value was:

```python
C = 10.0
```

Mean cross-validation macro F1: **91.24%**

### DistilBERT

DistilBERT was fine-tuned on raw cleaned review text using Hugging Face Transformers and PyTorch.

- Model: `distilbert-base-uncased`
- Optimizer / learning rate: AdamW, 2e-5 (weight decay 0.01)
- Epochs: 2, batch size: [16], maximum sequence length: [128]
- Training data: stratified subset of [N] reviews from the training split
- Test data: stratified subset of 500 reviews from the test split
- Seed: 42
- Training time: about 1370 seconds (~23 minutes) on [device]

Because of limited hardware, DistilBERT was trained and tested on subsets rather than the full dataset. To keep the comparison fair, Naive Bayes and Logistic Regression were also re-evaluated on the same subsets.

## Results

The three TF-IDF models were evaluated on the full test set of 9,917 held-out reviews. The DistilBERT comparison used a 500-review test subset.

| Model | Test Accuracy | Macro F1 |
|---|---:|---:|
| Multinomial Naive Bayes | 88.71% | 88.71% |
| Logistic Regression — baseline | 90.71% | 90.71% |
| Logistic Regression — tuned | **91.37%** | **91.37%** |
| DistilBERT (500-review subset) | 81.00% | 80.97% |



Tuned Logistic Regression led on the full test set, improving accuracy by 0.66 percentage points over the baseline. On the 500-review subset, Multinomial Naive Bayes reached 85.8% accuracy, baseline Logistic Regression reached 84.0%, and DistilBERT reached 81.0% accuracy and 80.97% macro F1 after about 22 minutes of fine-tuning on 1,000 training reviews.

Recorded fitting times:

- Naive Bayes: approximately 0.10 seconds
- Baseline Logistic Regression: approximately 3.66 seconds
- DistillBERT: approximately 22 minutes

These times exclude TF-IDF transformation, cross-validation, and notebook setup.

## Evaluation

The project reports:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Classification reports
- Confusion matrices
- Model-comparison chart
- Misclassified-review examples

## Installation

The recommended environment is **Google Colab with Python 3**.

Install the required packages using:

```python
!pip install -q pandas numpy matplotlib seaborn scikit-learn openpyxl torch transformers accelerate joblib
```

A CPU runtime is sufficient for the classical models. A GPU runtime is recommended for DistilBERT.

## How to Reproduce the Project

1. Download `IMDB Dataset.csv` from the Kaggle URL.
2. Open `projectTemplate.ipynb` in Google Colab.
3. Upload the dataset to `/content/`.
4. Confirm that the loading cell uses `pd.read_csv()`.
5. Run Steps 1–9 sequentially.
6. Run Step 2 to reproduce the dataset statistics.
7. Run Step 3 to reproduce the three exploration figures.
8. Run Steps 4–5 for preprocessing and splitting.
9. Run Steps 6–7 to create TF-IDF features and train the baseline models.
10. Run Step 8 to tune Logistic Regression.
11. Run Step 9 to reproduce the comparison chart, confusion matrices, and error examples.

## Predicting a New Review

After running through Step 8, use:

```python
def predict_sentiment(review):
    cleaned_review = clean_text(review)
    prediction = search.best_estimator_.predict([cleaned_review])[0]
    return "Positive" if prediction == 1 else "Negative"

new_review = input("Enter a movie review: ")
print("Predicted sentiment:", predict_sentiment(new_review))
```

Example input:

```text
The movie was beautifully acted and surprisingly emotional.
```

Expected output format:

```text
Predicted sentiment: Positive
```

## Saving the Tuned Model

The tuned pipeline can be saved using:

```python
import joblib

joblib.dump(
    search.best_estimator_,
    "imdb_tuned_logistic_regression.joblib"
)
```

It can later be loaded using:

```python
model = joblib.load("imdb_tuned_logistic_regression.joblib")
prediction = model.predict(["The movie was excellent."])
```

Large model files should not be committed to GitHub unless Git Large File Storage is configured.

## Repository Structure

```text
movie-review-sentiment-analysis/
│
├── README.md
└── projectTemplate.ipynb
```

Recommended final structure:

```text
movie-review-sentiment-analysis/
│
├── README.md
├── IMDB_Sentiment_Analysis.ipynb
├── requirements.txt
└── .gitignore
```

## Team Contributions

- **Reem Abdulrahman:** Completed Steps 0–3, including dataset loading, exploration, review-length analysis, and three visualizations. Contributed to the report’s Abstract, Introduction/Related Work, Dataset Provenance, Table 2, and Exploration and Visualization sections.
- **Joudi Alanazi:** Completed Steps 4–5, including duplicate removal, text cleaning, label encoding, and the stratified train-test split.
- **Lamar Alghamdi:** Completed Steps 6–7, including TF-IDF feature extraction, baseline model training and evaluation, and the completed DistilBERT subset experiment.
- **Reyoof AlQanass:** Completed Steps 8–9, including Logistic Regression tuning, cross-validation, model comparison, confusion matrices, and critical analysis.

## Limitations

- The dataset contains only positive and negative labels; neutral sentiment is not represented.
- Four duplicate rows were detected after text normalization because different raw reviews became identical after cleaning.
- Very long reviews create a right-skewed length distribution.
- DistilBERT truncates reviews longer than 256 tokens.
- DistilBERT was trained on a subset, as it could not complete training on the full dataset.
- The results are limited to English-language IMDb reviews.
- Mixed reviews containing both praise and criticism can be difficult for the classical models.

## Future Work

Future improvements could include:

- Evaluating DistilBERT on the same held-out test set
- Testing negation-aware features
- Removing normalized duplicates before splitting
- Adding neutral or mixed sentiment labels
- Saving the final trained pipeline
- Creating a simple Streamlit or Gradio demonstration interface

## Academic Context

**Course:** AINT 3411 — Introduction to Machine Learning  
**Institution:** Prince Mohammad Bin Fahd University  
**Semester:** Fall 2026

This repository was created for educational purposes.
