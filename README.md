# Emotion Detection from Text using NLP and Machine Learning

A machine learning project that processes written text and classifies it into an emotion category. The notebook uses text preprocessing, two feature-extraction approaches, and a Multinomial Naive Bayes classifier.

## Project Overview

The notebook works with a labelled text dataset stored in `train.txt`. It contains 16,000 text records and an `emotion` label for each record.

The workflow includes:
1. Loading the dataset with Pandas.
2. Checking for missing values.
3. Mapping emotion labels to numeric values.
4. Cleaning text by converting it to lowercase and removing punctuation, digits, URLs, non-ASCII characters (including many emojis), and English stopwords.
5. Splitting the data into training and testing sets.
6. Converting text into numerical features using CountVectorizer (Bag of Words) and TfidfVectorizer.
7. Training a Multinomial Naive Bayes classifier.

## Project Name

**Emotion Detection from Text using NLP and Machine Learning**

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn

## Dataset

The notebook reads a file named `train.txt` using a semicolon (`;`) separator and assigns the columns `text` and `emotion`.

Expected format:

```text
text;emotion
I feel happy today;joy
I feel upset; sadness
```

The actual dataset should be placed in the same directory as the notebook. The example above is illustrative; use the original dataset's exact label names and delimiter.

## How to Run

1. Clone or download this repository.
2. Place `main(5).ipynb` and `train.txt` in the project directory.
3. Install the required packages:

   ```bash
   pip install numpy pandas matplotlib seaborn nltk scikit-learn jupyter
   ```

4. Open the notebook:

   ```bash
   jupyter notebook
   ```

5. Run the notebook cells from top to bottom.

NLTK downloads the `stopwords` and `punkt` resources in the notebook.

## Model and Evaluation

The notebook trains a `MultinomialNB` classifier using:
- **Bag of Words:** `CountVectorizer`
- **TF-IDF:** `TfidfVectorizer`

The saved notebook outputs show:
- Bag of Words test accuracy: **76.81%**
- TF-IDF section output: **74.91%**, but this is calculated against the training labels after the notebook fits the TF-IDF vectorizer separately on the test text. It is not a valid held-out test accuracy and should not be compared with the Bag of Words test score.

### Important correction for the TF-IDF section

Fit the vectorizer on training text, then use the same fitted vectorizer to transform test text. Finally, predict on the test features and compare with `y_test`:

```python
tf_idf_vectorizer = TfidfVectorizer()

x_train_tf = tf_idf_vectorizer.fit_transform(X_train)
x_test_tf = tf_idf_vectorizer.transform(X_test)

nb2_model = MultinomialNB()
nb2_model.fit(x_train_tf, y_train)

y_pred = nb2_model.predict(x_test_tf)
print(accuracy_score(y_test, y_pred))
```

Re-run this corrected section to obtain the proper TF-IDF test accuracy.

## Current Scope

This repository represents a notebook-based NLP classification experiment. It does not currently include a deployed web application or a user interface.

## Future Improvements

- Compare additional classification algorithms such as Logistic Regression and Support Vector Machines.
- Evaluate the models with a confusion matrix, precision, recall, and F1-score.
- Tune model hyperparameters.
- Save the trained vectorizer and model for reuse.
- Build a simple application for entering text and viewing the predicted emotion.
