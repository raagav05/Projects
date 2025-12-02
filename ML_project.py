import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv('fpr.csv')  # Replace with your dataset
reviews = data['reviewTitle']
labels = data['isVerified']  # 0: Genuine, 1: Fake
# Encode labels
encoder = LabelEncoder()
labels = encoder.fit_transform(labels)
# Download necessary NLTK data
nltk.download('stopwords')
nltk.download('wordnet')
# Preprocessing
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
def preprocess_text(text):
    text = text.lower()  # Convert to lowercase
    text = ' '.join([lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words and word.isalpha()])
    return text
reviews = reviews.apply(preprocess_text)

# Feature Engineering
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X = vectorizer.fit_transform(reviews)
y = labels
# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Scale Features
scaler = StandardScaler(with_mean=False)  # For sparse matrix
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# Logistic Regression Model
lr_model = LogisticRegression()
lr_model.fit(X_train, y_train)
# Logistic Regression Predictions and Evaluation
lr_y_pred = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test, lr_y_pred)
print("Logistic Regression Accuracy:", lr_accuracy)
# Logistic Regression with Separate Parameter Grids
lr_param_grid_lbfgs = {
    'C': [0.01, 0.1, 1, 10, 100],
    'penalty': ['l2'],  # lbfgs supports only 'l2'
    'solver': ['lbfgs']
}
lr_param_grid_liblinear = {
    'C': [0.01, 0.1, 1, 10, 100],
    'penalty': ['l1', 'l2'],
    'solver': ['liblinear']
}
# Grid Search for lbfgs Solver
lr_grid_search_lbfgs = GridSearchCV(LogisticRegression(max_iter=1000), lr_param_grid_lbfgs, cv=3, scoring='accuracy')
lr_grid_search_lbfgs.fit(X_train_scaled, y_train)
print("Best Logistic Regression Parameters (lbfgs):", lr_grid_search_lbfgs.best_params_)
print("Best Logistic Regression Accuracy (lbfgs):", lr_grid_search_lbfgs.best_score_)

# Grid Search for liblinear Solver
lr_grid_search_liblinear = GridSearchCV(LogisticRegression(max_iter=1000), lr_param_grid_liblinear, cv=3, scoring='accuracy')
lr_grid_search_liblinear.fit(X_train_scaled, y_train)
print("Best Logistic Regression Parameters (liblinear):", lr_grid_search_liblinear.best_params_)
print("Best Logistic Regression Accuracy (liblinear):", lr_grid_search_liblinear.best_score_)
# Naive Bayes Model
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
# Naive Bayes Predictions and Evaluation
nb_y_pred = nb_model.predict(X_test)
nb_accuracy = accuracy_score(y_test, nb_y_pred)
print("Naive Bayes Accuracy:", nb_accuracy)
# Naive Bayes Model
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
# Naive Bayes Predictions and Evaluation
nb_y_pred = nb_model.predict(X_test)
nb_accuracy = accuracy_score(y_test, nb_y_pred)
print("Naive Bayes Accuracy:", nb_accuracy)
# Hyperparameter Tuning for Naive Bayes
nb_param_grid = {'alpha': [0.01, 0.1, 0.5, 1, 5, 10]}
nb_grid_search = GridSearchCV(MultinomialNB(), nb_param_grid, cv=3, scoring='accuracy')
nb_grid_search.fit(X_train, y_train)
print("Best Naive Bayes Parameters (Grid Search):", nb_grid_search.best_params_)
print("Best Naive Bayes Accuracy (Grid Search):", nb_grid_search.best_score_)
nb_random_search = RandomizedSearchCV(MultinomialNB(), nb_param_grid, n_iter=len(nb_param_grid['alpha']), cv=3, scoring='accuracy', random_state=42)
nb_random_search.fit(X_train, y_train)
print("Best Naive Bayes Parameters (Random Search):", nb_random_search.best_params_)
print("Best Naive Bayes Accuracy (Random Search):", nb_random_search.best_score_)
# SVM Model
svm_model = SVC(kernel='rbf', C=10, gamma='scale')  # Using default parameters
svm_model.fit(X_train_scaled, y_train)
# SVM Predictions and Evaluation
svm_y_pred = svm_model.predict(X_test_scaled)
svm_accuracy = accuracy_score(y_test, svm_y_pred)
print("SVM Accuracy:", svm_accuracy)
# SVM Model - Baseline
svm_model = SVC(kernel='rbf', C=10, gamma='scale')  # Using baseline parameters
svm_model.fit(X_train_scaled, y_train)  # Train the model
# SVM Predictions and Evaluation - Baseline
svm_y_pred = svm_model.predict(X_test_scaled)
svm_accuracy = accuracy_score(y_test, svm_y_pred)
print("SVM Accuracy (Baseline):", svm_accuracy)
# Hyperparameter Tuning using GridSearchCV
svm_param_grid = {
    'C': [0.1, 1, 10, 100],  # Regularization parameter
    'kernel': ['linear', 'rbf'],  # Types of kernel
    'gamma': ['scale', 'auto']  # Kernel coefficient for rbf
}
svm_grid_search = GridSearchCV(SVC(), param_grid=svm_param_grid, cv=3, scoring='accuracy')
svm_grid_search.fit(X_train_scaled, y_train)

# Best Parameters from GridSearchCV
print("Best SVM Parameters (Grid Search):", svm_grid_search.best_params_)
print("Best SVM Accuracy (Grid Search):", svm_grid_search.best_score_)
# SVM Model - Best from GridSearchCV
best_svm_grid = svm_grid_search.best_estimator_
svm_grid_y_pred = best_svm_grid.predict(X_test_scaled)
svm_grid_accuracy = accuracy_score(y_test, svm_grid_y_pred)
print("SVM Tuned Accuracy (Grid Search):", svm_grid_accuracy)
# Hyperparameter Tuning using RandomizedSearchCV
svm_param_dist = {
    'C': [0.1, 1, 10, 100],  # Regularization parameter
    'kernel': ['linear', 'rbf'],  # Types of kernel
    'gamma': ['scale', 'auto']  # Kernel coefficient for rbf
}
svm_random_search = RandomizedSearchCV(SVC(), param_distributions=svm_param_dist, n_iter=10, cv=3, scoring='accuracy', random_state=42)
svm_random_search.fit(X_train_scaled, y_train)
# Best Parameters from RandomizedSearchCV
print("Best SVM Parameters (Random Search):", svm_random_search.best_params_)
print("Best SVM Accuracy (Random Search):", svm_random_search.best_score_)
# SVM Model - Best from RandomizedSearchCV
best_svm_random = svm_random_search.best_estimator_
svm_random_y_pred = best_svm_random.predict(X_test_scaled)
svm_random_accuracy = accuracy_score(y_test, svm_random_y_pred)
print("SVM Tuned Accuracy (Random Search):", svm_random_accuracy)
# KNN Model
knn_model = KNeighborsClassifier(n_neighbors=5, weights='uniform')  # Using default parameters
knn_model.fit(X_train, y_train)
# KNN Predictions and Evaluation
knn_y_pred = knn_model.predict(X_test)
knn_accuracy = accuracy_score(y_test, knn_y_pred)
print("KNN Accuracy:", knn_accuracy)
# KNN Model - Baseline
knn_model = KNeighborsClassifier(n_neighbors=5, weights='uniform')  # Default parameters
knn_model.fit(X_train_scaled, y_train)
# KNN Predictions and Evaluation - Baseline
knn_y_pred = knn_model.predict(X_test_scaled)
knn_accuracy = accuracy_score(y_test, knn_y_pred)
print("KNN Accuracy (Baseline):", knn_accuracy)
# Hyperparameter Tuning using GridSearchCV
knn_param_grid = {
    'n_neighbors': [3, 5, 7, 9, 11],  # Number of neighbors
    'weights': ['uniform', 'distance'],  # Weight function
    'metric': ['euclidean', 'manhattan', 'minkowski']  # Distance metric
}
knn_grid_search = GridSearchCV(KNeighborsClassifier(), param_grid=knn_param_grid, cv=3, scoring='accuracy')
knn_grid_search.fit(X_train_scaled, y_train)
# Best Parameters from GridSearchCV
print("Best KNN Parameters (Grid Search):", knn_grid_search.best_params_)
print("Best KNN Accuracy (Grid Search):", knn_grid_search.best_score_)
# KNN Model - Best from GridSearchCV
best_knn_grid = knn_grid_search.best_estimator_
knn_grid_y_pred = best_knn_grid.predict(X_test_scaled)
knn_grid_accuracy = accuracy_score(y_test, knn_grid_y_pred)
print("KNN Tuned Accuracy (Grid Search):", knn_grid_accuracy)
# Hyperparameter Tuning using RandomizedSearchCV
knn_param_dist = {
    'n_neighbors': range(1, 31),  # Larger range for neighbors
    'weights': ['uniform', 'distance'],  # Weight function
    'metric': ['euclidean', 'manhattan', 'minkowski']  # Distance metric
}
knn_random_search = RandomizedSearchCV(KNeighborsClassifier(), param_distributions=knn_param_dist, n_iter=10, cv=3, scoring='accuracy', random_state=42)
knn_random_search.fit(X_train_scaled, y_train)
# Best Parameters from RandomizedSearchCV
print("Best KNN Parameters (Random Search):", knn_random_search.best_params_)
print("Best KNN Accuracy (Random Search):", knn_random_search.best_score_)
# KNN Model - Best from RandomizedSearchCV
best_knn_random = knn_random_search.best_estimator_
knn_random_y_pred = best_knn_random.predict(X_test_scaled)
knn_random_accuracy = accuracy_score(y_test, knn_random_y_pred)
print("KNN Tuned Accuracy (Random Search):", knn_random_accuracy)
# Comparison with all tuned parameters
all_model_names = [
    'Logistic Regression (lbfgs)',
    'Logistic Regression (liblinear)',
    'Naive Bayes (Grid Search)',
    'Naive Bayes (Random Search)',
    'SVM (Tuned)',
    'KNN (Tuned)'
]
all_accuracies = [
    lr_grid_search_lbfgs.best_score_,
    lr_grid_search_liblinear.best_score_,
    nb_grid_search.best_score_,
    nb_random_search.best_score_,
    svm_grid_search.best_score_,
    knn_random_search.best_score_
]
# Visualization: All Tuned Model Accuracy Comparison
plt.bar(all_model_names, all_accuracies, color=['blue', 'blue', 'orange', 'orange', 'green', 'red'])
plt.title('All Tuned Model Accuracy Comparison')
plt.xlabel('Models')
plt.ylabel('Accuracy')
plt.xticks(rotation=45, ha='right')
plt.ylim(0, 1)
for i, acc in enumerate(all_accuracies):
    plt.text(i, acc + 0.02, f'{acc:.2f}', ha='center')
param_grid_svm = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf'], 'probability': [True]}
svm_grid_search = GridSearchCV(SVC(), param_grid_svm, cv=5)
svm_grid_search.fit(X_train_scaled, y_train)
from sklearn.ensemble import VotingClassifier
# Top models (Logistic Regression and SVM)
top_2_models = [
    ('Logistic Regression (lbfgs)', lr_grid_search_lbfgs.best_estimator_),
    ('SVM (Tuned)', svm_grid_search.best_estimator_)
]

# Create VotingClassifier with soft voting
hybrid_model = VotingClassifier(estimators=top_2_models, voting='soft')

# Train Hybrid Model
hybrid_model.fit(X_train_scaled, y_train)

# Predict with Hybrid Model
hybrid_y_pred = hybrid_model.predict(X_test_scaled)
# Evaluate Accuracy
hybrid_accuracy = accuracy_score(y_test, hybrid_y_pred)
print(f"Hybrid Model Accuracy (Logistic Regression + SVM): {hybrid_accuracy:.4f}")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

# Plot updated comparison with hybrid model
all_model_names.append('Hybrid Model (LR + SVM)')
all_accuracies.append(hybrid_accuracy)
plt.bar(all_model_names, all_accuracies, color=['blue', 'blue', 'orange', 'orange', 'green', 'red', 'purple'])
plt.title('Model Accuracy Comparison (Including Hybrid)')
plt.xlabel('Models')
plt.ylabel('Accuracy')
plt.xticks(rotation=45, ha='right')
plt.ylim(0, 1)
for i, acc in enumerate(all_accuracies):
    plt.text(i, acc + 0.02, f'{acc:.2f}', ha='center')
plt.show()
