# Import Dependencies
import yaml
from joblib import dump, load
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import seaborn as sn
import matplotlib.pyplot as plt


class DiseasePrediction:

    # Initialize and Load the Config File
    def __init__(self, model_name=None):
        try:
            with open('./config.yaml', 'r') as f:
                self.config = yaml.safe_load(f)
        except:
            print("Error reading Config file...")

        self.verbose = self.config['verbose']

        self.train_features, self.train_labels, self.train_df = self._load_train_dataset()
        self.test_features, self.test_labels, self.test_df = self._load_test_dataset()

        self.model_name = model_name
        self.model_save_path = self.config['model_save_path']

    # Load Training Dataset
    def _load_train_dataset(self):
        df_train = pd.read_csv(self.config['dataset']['training_data_path'])
        cols = df_train.columns[:-2]
        train_features = df_train[cols]
        train_labels = df_train['prognosis']

        if self.verbose:
            print("Length of Training Data:", df_train.shape)
            print("Training Features:", train_features.shape)
            print("Training Labels:", train_labels.shape)

        return train_features, train_labels, df_train

    # Load Test Dataset
    def _load_test_dataset(self):
        df_test = pd.read_csv(self.config['dataset']['test_data_path'])
        cols = df_test.columns[:-1]
        test_features = df_test[cols]
        test_labels = df_test['prognosis']

        if self.verbose:
            print("Length of Test Data:", df_test.shape)
            print("Test Features:", test_features.shape)
            print("Test Labels:", test_labels.shape)

        return test_features, test_labels, df_test

    # Train Validation Split
    def _train_val_split(self):
        return train_test_split(
            self.train_features,
            self.train_labels,
            test_size=self.config['dataset']['validation_size'],
            random_state=self.config['random_state']
        )

    # Model Selection
    def select_model(self):
        if self.model_name == 'mnb':
            return MultinomialNB()
        elif self.model_name == 'decision_tree':
            return DecisionTreeClassifier(criterion=self.config['model']['decision_tree']['criterion'])
        elif self.model_name == 'random_forest':
            return RandomForestClassifier(n_estimators=self.config['model']['random_forest']['n_estimators'])
        elif self.model_name == 'gradient_boost':
            return GradientBoostingClassifier(n_estimators=self.config['model']['gradient_boost']['n_estimators'])

    # Train Model
    def train_model(self):
        X_train, X_val, y_train, y_val = self._train_val_split()
        clf = self.select_model()
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_val)
        accuracy = accuracy_score(y_val, y_pred)

        print("Validation Accuracy:", accuracy)

        dump(clf, self.model_save_path + self.model_name + ".joblib")

    # Test Model
    def make_prediction(self, saved_model_name):
        clf = load(self.model_save_path + saved_model_name + ".joblib")
        result = clf.predict(self.test_features)
        accuracy = accuracy_score(self.test_labels, result)
        report = classification_report(self.test_labels, result)
        return accuracy, report


if __name__ == "__main__":
    current_model_name = 'decision_tree'
    dp = DiseasePrediction(model_name=current_model_name)
    dp.train_model()
    test_accuracy, report = dp.make_prediction(current_model_name)
    print("\nModel Test Accuracy:", test_accuracy)
    print("\nClassification Report:\n", report)
