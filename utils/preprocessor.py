import pandas as pd

class DataPreprocessor:
    def __init__(self, file_path):
        self.file_path = file_path

    def load_data(self):
        data = pd.read_csv(self.file_path)
        return data

    def split_features_target(self, data):
        X = data.iloc[:, :-1].values
        y = data.iloc[:, -1].values
        return X, y

    def preprocess(self):
        data = self.load_data()
        X, y = self.split_features_target(data)
        return X, y