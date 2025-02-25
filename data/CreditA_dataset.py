import pandas as pd
from torch.utils.data import Dataset
import torch

def credita_preprocess(path_file):
    df = pd.read_csv(path_file)
    df = df.dropna()

    categorical_features = ['A1', 'A4', 'A5', 'A6', 'A7', 'A9', 'A10', 'A12', 'A13']

    for feature in categorical_features:
        df[feature], _ = pd.factorize(df[feature])

    df['class'] = df['class'].replace({'+': 1, '-': 0})
    print(len(df))
    return df
   
    
class CreditADataset(Dataset):
    def __init__(self, path_file):
        
        df = credita_preprocess(path_file)

        # 筛选出输入模型的特征和标签
        continuous_features = [ 'A2', 'A3', 'A8', 'A11', 'A14', 'A15']
        categorical_features = ['A1', 'A4', 'A5', 'A6', 'A7', 'A9', 'A10', 'A12', 'A13']
        label_col = 'class'

        
        continuous_df = df[continuous_features]
        categorical_df = df[categorical_features]
        label_features = df[label_col]

        if continuous_features:
            # 归一化连续特征
            continuous_features = torch.tensor(continuous_df.values, dtype=torch.float32)
            continuous_features = (continuous_features - continuous_features.mean(dim=0)) / continuous_features.std(dim=0)
            self.num_features = continuous_features
        else:
            self.num_features = torch.tensor(continuous_df.values, dtype=torch.float32)
        self.cat_features = torch.tensor(categorical_df.values, dtype=torch.int32)
        self.label_features = torch.tensor(label_features.values, dtype=torch.float32)

    def __len__(self):
        return self.label_features.size(0)
    

    def __getitem__(self, idx):
        return self.num_features[idx], self.cat_features[idx], self.label_features[idx]