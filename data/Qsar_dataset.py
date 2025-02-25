import pandas as pd
from torch.utils.data import Dataset
import torch

def qsar_preprocess(path_file):
    # read file
    df = pd.read_csv(path_file)
    df = df.dropna()
    categorical_features = []

    for feature in categorical_features:
        df[feature], _ = pd.factorize(df[feature])

    df['Class'] = df['Class'].replace({1: 0, 2: 1})
    print(len(df))
    return df
   
    
class QsarDataset(Dataset):
    def __init__(self, path_file):
        
        df = qsar_preprocess(path_file)

        # 筛选出输入模型的特征和标签
        continuous_features = ['V1', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10', 'V11', 'V12', 'V13', 'V14', 'V15',
                               'V16', 'V17', 'V18', 'V19', 'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28',
                               'V29', 'V30', 'V31', 'V32', 'V33', 'V34', 'V35', 'V36', 'V37', 'V38', 'V38', 'V39', 'V40', 'V41']
        categorical_features = []

        label_col = 'Class'

        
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