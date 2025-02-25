import pandas as pd
from torch.utils.data import Dataset
import torch

def breastw_preprocess(path_file):
    # read file
    df = pd.read_csv(path_file)
    df = df.dropna()
    df['Class'] = df['Class'].replace({'benign': 1, 'malignant': 0})
    print(len(df))
    return df
   
    
class BreastwDataset(Dataset):
    def __init__(self, path_file):
        
        df = breastw_preprocess(path_file)

        # 筛选出输入模型的特征和标签
        continuous_features = ['Clump_Thickness', 'Cell_Size_Uniformity', 'Cell_Shape_Uniformity', 'Marginal_Adhesion', 'Single_Epi_Cell_Size', 
                                'Bare_Nuclei', 'Bland_Chromatin', 'Normal_Nucleoli', 'Mitoses']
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
        self.cat_features = torch.tensor(categorical_df.values, dtype=torch.int64)
        self.label_features = torch.tensor(label_features.values, dtype=torch.float32)


    def __len__(self):
        return self.label_features.size(0)
    

    def __getitem__(self, idx):
        return self.num_features[idx], self.cat_features[idx], self.label_features[idx]