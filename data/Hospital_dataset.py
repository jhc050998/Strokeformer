import pandas as pd
from torch.utils.data import Dataset
import torch


def hospital_preprocess(path_file):
    # read file
    df = pd.read_excel(path_file, header=1)
    # 修改TOAST分型的数据
    df['TOAST分型'] = df['TOAST分型'].replace(['大'], 0)
    df['TOAST分型'] = df['TOAST分型'].replace(['小'], 1)
    df['TOAST分型'] = df['TOAST分型'].replace(['心源性', '心源', '心'], 2) 

    # 清洗数据，删除特定列包含非数字的行
    columns_to_check = df.columns.tolist()
    columns_to_check.pop(0)  # 移除第一列
    df[columns_to_check] = df[columns_to_check].apply(pd.to_numeric, errors='coerce')
    # 删除有缺失数据的行
    df = df.dropna() 
    
    # 有两行不正确的数据，判断是错误数据,所以在这里删掉了
    df = df[df['TG'] < 20]
    df['FEIS病灶'] = df['FEIS病灶'] - 1
    df['预后'] = df['预后'].apply(lambda x: 1 if x >= 4 else 0)

    # 正负样本的个数
    # positive_num = (df['预后'] == 1).sum()
    # negative_num = (df['预后'] == 0).sum()

    # print(positive_num, negative_num)

    print(len(df))
    return df
   
    
class HospitalDataset(Dataset):
    def __init__(self, path_file):
        
        df = hospital_preprocess(path_file)

        # 筛选出输入模型的特征和标签
        continuous_features = ['年龄', '溶栓前NIHSS评分']
        categorical_features = ['责任病灶部位', 'TOAST分型', 'SBI', '性别', '房颤', '高血压', '糖尿病', '吸烟', '饮酒', '循环一致性', '部位一致性','FEIS病灶']
        label_col = '预后'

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
