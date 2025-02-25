

from torch.utils.data import Dataset
import pandas as pd
import torch






class CovertypeDataset(Dataset):
    def __init__(self, path_file):
        # 预处理，无标签数据
        df = pd.read_csv(path_file)

        # 确定数值特征、类别特征以及目标的名称
        numerical_feature_name = ['Elevation', 'Aspect', 'Slope', 'Horizontal_Distance_To_Hydrology', 'Vertical_Distance_To_Hydrology', 
                            'Horizontal_Distance_To_Roadways', 'Hillshade_9am', 'Hillshade_Noon', 'Hillshade_3pm' ,'Horizontal_Distance_To_Fire_Points', ]
        categorical_feature_name = [f"Wilderness_Area{i}" for i in range(1, 5) ] + [f"Soil_Type{j}" for j in range(1, 41)]
       

     

        # 将DataFrame中的数据转换为张量
        numerical_features = torch.tensor(df[numerical_feature_name].values, dtype=torch.float32)
        self.categorical_features = torch.tensor(df[categorical_feature_name].values, dtype=torch.int64)
    

        # 数值特征进行最大最小标准化操作
        
        min_values = numerical_features.min(dim=0).values
        max_values = numerical_features.max(dim=0).values
        self.numerical_features_normalized = (numerical_features - min_values) / (max_values - min_values)

      


    def __len__(self):
        return self.categorical_features.size(0)


    def __getitem__(self, index):
        return self.numerical_features_normalized[index], self.categorical_features[index]
    


# 生成测试的csv
# df = pd.read_csv("covertype.csv")

# df_subset = df.head(200)

# df_subset.to_csv('test_covertype_dataset.csv', index=False)

# 测试
# test = CovertypeDataset(path_file="covertype.csv")
