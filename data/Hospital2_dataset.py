import re
import torch
import pandas as pd
from torch.utils.data import Dataset


def hospital_preprocess(path_file):
    df = pd.read_excel(path_file, header=1)  # 可读 results [134 rows x 202 columns]

    df['性别'] = df['性别'].replace(['男'], 0)
    df['性别'] = df['性别'].replace(['女'], 1)

    df['TOAST分型'] = df['TOAST分型'].replace(['大动脉粥样硬化型'], 0)
    df['TOAST分型'] = df['TOAST分型'].replace(['小动脉闭塞型'], 1)
    df['TOAST分型'] = df['TOAST分型'].replace(['心源性栓塞'], 2)
    df['TOAST分型'] = df['TOAST分型'].replace(['其他原因', '不明原因'], 3)

    df['吸烟史'] = df['吸烟史'].replace(['从未吸烟'], 0)  # 2人无记录
    df['吸烟史'] = df['吸烟史'].replace(['现在吸烟', '曾经吸烟'], 1)
    df['饮酒史'] = df['饮酒史'].replace(['从不饮酒', '不详'], 0)
    df['饮酒史'] = df['饮酒史'].replace(['现在饮酒', '曾经饮酒'], 1)

    df['心电图检查结果'] = df['心电图检查结果'].replace(['正常'], 0)  # 10人无记录
    df['心电图检查结果'] = df['心电图检查结果'].replace(['异常'], 1)

    df['发病前mRS评分'] = df['发病前mRS评分'].replace(['完全没有症状'], 0)
    df['发病前mRS评分'] = df['发病前mRS评分'].replace(['尽管有症状；但未见明显障碍；能完成所有经常从事的职责和活动'], 1)
    df['发病前mRS评分'] = df['发病前mRS评分'].replace(['轻度残障；不能完成所有以前从事的活动，但能处理个人事物而不需帮助'], 2)
    df['发病前mRS评分'] = df['发病前mRS评分'].replace(['中度残障；需要一些协助，但行动不需要协助'], 3)
    df['发病前mRS评分'] = df['发病前mRS评分'].replace(['重度残障；离开他人协助不能行走，以及不能照顾自己的身体需要'], 4)
    df['发病前mRS评分'] = df['发病前mRS评分'].replace(['严重残障；卧床不起、大小便失禁，须持续护理和照顾'], 5)

    df['高血压已患病年数'] = df['高血压已患病年数'].replace([None], 0)
    df['糖尿病已患病年数'] = df['糖尿病已患病年数'].replace([None], 0)
    for i in range(134):
        if df['高血压已患病年数'][i] != 0:
            df.loc[i, '高血压已患病年数'] = 1
        if df['糖尿病已患病年数'][i] != 0:
            df.loc[i, '糖尿病已患病年数'] = 1
        df.loc[i, '发病-到院(ODT)时间'] = re.sub(r'[^\d.]', '', df.loc[i, '发病-到院(ODT)时间'])
        df.loc[i, '溶栓给药总量'] = re.sub(r'[^\d.]', '', df.loc[i, '溶栓给药总量'])
        df.loc[i, '患者体重'] = re.sub(r'[^\d.]', '', df.loc[i, '患者体重'])

    # 清洗数据，删除特定列包含非数字的行
    columns_to_check = df.columns.tolist()
    columns_to_check.pop(0)  # 移除第一列
    df[columns_to_check] = df[columns_to_check].apply(pd.to_numeric, errors='coerce')  # 字符串转数字
    df = df.dropna(subset=['年龄', '患者体重', '溶栓给药总量', '发病-到院(ODT)时间', '首次GCS评分', '溶栓前NIHSS评分 :',
                           '性别', '吸烟史', '饮酒史', '高血压已患病年数', '糖尿病已患病年数', '心电图检查结果',
                           '发病前mRS评分', 'TOAST分型', '溶栓后即刻NIHSS评分 :'])  # 移除有空数据的行

    df['溶栓后即刻NIHSS评分 :'] = df['溶栓前NIHSS评分 :'] - df['溶栓后即刻NIHSS评分 :']  # 确定标签“预后”，暂存于“溶栓后即刻NIHSS评分 :”
    df['溶栓后即刻NIHSS评分 :'] = df['溶栓后即刻NIHSS评分 :'].apply(lambda x: 1 if x >= 4 else 0)

    # -----------------------------------------------------------------------------------------

    '''for i in range(len(df)):
        print("序号：" + str(i+1) + ", ", end="")

        print("年龄: " + str(df['年龄'][i]) + ", ", end="")
        print("性别: " + str(df['性别'][i]) + ", ", end="")
        print("吸烟: " + str(df['吸烟史'][i]) + ", ", end="")
        print("饮酒: " + str(df['饮酒史'][i]) + ", ", end="")
        print("高血压: " + str(df['高血压已患病年数'][i]) + ", ", end="")
        print("糖尿病: " + str(df['糖尿病已患病年数'][i]) + ", ", end="")
        print("心电图: " + str(df['心电图检查结果'][i]) + ", ", end="")

        print("体重: " + str(df['患者体重'][i]) + ", ", end="")
        print("给药量: " + str(df['溶栓给药总量'][i]) + ", ", end="")
        print("mRS: " + str(df['发病前mRS评分'][i]) + ", ", end="")
        print("ODT: " + str(df['发病-到院(ODT)时间'][i]))
        print("GCS: " + str(df['首次GCS评分'][i]) + ", ", end="")
        print("TOAST: " + str(df['TOAST分型'][i]) + ", ", end="")
        print("NIHSS: " + str(df['溶栓前NIHSS评分 :'][i]) + ", ", end="")

        print("Target: " + str(df['溶栓后即刻NIHSS评分 :'][i]))'''

    # 年龄(n), 体重(n), 给药量(n), ODT(n), 首次GCS评分(n), 溶栓前NIHSS评分(n) [6]
    # 性别(c-2), 吸烟(c-2), 饮酒(c-2), 高血压(c-2), 糖尿病(c-2), 心电图(c-2), 发病前mRS评分(c-6), TOAST分型(c-4) [8]
    # cat_card = [2, 2, 2, 2, 2, 2, 6, 4]

    # positive_num, negative_num = (df['溶栓后即刻NIHSS评分 :'] == 1).sum(), (df['溶栓后即刻NIHSS评分 :'] == 0).sum()
    # print(positive_num, negative_num)  # 正负样本的个数
    # print(len(df))
    # print(df)
    return df


class HospitalDataset2(Dataset):
    def __init__(self, path_file):

        df = hospital_preprocess(path_file)

        # 筛选出输入模型的特征和标签
        continuous_features = ['年龄', '患者体重', '溶栓给药总量', '发病-到院(ODT)时间', '首次GCS评分', '溶栓前NIHSS评分 :']  # 6
        categorical_features = ['性别', '吸烟史', '饮酒史', '高血压已患病年数', '糖尿病已患病年数',
                                '心电图检查结果', '发病前mRS评分', 'TOAST分型']  # 8
        label_col = '溶栓后即刻NIHSS评分 :'

        continuous_df = df[continuous_features]
        categorical_df = df[categorical_features]
        label_features = df[label_col]

        if continuous_features:
            # 归一化连续特征
            continuous_features = torch.tensor(continuous_df.values, dtype=torch.float32)
            continuous_features = (continuous_features - continuous_features.mean(dim=0)) / continuous_features.std(
                dim=0)
            self.num_features = continuous_features
        else:
            self.num_features = torch.tensor(continuous_df.values, dtype=torch.float32)
        self.cat_features = torch.tensor(categorical_df.values, dtype=torch.int32)
        self.label_features = torch.tensor(label_features.values, dtype=torch.float32)

    def __len__(self):
        return self.label_features.size(0)

    def __getitem__(self, idx):
        return self.num_features[idx], self.cat_features[idx], self.label_features[idx]
