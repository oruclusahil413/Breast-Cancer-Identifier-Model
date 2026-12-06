import pandas as pd
import numpy as np

Dataframe = pd.read_csv("data.csv")

df=Dataframe.drop(columns=["id","Unnamed: 32"],errors="ignore")

df=df.drop_duplicates()

df=df.dropna()

# print(df.head(10))

Mapping={"M":1,"B":0}
df["diagnosis"]=df["diagnosis"].map(Mapping)

# print(df.head(10))

Cnt=df.shape[0]
Crt=df.shape[1]

# print("Amount of rows",Cnt)
# print("Amount of columns",Crt)

train=int(Cnt*6/10)
cross_validation=int(Cnt*2/10)
test=Cnt-(train+cross_validation)
# print(np.sum([train, cross_validation, test]))

