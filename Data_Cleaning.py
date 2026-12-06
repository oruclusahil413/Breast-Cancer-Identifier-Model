import pandas as pd

Dataframe = pd.read_csv("data.csv")

df=Dataframe.drop(columns=["id","Unnamed: 32"],errors="ignore")

df=df.drop_duplicates()

df=df.dropna()

# print(df.head(10))

Mapping={"M":1,"B":0}
df["diagnosis"]=df["diagnosis"].map(Mapping)

print(df.head(10))