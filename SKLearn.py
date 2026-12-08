from sklearn.model_selection import train_test_split
from Data_Cleaning import df
import numpy as np
import pandas as pd
import os
"TEST TRAIN SPLIT"

X=df.drop(columns=["diagnosis"]).values
Y=df["diagnosis"].values
# print(X.shape,Y.shape)

"60 % vs 40 %"
X_train,X_temp,Y_train,Y_temp=train_test_split(

    X,Y,test_size=0.4,random_state=0,stratify=Y
)

X_cv,X_test,Y_cv,Y_test=train_test_split(

    X_temp,Y_temp,test_size=0.5,random_state=0,stratify=Y_temp
)
"Standartizing X_train and X_test/X_cv according to train"

Mean=np.mean(X_train,axis=0)
Std=np.std(X_train,axis=0)

X_train=(X_train-Mean)/Std
X_test=(X_test-Mean)/Std
X_cv=(X_cv-Mean)/Std

def SaveDividedCsv(X_train, Y_train, X_cv, Y_cv, X_test, Y_test):

    if (os.path.exists("train.csv") and
            os.path.exists("test.csv")
            and os.path.exists("cv.csv")):
        return 1

    else:
        datasets = [
            ("train.csv", X_train, Y_train),
            ("cv.csv", X_cv, Y_cv),
            ("test.csv", X_test, Y_test)
        ]

        columns = df.drop(columns=["diagnosis"]).columns

        for filename, X_data, Y_data in datasets:

            split_df = pd.DataFrame(X_data, columns=columns)
            split_df["diagnosis"] = Y_data
            split_df.to_csv(filename, index=False)

