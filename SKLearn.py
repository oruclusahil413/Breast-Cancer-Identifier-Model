from sklearn.model_selection import train_test_split
from Data_Cleaning import df
import numpy as np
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
# X_train,X_cv,X_test