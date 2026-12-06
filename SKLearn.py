from sklearn.model_selection import train_test_split
from Data_Cleaning import df
"TEST TRAIN SPLIT"

X=df.drop(columns=["diagnosis"]).values
Y=df["diagnosis"].values
# print(X.shape,Y.shape)
Y=Y.reshape(569,1)

"60 % vs 40 %"
X_train,X_temp,Y_train,Y_temp=train_test_split(

    X,Y,test_size=0.4,random_state=0,stratify=Y
)

X_cv,X_test,Y_cv,Y_test=train_test_split(

    X_train,Y_train,test_size=0.5,random_state=0,stratify=Y_train
)

# X_train,X_cv,X_test