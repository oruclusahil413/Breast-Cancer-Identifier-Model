import numpy as np
from SKLearn import (X_train,X_cv,X_test,
                     Y_train,Y_cv,Y_test)

def sigmoid(z):
    expo=np.exp(-z)

    return 1/(1+expo)

def cost_function(w,b,X,Y):

    m=X.shape[0]
    J_wb=0
    for i in range(m):
        z=np.dot(X[i],w) + b

        f_wb=sigmoid(z)
        val=1e-15
        f_wb=np.clip(f_wb,val,1-val)

        loss=( -Y[i] * np.log(f_wb)-
               (1-Y[i]) * np.log(1-f_wb) )

        J_wb+=loss

    return J_wb/m

w = np.zeros(X_train.shape[1])
b = 0.0
cost=cost_function(w,b,X_train,Y_train)
print(cost)