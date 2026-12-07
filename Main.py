import numpy as np

from SKLearn import (X_train,X_cv,X_test,
                     Y_train,Y_cv,Y_test)
from  Cost import sigmoid,cost_function
from Gradient import Gradient,Gradient_Descend

w = np.zeros(X_train.shape[1])
b = 0.0
cost=cost_function(w,b,X_train,Y_train)
# print(cost)

alpha=0.001
num_of_iterations=300

Desc=Gradient_Descend(w,b,X_train,Y_train,num_of_iterations,alpha)
print(Desc)


