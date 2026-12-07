import numpy as np

from SKLearn import (X_train,X_cv,X_test,
                     Y_train,Y_cv,Y_test)
from  Cost import sigmoid,cost_function
from Gradient import Gradient,Gradient_Descend
from Model_Visualisation import Visualise_Cost_LP,Visualise_Learning_Rate

reg_lambda=0
w = np.zeros(X_train.shape[1])
b = 0.0
cost=cost_function(w,b,X_train,Y_train,reg_lambda)
# print(cost)

alpha=0.01
num_of_iterations=1000

w,b,J_cost,Num=Gradient_Descend(w,b,X_train,Y_train,num_of_iterations,alpha,reg_lambda)
print(f"W  :  {w}")
print(f"b  :  {b}")

Visualise_Cost_LP(J_cost, Num)
Visualise_Learning_Rate(X_train, Y_train, num_of_iterations,reg_lambda)
