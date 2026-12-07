import numpy as np
from Cost import sigmoid,cost_function

def Gradient(w,b,X,Y,reg_lambda):

    m=X.shape[0]

    z=np.dot(X,w) +  b
    f_wb=sigmoid(z)

    error=f_wb-Y

    reg=(reg_lambda/m)

    dj_dw=(1/m) * np.dot(error,X) + np.dot(reg,w)
    dj_db=(1/m) * np.sum(error)

    return dj_dw,dj_db

def Gradient_Descend(w,b,
                     X,Y
                     ,num_of_iterations,alpha,reg_lambda):

    m=X.shape[0]
    w=w.copy()
    b=b

    J_cost=[]
    Num=[]

    for i in range(0,num_of_iterations):

        dj_dw,dj_db=Gradient(w,b,X,Y,reg_lambda=reg_lambda)

        w=w - alpha * dj_dw
        b=b - alpha * dj_db

        if i % 10==0:

            Num.append(i)
            J_cost.append(cost_function(w,b,X,Y,reg_lambda=reg_lambda))

    return w,b,J_cost,Num


