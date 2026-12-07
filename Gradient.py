import numpy as np
from Cost import sigmoid,cost_function

def Gradient(w,b,X,Y):

    m=X.shape[0]
    dj_dw=0
    dj_db=0

    for i in range(0,m):

        z=np.dot(X[i],w) +  b
        f_wb=sigmoid(z)

        error=f_wb-Y[i]

        dj_dw_i=error * X[i]
        dj_db_i=error

        dj_dw+=dj_dw_i
        dj_db+=dj_db_i

    dj_dw=dj_dw/m
    dj_db=dj_db/m

    return dj_dw,dj_db

def Gradient_Descend(w,b,
                     X,Y
                     ,num_of_iterations,alpha):

    m=X.shape[0]
    w=w.copy()
    b=b

    J_cost=[]
    Num=[]

    for i in range(0,num_of_iterations):

        dj_dw,dj_db=Gradient(w,b,X,Y)

        w=w - alpha * dj_dw
        b=b - alpha * dj_db

        if i % 10==0:

            Num.append(i)
            J_cost.append(cost_function(w,b,X,Y))

    return w,b,J_cost,Num


