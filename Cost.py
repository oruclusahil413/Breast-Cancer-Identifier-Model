import numpy as np

def sigmoid(z):
    z = np.clip(z,-500,500 )
    expo=np.exp(-z)

    return 1/(1+expo)

def cost_function(w,b,X,Y,
                  reg_lambda):

    m = X.shape[0]
    z = X @ w + b
    f_wb = np.clip(sigmoid(z), 1e-15, 1 - 1e-15)

    data_loss = (-1 / m) * np.sum(Y * np.log(f_wb) + (1 - Y) * np.log(1 - f_wb))
    reg_cost = (reg_lambda / (2 * m)) * np.sum(w ** 2)

    sum=data_loss + reg_cost
    return sum

def Prediction(w,b,X,threshold=0.5):

    z=np.dot(X,w) + b
    z=np.clip(z,-500,500)

    f_wb=sigmoid(z)
    f_wb=np.clip(f_wb,1e-15,1 - 1e-15)

    return f_wb
    # if f_wb>threshold:
    #     return 1
    # else:
    #     return 0