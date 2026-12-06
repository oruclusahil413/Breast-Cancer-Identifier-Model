import numpy as np
from SKLearn import X_train
def sigmoid(z):
    expo=np.exp(-z)

    return 1/(1+expo)

def cost_function(x_train[i],y_train[i]):