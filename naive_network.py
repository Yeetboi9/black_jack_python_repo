import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.ma.core import transpose


#this neural network only uses the first 8000 samples as it's sample set, and does not use any averages
def sigmoid(v):
    for j in range(np.size(v)):
        v[j][0]=1/(1 + np.exp(- v[j][0]))

    return v



input_sample=pd.read_csv('input_vect_df.csv')
output_sample=pd.read_csv('blkjckhands.csv')

L2_regularisation=0.001
L2=L2_regularisation

w1=L2*np.random.rand(10,31)
w2=L2*np.random.rand(5,10)
w3=L2*np.random.rand(1,5)

b1=L2*np.random.rand(10,1)
b2=L2*np.random.rand(5,1)
b3=L2*np.random.rand(1)

sample_list=[x for x in range(8000)]
plot_list=[]


#Iterations counter

iterations=800
n=iterations

for i in range(n):
#Getting input vector
    sample_no=random.randint(0, len(sample_list)-1)
    sample_list.pop(sample_no)
    input_rows = input_sample.iloc[6*sample_no:sample_no+6]
    input_vect = input_rows[["card1", "card2", "card3", "card4", "card5"]].to_numpy()
    input_vect = input_vect.reshape(-1)
    dl_pile_card = int(input_sample.iloc[6*sample_no]["dealcard1"])
    input_vect = np.append(input_vect, dl_pile_card)
    input_vect=0.05*input_vect
    input_vect=np.resize(input_vect,(31,1))
    output=0.05*float(output_sample.iloc[6*sample_no]["sumofdeal"])
    output=np.array([[output]])
    x=input_vect

    #Forward pass

    a1=np.dot(w1,x)+b1
    a1=sigmoid(a1)
    a2=np.dot(w2,a1)+b2
    a2=sigmoid(a2)
    a3=np.dot(w3,a2)+b3
    y_prime=a3

    #Cost function
    L=abs(y_prime-output)/output
    Cost=np.sum(L)/(np.size(L))
    plot_list.append(Cost)

    #Backpropagation

    learning_rate=0.001
    k=learning_rate

    #Layer 3

    delta3=2*(y_prime-output)
    w3_prev=w3
    w3=w3-k*delta3*np.transpose(a2)
    b3=b3-k*delta3

    #Layer 2
    delta2=np.dot(np.transpose(w3_prev),delta3)*a2*(np.ones((5,1))-a2)
    w2_prev=w2
    w2=w2-k*np.dot(delta2,np.transpose(a1))
    b2=b2-k*delta2

    #Layer 1
    delta1=np.dot(np.transpose(w2_prev),delta2)*a1*(np.ones((10,1))-a1)
    w1=w1-k*np.dot(delta1,transpose(x))
    b1=b1-k*delta1


#Plot iteration vs error
x_points=np.array([x for x in range(n)])
y_points=np.array(plot_list)
plt.plot(x_points,y_points)
plt.show()