import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.ma.core import transpose
import matplotlib as mpl

input_sample=pd.read_csv('input_vect_df.csv')
output_sample=pd.read_csv('blkjckhands.csv')
col_grad=plt.colormaps['YlOrRd'].resampled(10)

def sigmoid(v):
    for j in range(np.size(v)):
        v[j][0]=1/(1 + np.exp(- v[j][0]))

    return v


def plt_col_mat(v,x1,x2,y1,y2):
    b=v
    mx=np.max(np.abs(b))
    b=np.abs(b)/mx
    a=np.shape(v)
    for i in range(len(x1)):
        for j in range(len(x2)):
            plt.plot([x1[i],x2[j]],[y1[i],y2[j]],color=col_grad(b[j,i]))



def network(L2,n,rate,layers):


 if isinstance(L2,float)==False or  L2<=0 or L2>1:
      print("First argument must be a float with an absolute value less than 1")
      return 0
 elif isinstance(n,int)==False or n<=0:
     print("Second argument must be a positive integer")
     return 0
 elif isinstance(rate,float) == False or rate <= 0 or rate > 1:
         print("Third argument must be a float with an absolute value less than 1")
         return 0
 elif isinstance(layers,list)==False:
         print("Fourth argument must be a list of positive integers")
         return 0
 for i in range(len(layers)):
     if isinstance(layers[i],int)==False or layers[i]<=0:
         print("Fourth argument must be a list of positive integers")
         return 0


 w=[L2*np.random.rand(layers[i],layers[i-1]) for i in range(len(layers)) if i!=0]
 w.insert(0,L2*np.random.rand(layers[0],31))
 w.append(L2*np.random.rand(1,layers[len(layers)-1]))

 layers.append(1)
 b=[L2*np.random.rand(layers[i],1) for i in range(len(layers)) ]

 outputs=[]

 for i in range(n):
#Getting input vector
    sample_no=random.randint(0, 10**5)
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
    a=[]
    for i in range(len(layers)):
        if i==0:
            a.append(sigmoid(np.dot(w[0],x)+b[0]))
        elif i!=0 and i!=len(layers)-1 :
            a.append(sigmoid(np.dot(w[i],a[i-1])+b[i]))
        if i== len(layers)-1:
            a.append(np.dot(w[i],a[i-1])+b[i])


    #Cost function
    L=abs(a[len(layers)-1]-output)/output
    outputs.append(L)

    #Backpropagation
    k=rate
    delta=[0 for i in range(len(layers))]
    w_prev=w
    h=[len(layers)-i-1 for i in range(len(layers))]

    for i in range(len(layers)):
        if i==0:
            delta[i]=2*(a[h[i]]-output)
            w[h[i]]=w_prev[h[i]]-k*delta[i]*np.transpose(a[h[i]-1])
            b[h[i]] = b[h[i]] - k * delta[i]
        elif i!=0 and h[i] !=0:

            delta[i]=np.dot(np.transpose(w_prev[h[i-1]]),delta[i-1])  *a[h[i]]*(np.ones((np.size(a[h[i]]),1))-a[h[i]])
            w[h[i]]=w[h[i]]-k*np.dot(delta[i],np.transpose(a[h[i]-1]))
            b[h[i]]=b[h[i]]-k*delta[i]
        if h[i]==0:

            delta[i] = np.dot(np.transpose(w_prev[h[i-1]]), delta[i - 1])*a[h[i]]*(np.ones((np.size(a[h[i]]),1))-a[h[i]])
            w[h[i]] = w[h[i]] - k * np.dot(delta[i], np.transpose(x))
            b[h[i]] = b[h[i]] - k * delta[i]


 layers.pop(0)

 return ["network", w,b, outputs,layers]


def draw_network(v):
    if v[0]!="network":
        print( "Error, did not provide a valid network in the input")
        return 0


    fig, ax = plt.subplots(figsize=(6,10))
    input_x=[0 for x in range(31)]
    input_y=[31-2*x for x in range(31)]

    layer_px=[]
    layer_py=[]
    for i in range(len(v[2])):
     layer_px.append([4*i+4 for x in range(len(v[2][i]))])
     layer_py.append([len(v[2][i])-1-2*x for x in range(len(v[2][i]))])

    for i in range(len(v[2])-1):
        if i==0:
            plt_col_mat(v[1][0],input_x,layer_px[i],input_y,layer_py[i])
        else:
            plt_col_mat(v[1][i], layer_px[i-1], layer_px[i], layer_py[i-1], layer_py[i])

    plt_col_mat(v[1][len(v[2])-1],layer_px[len(v[2])-2], layer_px[len(v[2])-1], layer_py[len(v[2])-2], layer_py[len(v[2])-1])
    #plot edges



    #plot nodes
    plt.plot(input_x, input_y, 'o', color='black')
    plt.plot([4*len(v[2])], [0], 'o', color='black')
    for i in range(len(v[2])):
        plt.plot(layer_px[i],layer_py[i],'o',color='black')
    sm = mpl.cm.ScalarMappable(cmap='YlOrRd', norm=mpl.colors.Normalize(0, 1))
    plt.colorbar(sm,ax=ax,ticks=np.linspace(0,1,7),label='Relative weight of node',orientation='horizontal')
    plt.title('Network Diagram')
    plt.axis('off')
    plt.show()

def error_graph(v):
    if v[0]!="network":
        print( "Error, did not provide a valid network in the input")
        return 0
    plt.plot([n for n in range(len(v[3]))],(np.array(v[3])).flatten())
    plt.xlabel("Iterations")
    plt.ylabel("Relative error")
    plt.show()

