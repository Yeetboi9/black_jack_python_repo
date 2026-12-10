# black_jack_python_repo
Code for creating simple neural networks to predict the dealer's hand for a 5 player game.
Please send any suggestions for new functions in the custom creator.
All data for each game comes from https://www.kaggle.com/datasets/mojocolors/900000-hands-of-blackjack-results.
All code is written by me with no assistance with AI. 

Pr-requisites:
Ensure you have the NumPy, Matplotlib and Pandas packages installed
Ensure you have extracted the 2 zip files given, and import the naive_network_custom_creator file, preferably as nncc

Functions in the custom creator:

network function takes in arguments (L2 ,n ,rate ,layers ) 
 - L2 and rate arguments must be floats with values greater than 0 but less than 1
 - n must be a positive integer and layers must be a list of positive integers
 - Outputs a network trained for n iterations with the specified number of hidden layers
 - The input vector length and output are fixed vales of 31 and 1 respectively
 - Networks generated from this function can be used in the following functions
   
draw_network function takes in argument v, where v is a network generated from the network function, and draws network using matplotlib

error_graph function takes in argument v, where v is a network generated from the network function, and draws the graph of iterations vs 
relative error for each network using matplotlib

   
 

