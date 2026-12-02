# In this practical exercise, I will used MDP planning classical algorithms: 

#       1. track the calculation of the expected sum of rewards for each state via Value Iteration (VI). 
#       2. asses the effects of gamma and epsilon parameters
#       3. implement Policy iteration (PI) algorithm 
#       4. implement the Real-time Dynamic Programming (RTDP) algorithm

# To that, I will use the maze example in figures file.


## First, using the mdp_grid function we will define the transition and reward function to this maze MDP

import sys
import numpy as np
import matplotlib.pyplot as plt
from gen_scenario_maze import *
import time

"""
(Y,X)
| 00 01 02 ... 0X-1       'N' = North
| 10  .         .         'S' = South
| 20    .       .         'W' = West
| .       .     .         'E' = East
| .         .   .         'T' = Terminal
| .           . .         'O' = Obstacle
| Y-1,0 . . .   Y-1X-1
""" 
## Defining the grid size and (terminal) rewarded states
shape = [3,4]
rewards = [[0,3,1],[1,3,-1]]
obstacles = [[1,1]] 
terminals = [[0,3],[1,3]] # note this states are considered as terminal states
actions = ["north", "south", "west", "east"]

## The function in the following defines the transition and reward functions as matrices
## the parameter r is the reward associated with action cost for any move action
T, R = mdp_grid(shape=shape, terminals=terminals, r=0, rewards=rewards, obstacles=obstacles)

## Let's solve this problem using the Value Iteration (VI) and the Policy Iteration (PI) algorithm :

'''
    T: transition function (matrices)
    R: reward function (vectors)
    gamma: discount factor
    epsilon: precision
'''

def value_iteration(T, R, gamma, epsilon):  
    # initialises the value function Vtemp with the best reward 
    # among the actions like if no further decision step was possible
    V = np.zeros(R.shape[1])
    Vtemp = np.max(R,axis=0)
    
    n=0
    while np.linalg.norm(V-Vtemp)>epsilon:
        V = np.copy(Vtemp)
        # Bellman operator equation
        Vtemp = np.max((R + gamma*np.dot(T,V)), axis=0)
        n += 1
        
    # extracts the policy
    Pi = np.argmax((R + gamma*np.dot(T,V)), axis=0)
        
    return V, Pi, n

def policy_evaluation(Pi, T, R, gamma, epsilon):
    (nb_actions,nb_states) = R.shape
    V = np.max(R,axis=0)
    Vtemp = np.zeros(V.shape)
    while np.linalg.norm(V-Vtemp)>epsilon :
        V = np.copy(Vtemp)
        for s in range(nb_states):
            Vtemp[s] = R[Pi[s],s]+gamma*np.dot(T[Pi[s],s,:],V)
    return Vtemp        

def policy_iteration(T, R, gamma, epsilon):    
    # initialization
    # extract the greedy policy w.r.t. the reward function 
    Pi = np.argmax(R,axis=0)
    n=0
    # evaluate this policy, i.e. compute the associated value function
    Vtemp = policy_evaluation(Pi, T, R, gamma, epsilon)
    # compute the policy associated to the new value function
    Pitemp = np.argmax(R+gamma*np.dot(T,Vtemp),axis=0)
    
    print('iteration', n, '-> policy = ', Pitemp, '\n\t    -> value = ', Vtemp)
    while np.any(Pi != Pitemp) :
        Pi = np.copy(Pitemp)
        # policy evaluation 
        Vtemp = policy_evaluation(Pi, T, R, gamma, epsilon)
        # value improvement 
        V = np.max(R + gamma * np.dot(T, Vtemp), axis=0)
        # policy extraction
        Pitemp = np.argmax((R + np.dot(T,V)), axis=0)
        n += 1
        print('iteration', n, '-> policy = ', Pitemp, '\n\t    -> value = ', V) 

    # Once the policy converges it extracts the value and the final policy
    V = policy_evaluation(Pi, T, R, gamma, epsilon)    
    Pi = np.copy(Pitemp)
    return V, Pi, n


## Real-time Dynamic Programming algorithm :
# computes the Q value for all actions and states
def compute_Q(R,T,V,gamma):
    nb_actions = R.shape[0]
    nb_states = R.shape[1]
    Q = np.zeros((nb_actions,nb_states))
    for a in range(nb_actions):
        Q[a,:] = R[a,:] + gamma * np.dot(T[a,:], V)
    return Q

# computes the Q value for all actions given state s
def compute_Q_s(s,R,T,V,gamma):
    nb_actions = R.shape[0]
    Q = np.zeros((nb_actions,1))
    for a in range(nb_actions):
        Q[a] = R[a,s] + gamma * np.dot(T[a,s,:], V)
    return Q

def rtdp(T, R, gamma, start_state, goal_state = -1, cp_time=0.1):    
    # initialization
    # value function initialized as the reward function
    V = np.max(R,axis=0)
    Pi = np.argmax(R,axis=0)
    start_time = time.time()
    while ((time.time()-start_time) < cp_time):
        V, Pi = rtdp_trial(T, R, gamma, V, Pi, start_state)

    return V, Pi

def rtdp_trial(T, R, gamma, V, Pi, start_state, goal_state = -1):    
    state = start_state
    depth, Dmax = 0, 30
    while (state != goal_state):
        # computed the Q-value for the current state
        Q = compute_Q_s(state, R, T, V, gamma)
        # chooses the greedy action
        a_best = np.argmax(Q)
        # updates policy and value
        Pi[state] = a_best
        V[state] = Q[a_best]
        
        # defines the probability function to sample the next state
        probabilities = np.array(T[a_best,state,:]).tolist()
        next_state = np.random.choice(T.shape[1], 1, p = probabilities)
        
        if depth > Dmax:
            break
        state = next_state[0]
        depth = depth + 1
    
    
    # computes the Q-value for all states
    # Note this step is not on courses slides
    # we implemented it to extract the best Value and Policy
    Q = compute_Q(R, T, V, gamma)
    Pi = np.argmax(Q, axis=0)
    V = np.max(Q,axis=0)
    return V, Pi

## ---------Solving with PI and VI------------

T, R = mdp_grid(shape=shape, terminals=terminals, r=0, rewards=rewards, obstacles=obstacles)
gamma, epsilon = 0.95, 0.001

## Analyse the time needed for polciy computation
start_time = time.time()
V, Pi, n_iterations = policy_iteration(T, R, gamma, epsilon)
print('\n PI Number of iterations:', n_iterations)
print('\n PI Optimal actions')
print_policy(Pi, shape, obstacles=obstacles, terminals=terminals)
elapsed_time = time.time() - start_time
print('\n Time spent: ',  elapsed_time)

start_time2 = time.time()
## Analyse the time needed for polciy computation
V, Pi, n_iterations = value_iteration(T, R, gamma, epsilon)
print('\n VI Number of iterations:', n_iterations)
print('\n VI Optimal actions')
print_policy(Pi, shape, obstacles=obstacles, terminals=terminals)
elapsed_time = time.time() - start_time2
print('\n Time spent: ', elapsed_time )

## ---------Solving with RDTP ------------

# defines the grid world 
shape = [5,5]
rewards = [[1,2,-1],[2,1,-1],[2,2,1],[3,2,-1]]
obstacles = [[1,1],[1,3],[3,1],[3,3]]
terminals = [[1,2],[2,1],[2,2],[3,2]] # note this states are considered as terminal states

# defines a star state
start = sub2ind(shape, 2, 0)

# creates the transition and reward functions
T, R = mdp_grid(shape=shape, terminals=terminals, r=0, rewards=rewards, obstacles=obstacles)
gamma, epsilon = 0.95, 0.01

# launches RTDP
start_time_rtdp = time.time()
V, Pi = rtdp(T, R, gamma, start, cp_time=0.05) 
# prints the policy
elapsed_time = time.time() - start_time_rtdp
print('\n RTDP policy')
print_policy(Pi, shape, obstacles=obstacles, terminals=terminals)
print('\n Time spent: ',  elapsed_time)

# uses PI to compare rtdp policy result
start_time = time.time()
V, Pi, n_iterations = policy_iteration(T, R, gamma, epsilon)
print('\n PI Number of iterations:', n_iterations)
print('\n PI Optimal actions')
print_policy(Pi, shape, obstacles=obstacles, terminals=terminals)
elapsed_time = time.time() - start_time
print('\n Time spent: ',  elapsed_time)