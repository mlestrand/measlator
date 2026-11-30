from simulator import DEFAULT_MSP_PARAMS, GroupedSEIR, calibrate_p, run_scenario, effective_R, contact_matrix
from copy import deepcopy
import numpy as np
import matplotlib.pyplot as plt

# the following setup can be adapted into a loop or function to run for multiple scenarios
# or we can incorporate the sliders here but this is the general framework for running things

# create base params 
params = deepcopy(DEFAULT_MSP_PARAMS)

# override params with our values 

n_grades = 9 # grades K to 8
grade_size = 300
classes_per_grade = 3
C_base, pop = contact_matrix([grade_size] * n_grades, classes_per_grade, 0.0, params['contacts_per_day'], params['same_grade_share'], params['grade_contact_falloff']) # baseline contact matrix 

# the following are lists with values for each group e.g. [K-1,K-2,K-3,1-1,1-2,1-3,...8-1,8-2,8-3]
# length of each list should be n where n is the number of groups 
params['population'] = pop # pop size for each group/class
params['I0'] = [1] + [0] * (len(pop) - 1) # number of initial infections per group
params['vax_prop'] = [0.85] * len(pop) # vaccine rates per group 

params['contact_matrix'] = C_base # can change depending on the scenario
# calculate initial p with a baseline contact matrix and known R0: 
params['p'] = calibrate_p(C_base, np.array(params['population']),params['R0'], params['infectious_period'])

# run single simulation 
sim = GroupedSEIR(params)
sim.simulate()
plt.plot(sim.t, sim.I.sum(axis=1), label='single run')

# run many simulations and track infections
infections, curves, sim = run_scenario(params, n_reps=300)
# track effective R along simulations
effective_R = effective_R(sim)

plt.plot(sim.t, curves.mean(axis=0), label='mean of 300 runs')
plt.xlabel('Time (days)')
plt.ylabel('Infectious students in the school')
plt.legend()
plt.show()

# we'll need to repeat the above code for each of our 3 scenarios or for the sliders 
# scenario 1: normal mixing
# scenario 2: only mixing among grade levels
# scenario 3: only mixing among classes (should be diagonal matrix)

