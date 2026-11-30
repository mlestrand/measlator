from simulator import DEFAULT_MSP_PARAMS, GroupedSEIR, run_scenario, effective_R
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

# the following are lists with values for each grade [K,1,2,...,8]
# length of each list should be n_grades
params['grade_sizes'] = [grade_size] * n_grades # pop size for each grade
params['groups_per_grade'] = classes_per_grade
params['I0'] = [1] + [0] * (n_grades - 1) # number of initial infections per grade
params['vax_prop'] = [0.85] * n_grades # vaccine rates per grade 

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

