from simulator import DEFAULT_MSP_PARAMS, MetapopSEIR
from copy import deepcopy
import numpy as np
import matplotlib.pyplot as plt

# create params 
params = deepcopy(DEFAULT_MSP_PARAMS)

# override params with our values 
# list with values for each group [K-1,K-2,K-3,1-1,1-2,1-3,...8-1,8-2,8-3]
params['population'] = [100, 100,...]
params['I0'] = [1, 0,...]
params['vax_prop'] = [0.85,0.85,...]
params['contact_matrix'] = [[]] 

# run simulations 
sim = MetapopSEIR(params)
sim.simulate()
sim.plot_results() # may need to edit this function according to what we're doing

# will probably need to repeat the above code for each of our 3 scenarios!
# scenario 1: normal mixing
# scenario 2: only mixing among grade levels
# scenario 3: only mixing among classes (should be diagonal matrix)