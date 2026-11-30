from simulator import DEFAULT_MSP_PARAMS, GroupedSEIR, run_scenario, effective_R
from copy import deepcopy
import numpy as np
import matplotlib.pyplot as plt

def plot_infectious(t, lines, title):
    """Plot infectious students over time, one line per (label, values) pair in lines."""
    plt.figure()
    for label, infectious in lines:
        plt.plot(t, infectious, label=label)
    plt.title(title)
    plt.xlabel('Time (days)')
    plt.ylabel('Infectious students in the school')
    plt.legend()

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
single_run = sim.I.sum(axis=1)

# run many simulations and track infections
infections, curves, sim = run_scenario(params, n_reps=300)
# track effective R along simulations
R_eff = effective_R(sim)

plot_infectious(sim.t, [('single run', single_run), ('mean of 300 runs', curves.mean(axis=0))], 'Normal mixing: one run and the mean of 300 runs')

# we'll need to repeat the above code for each of our 3 scenarios or for the sliders 
# scenario 1: normal mixing
# scenario 2: only mixing among grade levels
# scenario 3: only mixing among classes (should be diagonal matrix)
scenarios = [
    ("normal mixing", classes_per_grade, 0.0),
    ("only mixing among grade levels", 1, 1.0),
    ("only mixing among classes", classes_per_grade, 1.0),
]

scenario_means = []
for name, groups_per_grade, restriction in scenarios:
    params['groups_per_grade'] = groups_per_grade
    params['restriction'] = restriction
    infections, curves, sim = run_scenario(params, n_reps=300)
    print(f"{name}: reproduction number {sim.R0:.2f}, effective R at start {effective_R(sim):.2f}, mean infections {infections.mean():.1f}, median {np.median(infections):.0f}")
    scenario_means.append((name, curves.mean(axis=0)))

plot_infectious(sim.t, scenario_means, 'Mean of 300 runs per scenario')
plt.show()

