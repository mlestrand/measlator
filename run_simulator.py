from copy import deepcopy
import numpy as np
import matplotlib.pyplot as plt
from simulator import MeaslesParameters, GroupedSEIR, run_scenario, R_e_vaccinated
from plots import plot_infectious, plot_infections_boxplot

# epiEngage starting values and school/contact sources
# https://www.cdc.gov/measles/hcp/communication-resources/clinical-diagnosis-fact-sheet.html
GRADES = ["K", "1", "2", "3", "4", "5", "6", "7", "8"]
CLASS_SIZE = 17
CLASSES_PER_GRADE = 4
OWN_CLASS_WEIGHT = 0.76 # Stehle et al. 2011, own-class share
OTHER_CLASSES_WEIGHT = 0.11 # Stehle et al. 2011, all other classes in the grade together
DISTANT_GRADE_WEIGHT = 0.15 / 0.72 # Grantz et al. 2021, relative to an adjacent grade

DEFAULT_PARAMS: MeaslesParameters = {
    'R0': 15.0,
    'incubation_period': 10.5, # 1/sigma
    'infectious_period': 8, # 1/gamma
    'vaccine_efficacy': 0.997, # 1.0 means perfect protection
    'grade_sizes': [CLASS_SIZE * CLASSES_PER_GRADE] * len(GRADES),
    'classes_per_grade': CLASSES_PER_GRADE,
    'restrict_by': 'none',
    'restriction': 0.8,
    'contacts_per_day': 15, # Sparks et al. 2021
    'same_grade_share': OWN_CLASS_WEIGHT + OTHER_CLASSES_WEIGHT,
    'same_class_share': OWN_CLASS_WEIGHT,
    'grade_contact_falloff': DISTANT_GRADE_WEIGHT,
    'I0': [1] + [0] * (len(GRADES) - 1),
    'vax_prop': [0.88] * len(GRADES), # Colorado kindergarten 2025-26 (KDVR)
    'sim_duration_days': 250,
    'time_step_days': 0.25,
    'simulation_seed': 147125098488,
    'save_all_transitions': False,
    'n_reps': 300,
}

PRESETS = {
    "No restriction": ("none", 0.0),
    "Between grades": ("grade", 0.8),
    "Between classes": ("class", 0.8),
}


def main():
    """Run one baseline simulation and the three preset scenarios, then show their plots."""
    params = deepcopy(DEFAULT_PARAMS)

    sim = GroupedSEIR(params)
    sim.simulate()
    single_run = sim.I.sum(axis=1)

    infections, curves, sim = run_scenario(params, n_reps=params['n_reps'])
    R_e = R_e_vaccinated(sim)
    plot_infectious(sim.t, [('single run', single_run), (f"mean of {params['n_reps']} runs", curves.mean(axis=0))], 'Normal mixing: one run and the mean of the runs')

    scenario_means = []
    scenario_infections = []
    for name, (restrict_by, restriction) in PRESETS.items():
        params['restrict_by'] = restrict_by
        params['restriction'] = restriction
        infections, curves, sim = run_scenario(params, n_reps=params['n_reps'])
        print(f"{name}: R_e under restriction {sim.R_e:.2f}, R_e with vaccination {R_e_vaccinated(sim):.2f}, mean infections {infections.mean():.1f}, median {np.median(infections):.0f}")
        scenario_means.append((name, curves.mean(axis=0)))
        scenario_infections.append((name, infections))

    plot_infectious(sim.t, scenario_means, f"Mean of {params['n_reps']} runs per scenario")
    plot_infections_boxplot(scenario_infections)
    plt.show()


if __name__ == "__main__":
    main()
