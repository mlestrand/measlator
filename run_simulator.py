import numpy as np
import matplotlib.pyplot as plt
from simulator import run_scenario, R_e_vaccinated, outbreak_probability
from plots import plot_infectious, plot_infections_boxplot, plot_runs

# epiEngage starting values and school/contact sources
# https://www.cdc.gov/measles/hcp/communication-resources/clinical-diagnosis-fact-sheet.html
DEFAULTS = {
    'grades': ["K", "1", "2", "3", "4", "5", "6", "7", "8"],
    'class_size': 17,
    'classes_per_grade': 4,
    'coverage': 0.88, # Colorado kindergarten 2025-26 (KDVR)
    'restrict_by': 'none',
    'restriction': 0.8,
    'contacts_per_day': 15.0, # Sparks et al. 2021
    'same_class_share': 0.76, # Stehle et al. 2011
    'other_classes_share': 0.11, # Stehle et al. 2011, all other classes in the grade together
    'grade_contact_falloff': 0.15 / 0.72, # Grantz et al. 2021, relative to an adjacent grade
    'R0': 15.0,
    'incubation_period': 10.5, # 1/sigma
    'infectious_period': 8.0, # 1/gamma
    'vaccine_efficacy': 0.997, # 1.0 means perfect protection
    'first_cases': 1,
    'first_grade': 'K',
    'sim_duration_days': 250,
    'time_step_days': 0.25,
    'simulation_seed': 147125098488,
    'n_reps': 300,
}

PRESETS = {
    "No restriction": {'restrict_by': 'none'},
    "Between grades": {'restrict_by': 'grade'},
    "Between classes": {'restrict_by': 'class'},
}


def main():
    """Run the three preset scenarios, then show their plots."""
    scenario_means = []
    scenario_infections = []
    for name, preset in PRESETS.items():
        params = DEFAULTS | preset
        infections, curves, sim = run_scenario(params, n_reps=params['n_reps'])
        prob_outbreak = outbreak_probability(infections, min_cases=3, index_cases=params['first_cases'])
        #print(f"p {sim.p:.3f}")
        if params['restrict_by'] == 'none':
            plot_infectious(sim.t, [('single run', curves[0]), (f"mean of {params['n_reps']} runs", curves.mean(axis=0))], 'Normal mixing: one run and the mean of the runs')
        print(f"{name}: R_e under restriction {sim.R_e:.2f}, R_e with vaccination {R_e_vaccinated(sim):.2f}, mean infections {infections.mean():.1f}, median {np.median(infections):.0f}, outbreak probability {prob_outbreak:.2f}")
        scenario_means.append((name, curves.mean(axis=0)))
        scenario_infections.append((name, infections))
        plot_runs(sim.t, curves, f"{name}: 10 random runs")   

    plot_infectious(sim.t, scenario_means, f"Mean of {params['n_reps']} runs per scenario")
    plot_infections_boxplot(scenario_infections)
    plt.show()



if __name__ == "__main__":
    main()
