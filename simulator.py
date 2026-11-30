# imports 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import TypedDict


# 1. set parameters (p, gamma, etc.)

# setting up the types for all our parameters in a dictionary: 
class MeaslesParameters(TypedDict):
    R0: float # target R0, only use if p is None
    p: float | None
    incubation_period: float
    infectious_period: float
    vaccine_efficacy: float
    contact_matrix: list[list[float]] # C[i][j] = daily contacts a person in group i has with group j
    population: list[int]
    contacts_per_day: float
    same_grade_share: float
    grade_contact_falloff: float
    I0: list[int]
    vax_prop: list[float]
    sim_duration_days: int
    time_step_days: float
    simulation_seed: int
    save_all_transitions: bool


# setting the actual values for all of our parameters: 
# [epiEngage's starting values] 
# https://www.cdc.gov/measles/hcp/communication-resources/clinical-diagnosis-fact-sheet.html
# Incubation: 11.5 days, so first symptoms 11.5 days since t0
# Rash starts: 3 days after first symptoms, so 14.5 since t0
# Infectious: 4 days before rash (so 10.5 days since t0), 4 days after (18.5 days since t0)
DEFAULT_MSP_PARAMS: MeaslesParameters = \
    {
        'R0': 15.0,  
        'p': None, # will be set initially with baseline contact matrix and R0
        'incubation_period': 10.5, # 1/sigma
        'infectious_period': 8, # 1/gamma 
        'vaccine_efficacy': 0.997,  # 1.0 means perfect protection
        'contact_matrix': [[7.9]], # override in run_simulator  
        'population': [500], # override with CO data
        'contacts_per_day': 15, # Sparks et al. 2021
        'same_grade_share': 0.87, # Stehle et al. 2011
        'grade_contact_falloff': 0.21, # Grantz et al. 2021
        'I0': [1], # override depending on where we want infection(s) to start
        'vax_prop': [0.85],  # override with CO data
        'sim_duration_days': 250,
        'time_step_days': 0.25,
        "simulation_seed": 147125098488,
        "save_all_transitions": False
    }


# helper functions to calibrate an initial p value
def generation_matrix_per_p(C, N, infectious_period):
    # G_per_p[m,n] = (N_m / N_n) * C_mn * (1/gamma): the generation matrix with p = 1
    return (N[:, None] / N[None, :]) * C * infectious_period

def calibrate_p(C, N, R0, infectious_period):
    # p such that the largest eigenvalue of G = p * G_per_p equals R0
    G_per_p = generation_matrix_per_p(C, N, infectious_period)
    return R0 / np.max(np.abs(np.linalg.eigvals(G_per_p)))

def contact_matrix(grade_sizes, k, r, c, s, rho):
    """Build the contact matrix for a school.

    Parameters
    ----------
    grade_sizes : list of students in each grade
    k : groups per grade
    r : restriction on contact between groups, 0 to 1
    c : contacts per student per day
    s : same-grade share
    rho : grade contact falloff

    Returns
    -------
    The group contact matrix and the group sizes.
    """
    if r < 0 or r > 1:
        raise ValueError("restriction must be between 0 and 1")
    grade_sizes = np.array(grade_sizes, dtype=float)
    if np.any(grade_sizes % k != 0):
        raise ValueError(f"groups_per_grade = {k} does not split every grade into whole groups")
    n_grades = len(grade_sizes)

    grade_C = np.zeros((n_grades, n_grades))
    for i in range(n_grades):
        other_grade_weights = np.zeros(n_grades)
        for j in range(n_grades):
            if abs(i - j) == 1:
                other_grade_weights[j] = grade_sizes[j]
            elif abs(i - j) >= 2:
                other_grade_weights[j] = rho * grade_sizes[j]
        grade_C[i] = c * (1 - s) * other_grade_weights / other_grade_weights.sum()
        grade_C[i, i] = c * s

    total_contacts = grade_sizes[:, None] * grade_C
    mutual_grade_C = (total_contacts + total_contacts.T) / 2 / grade_sizes[:, None]

    group_sizes = np.repeat(grade_sizes / k, k)
    C = np.kron(mutual_grade_C, np.ones((k, k))) / k

    between_groups = ~np.eye(len(group_sizes), dtype=bool)
    C[between_groups] = C[between_groups] * (1 - r)
    return C, group_sizes

# 2. create the simulator 

# epiEngage code/framework:
class GroupedSEIR:

    def __init__(self,
                 params: MeaslesParameters):
        """
        Initialize grouped SEIR model

        Parameters:
        params: MeaslesParameters instance with disease parameters and movement rates
        N: array of population sizes
        I0: array of initial infectious cases
        T: total simulation time
        dt: time step size
        C: contact matrix 
        """

        # define all variables:

        self.save_all_transitions = params["save_all_transitions"]

        self.n_pop = len(params['population'])  # number of groups 
        self.N = np.array(params['population'])  # population sizes per group 
        self.steps_per_day = int(1.0 / params['time_step_days']) # steps per day
        self.dt = params['time_step_days'] # dt
        self.n_steps = 1 + int(
            params['sim_duration_days'] / self.dt)  # number of time steps
        self.vaccine_efficacy = params['vaccine_efficacy']


        # set seed for stochasticity
        self.RNG = np.random.Generator(np.random.MT19937(seed=params["simulation_seed"]))

        # contact matrix 
        self.C = np.array(params['contact_matrix'], dtype=float)

        # make sure there's one entry per group
        assert len(params['I0']) == self.n_pop
        assert len(params['vax_prop']) == self.n_pop
        assert self.C.shape == (self.n_pop,self.n_pop)

        # disease parameters
        self.sigma = 1.0 / params["incubation_period"]
        self.gamma = 1.0 / params["infectious_period"]

        # calculate p: 
        # generation matrix with p = 1
        G_per_p = generation_matrix_per_p(self.C, self.N, params["infectious_period"])
        ro_G_per_p = np.max(np.abs(np.linalg.eigvals(G_per_p))) # take max eigenvalue

        # use the fixed p if supplied, otherwise calibrate to the target R0
        if params.get('p') is not None:
            self.p = params['p']
        else:
            self.p = params['R0'] / ro_G_per_p
        assert 0 < self.p <= 1, f"p = {self.p:.3f} is not a valid probability; check R0 and contact matrix"

        # realized R0 for this scenario (equals params['R0'] only when p was calibrated on this matrix)
        self.R0 = self.p * ro_G_per_p

        # time array
        self.t = np.linspace(0, params['sim_duration_days'], self.n_steps)

        # save a reference to the params dictionary to the simulator object
        self.params = params

        # initialize compartments as 2D arrays [time_step, groups]
        self.S = np.zeros((self.n_steps, self.n_pop))
        self.E = np.zeros((self.n_steps, self.n_pop))
        self.I = np.zeros((self.n_steps, self.n_pop))
        self.R = np.zeros((self.n_steps, self.n_pop))
        self.V = np.zeros((self.n_steps, self.n_pop))

        self.S_to_E = np.zeros((self.n_steps, self.n_pop))

        # extra storage of transition variables
        if self.save_all_transitions:
            self.E_to_I = np.zeros((self.n_steps, self.n_pop))
            self.I_to_R = np.zeros((self.n_steps, self.n_pop))

        params = self.params
        N = self.N

        # initialize compartments 
        self.I[0] = np.array(params['I0']) # initial infected 
        self.V[0] = (self.vaccine_efficacy)*(N*params['vax_prop']) # fully protected 
        # initially susceptible are total pop - infected - fully protected via vaccination
        self.S[0] = np.maximum(N - self.I[0] - self.V[0], 0) 

        # current step tracker
        self.current_step = 0


    def get_compartment_transition(self,
                                   rate: float,
                                   compartment_count: int) -> float:
        """
        For a given compartment and a given rate, this calculates the number
        of individuals transitioning out of the compartment.
        The calculation is stochastic.

        Parameters
        ----------
        rate : double
            Force of infection for new infected, rate out of compartment
            otherwise.
        compartment_count : int
            Number of individuals in compartment.

        Returns
        -------
        Number of individuals leaving compartment.

        """

        total_rate = rate * compartment_count

        if total_rate > 0:
            delta = self.RNG.poisson(total_rate) 
            delta = min(delta, compartment_count) # could potentially change to binomial but this protects from over-drawing
        else:
            delta = 0

        return delta

    def calculate_compartment_updates(self,
                                      ix_group: int) -> dict:
        """
        Calculates changes in compartments for population ix_group.

        Parameters
        ----------
        ix_group : int
            Index of group.

        Returns
        -------
        dict:
            Keys are: "dS, dE, dI, dR",
            Values are the quantities at time `self.current_step`.

        """
        t = self.current_step
        dt = self.dt

        prevalence = self.I[t] / self.N     # vector: infectious fraction in each group
        lam = self.p * (self.C @ prevalence)   # per-day force of infection on each group
        force_of_infection = lam[ix_group] * dt

        dS_out = self.get_compartment_transition(force_of_infection, self.S[t, ix_group])
        dE_out = self.get_compartment_transition(self.sigma * dt, self.E[t, ix_group])
        dI_out = self.get_compartment_transition(self.gamma * dt, self.I[t, ix_group])
        

        dS = -dS_out
        dE = dS_out - dE_out
        dI = dE_out - dI_out
        dR = dI_out
        

        updates_dict = {
            "dS": dS, "dE": dE, "dI": dI, "dR": dR,
            "dS_out": dS_out, "dE_out": dE_out, "dI_out": dI_out,
        }

        return updates_dict

    def step(self):
        """Calculate one time step using Euler's method"""
        if self.current_step >= self.n_steps - 1:
            return False

        # Loop through populations
        for ix_group in range(self.n_pop):
            updates = self.calculate_compartment_updates(ix_group)
            current_step = self.current_step

            # Creates view of same array in memory, NOT a copy
            S, E, I, R, V = self.S, self.E, self.I, self.R, self.V
            S_to_E = self.S_to_E
            if self.save_all_transitions:
                E_to_I, I_to_R,  = self.E_to_I, self.I_to_R

            # update compartments using Euler's method
            S[current_step + 1, ix_group] = S[current_step, ix_group] + updates["dS"]
            E[current_step + 1, ix_group] = E[current_step, ix_group] + updates["dE"]
            I[current_step + 1, ix_group] = I[current_step, ix_group] + updates["dI"]
            R[current_step + 1, ix_group] = R[current_step, ix_group] + updates["dR"]
            V[current_step + 1, ix_group] = V[current_step, ix_group]
            
            S_to_E[current_step + 1, ix_group] = updates["dS_out"]

            # Also update transition variables history
            if self.save_all_transitions:
                E_to_I[current_step + 1, ix_group] = updates["dE_out"]
                I_to_R[current_step + 1, ix_group] = updates["dI_out"]
                
        self.current_step += 1
        return True

    def simulate(self):
        """Run simulation for all time steps"""
        while self.step():
            pass

    def clear(self):

        self.S = np.zeros((self.n_steps, self.n_pop))
        self.E = np.zeros((self.n_steps, self.n_pop))
        self.I = np.zeros((self.n_steps, self.n_pop))
        self.R = np.zeros((self.n_steps, self.n_pop))
        self.V = np.zeros((self.n_steps, self.n_pop)) 
    
        self.S_to_E = np.zeros((self.n_steps, self.n_pop))

        if self.save_all_transitions:
            self.E_to_I = np.zeros((self.n_steps, self.n_pop))
            self.I_to_R = np.zeros((self.n_steps, self.n_pop))
            
        params = self.params
        N = self.N

        self.I[0] = np.array(params['I0'])
        self.V[0] = (self.vaccine_efficacy)*(N*params['vax_prop'])
        self.S[0] = np.maximum(N - self.I[0] - self.V[0], 0) 

        self.current_step = 0

    def plot_results(self):
        """Plot the results for all populations"""
        fig, axes = plt.subplots(self.n_pop, 1, figsize=(10, 3 * self.n_pop))
        if self.n_pop == 1:
            axes = [axes]

        for pop in range(self.n_pop):
            ax = axes[pop]
            ax.plot(self.t, self.S[:, pop], label='Susceptible', color='blue')
            ax.plot(self.t, self.E[:, pop], label='Exposed', color='orange')
            ax.plot(self.t, self.I[:, pop], label='Infectious', color='red')
            ax.plot(self.t, self.R[:, pop], label='Recovered', color='green')
            ax.plot(self.t, self.V[:, pop], label='Vaccinated (protected)', color='purple', linestyle='dashed')
            ax.set_xlabel('Time (days)')
            ax.set_ylabel('Number of individuals')
            ax.set_title(f'Group {pop + 1} SEIR Dynamics')
            ax.legend()
            ax.grid(True)

        plt.tight_layout()
        plt.show()


# 3. run the simulator many times 

def run_scenario(params, n_reps=300):
    """Run n_reps stochastic replicates; return total infections per replicate and the simulator."""
    sim = GroupedSEIR(params)
    infections = np.zeros(n_reps)
    for r in range(n_reps):
        sim.clear()
        sim.simulate()
        infections[r] = sim.S_to_E.sum()
    return infections, sim

def effective_R(sim):
    """Reproduction number at t=0 given vaccination (uses initial susceptibles)."""
    G_per_p_per_gamma = sim.C * (sim.S[0][:, None] / sim.N[None, :])
    return sim.p * sim.params['infectious_period'] * np.max(np.abs(np.linalg.eigvals(G_per_p_per_gamma)))
