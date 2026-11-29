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
    I0: list[int]
    vax_prop: list[float]
    sim_duration_days: int
    time_step_days: float
    is_stochastic: bool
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
        'incubation_period': 10.5,
        'infectious_period': 5,
        'vaccine_efficacy': 0.997,  # 1.0 means perfect protection
        'contact_matrix': [[7.9]], # contact matrix will be here 
        'population': [500], # override with CO data
        'I0': [1], # override depending on where we want infection(s) to start
        'vax_prop': [0.85],  # override with CO data
        'sim_duration_days': 250,
        'time_step_days': 0.25,
        'is_stochastic': True,  # False for deterministic,
        "simulation_seed": 147125098488,
        "save_all_transitions": False
    }


# helper functions to calibrate an initial p value
def generation_matrix_per_p(C, N, infectious_period):
    #K1[i,j] = (N_i / N_j) * c_ij * (1/gamma): the generation matrix with p = 1.
    return (N[:, None] / N[None, :]) * C * infectious_period

def calibrate_p(C, N, R0, infectious_period):
    #p such that the largest eigenvalue of K = p * K1 equals R0.
    K1 = generation_matrix_per_p(C, N, infectious_period)
    return R0 / np.max(np.abs(np.linalg.eigvals(K1)))

# 2. create the simulator 

# epiEngage code/framework:
class MetapopSEIR:

    def __init__(self,
                 params: MeaslesParameters):
        """
        Initialize metapopulation SEIR model

        Parameters:
        params: MeaslesParameters instance with disease parameters and movement rates
        N: array of population sizes
        I0: array of initial infectious cases
        T: total simulation time
        dt: time step size
        """

        self.save_all_transitions = params["save_all_transitions"]

        self.n_pop = len(params['population'])  # number of populations
        self.N = np.array(params['population'])  # population sizes 
        self.steps_per_day = int(1.0 / params['time_step_days'])
        self.dt = params['time_step_days']
        self.n_steps = 1 + int(
            params['sim_duration_days'] / self.dt)  # number of time steps

        # Stochastic simulations
        self.is_stochastic = params['is_stochastic']
        if self.is_stochastic:
            # self.RNG = np.random.Generator(PCG64(params["simulation_seed"]))
            self.RNG = np.random.Generator(np.random.MT19937(seed=params["simulation_seed"]))
        else:
            self.RNG = None

        # Contacts
        self.C = np.array(params['contact_matrix'], dtype=float)

        # Disease parameters
        self.sigma = 1.0 / params["incubation_period"]
        self.gamma = 1.0 / params["infectious_period"]

        # Generation matrix with p = 1
        K1 = generation_matrix_per_p(self.C, self.N, params["infectious_period"])
        rho_K1 = np.max(np.abs(np.linalg.eigvals(K1)))

        # p: use the fixed value if supplied, otherwise calibrate to the target R0
        if params.get('p') is not None:
            self.p = params['p']
        else:
            self.p = params['R0'] / rho_K1
        assert 0 < self.p <= 1, f"p = {self.p:.3f} is not a valid probability; check R0 and contact matrix"

        # Realized R0 for this scenario (equals params['R0'] only when p was calibrated on this matrix)
        self.R0 = self.p * rho_K1
        self.vaccine_efficacy = params['vaccine_efficacy']

        # Time array
        self.t = np.linspace(0, params['sim_duration_days'], self.n_steps)

        self.params = params

        # Initialize compartments as 2D arrays [time_step, population]
        self.S = np.zeros((self.n_steps, self.n_pop))
        self.E = np.zeros((self.n_steps, self.n_pop))
        self.I = np.zeros((self.n_steps, self.n_pop))
        self.R = np.zeros((self.n_steps, self.n_pop))
        self.V = np.zeros((self.n_steps, self.n_pop))

        self.S_to_E = np.zeros((self.n_steps, self.n_pop))

        # Add storage of transition variables
        if self.save_all_transitions:

            self.E_to_I = np.zeros((self.n_steps, self.n_pop))
            self.I_to_R = np.zeros((self.n_steps, self.n_pop))

        params = self.params
        N = self.N

        # initialize compartments 
        self.I[0] = np.array(params['I0']) # infected 
        self.V[0] = (self.vaccine_efficacy)*(N*params['vax_prop']) # fully protected 
        # initially susceptible are total pop - infected - fully protected via vaccination
        self.S[0] = np.maximum(N - self.I[0] - self.V[0], 0) 

        # Current step tracker
        self.current_step = 0


    def get_compartment_transition(self,
                                   rate: float,
                                   compartment_count: int) -> float:
        """
        For a given compartment and a given rate, this calculates the number
        of individuals transitioning out of the compartment.
        The calculation is either deterministic or stochastic.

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
            if self.is_stochastic:
                delta = self.RNG.poisson(total_rate) 
            else:
                delta = total_rate
            delta = min(delta, compartment_count) # could potentially change to binomial but this protects from over-drawing
        else:
            delta = 0

        return delta

    def calculate_compartment_updates(self,
                                      ix_pop: int) -> dict:
        """
        Calculates changes in compartments for population ix_pop.

        Parameters
        ----------
        ix_pop : int
            Index of population.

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
        force_of_infection = lam[ix_pop] * dt

        dS_out = self.get_compartment_transition(force_of_infection, self.S[t, ix_pop])
        dE_out = self.get_compartment_transition(self.sigma * dt, self.E[t, ix_pop])
        dI_out = self.get_compartment_transition(self.gamma * dt, self.I[t, ix_pop])
        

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
        for ix_pop in range(self.n_pop):
            updates = self.calculate_compartment_updates(ix_pop)
            current_step = self.current_step

            # Creates view of same array in memory, NOT a copy
            S, E, I, R, V = self.S, self.E, self.I, self.R, self.V
            S_to_E = self.S_to_E
            if self.save_all_transitions:
                E_to_I, I_to_R,  = self.E_to_I, self.I_to_R

            # Update compartments using Euler's method
            S[current_step + 1, ix_pop] = S[current_step, ix_pop] + updates["dS"]
            E[current_step + 1, ix_pop] = E[current_step, ix_pop] + updates["dE"]
            I[current_step + 1, ix_pop] = I[current_step, ix_pop] + updates["dI"]
            R[current_step + 1, ix_pop] = R[current_step, ix_pop] + updates["dR"]
            V[current_step + 1, ix_pop] = V[current_step, ix_pop]
            
            S_to_E[current_step + 1, ix_pop] = updates["dS_out"]

            # Also update transition variables history
            if self.save_all_transitions:
                E_to_I[current_step + 1, ix_pop] = updates["dE_out"]
                I_to_R[current_step + 1, ix_pop] = updates["dI_out"]
                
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
        fig, axes = plt.subplots(self.n_pop, 1, figsize=(10, 6 * self.n_pop))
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
            ax.set_title(f'Population {pop + 1} SEIR Dynamics')
            ax.legend()
            ax.grid(True)

        plt.tight_layout()
        plt.show()


# 3. run the simulator many times 

def run_scenario(params, n_reps=300):
    """Run n_reps stochastic replicates; return total infections per replicate and the simulator."""
    sim = MetapopSEIR(params)
    sizes = np.zeros(n_reps)
    for r in range(n_reps):
        sim.clear()
        sim.simulate()
        sizes[r] = sim.S_to_E.sum()
    return sizes, sim

def effective_R(sim):
    """Reproduction number at t=0 given vaccination (uses initial susceptibles)."""
    M = sim.C * (sim.S[0][:, None] / sim.N[None, :])
    return sim.p * sim.params['infectious_period'] * np.max(np.abs(np.linalg.eigvals(M)))
