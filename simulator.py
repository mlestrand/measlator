# imports 
import pandas as pd
import numpy as np
from typing import TypedDict


# 1. set parameters (p, gamma, etc.)

# setting up the types for all our parameters in a dictionary: 
class MeaslesParameters(TypedDict):
    R0: float
    incubation_period: float
    infectious_period: float
    vaccine_efficacy: float
    grade_sizes: list[int]
    classes_per_grade: int
    restrict_by: str
    restriction: float
    contacts_per_day: float
    same_grade_share: float
    same_class_share: float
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
        'incubation_period': 10.5, # 1/sigma
        'infectious_period': 8, # 1/gamma 
        'vaccine_efficacy': 0.997,  # 1.0 means perfect protection
        'grade_sizes': [68] * 9,
        'classes_per_grade': 4,
        'restrict_by': 'none',
        'restriction': 0.8,
        'contacts_per_day': 15, # Sparks et al. 2021
        'same_grade_share': 0.87, # Stehle et al. 2011
        'same_class_share': 0.76, # Stehle et al. 2011
        'grade_contact_falloff': 0.21, # Grantz et al. 2021
        'I0': [1, 0, 0, 0, 0, 0, 0, 0, 0], # override depending on where we want infection(s) to start
        'vax_prop': [0.88] * 9,  # Colorado kindergarten 2025-26 (KDVR)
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

def contact_matrix(grade_sizes, classes_per_grade, restrict_by, r, c, s, s_class, rho):
    """Build the contact matrix for a school, one row and column per class.

    Parameters
    ----------
    grade_sizes : list of students in each grade
    classes_per_grade : classes in each grade
    restrict_by : 'none', 'grade', or 'class'
    r : restriction strength, 0 to 1
    c : average contacts per student per day
    s : average same-grade share
    s_class : same-class share
    rho : grade contact falloff

    Returns
    -------
    The class contact matrix and the class sizes.
    """
    if r < 0 or r > 1:
        raise ValueError("restriction must be between 0 and 1")
    if restrict_by not in ("none", "grade", "class"):
        raise ValueError("restrict_by must be 'none', 'grade', or 'class'")
    grade_sizes = np.array(grade_sizes, dtype=float)
    grade = np.repeat(np.arange(len(grade_sizes)), classes_per_grade)
    class_sizes = grade_sizes[grade] / classes_per_grade
    grade_gap = np.abs(grade[:, None] - grade[None, :])
    same_grade = grade_gap == 0
    own_class = np.eye(len(class_sizes), dtype=bool)

    gap_weight = np.where(grade_gap == 1, 1.0, rho)
    gap_weight[same_grade] = 0
    cross_grade = gap_weight * class_sizes[None, :]
    rate = c * (1 - s) * class_sizes.sum() / (class_sizes @ cross_grade.sum(axis=1))
    C = rate * cross_grade

    if classes_per_grade == 1:
        C[own_class] = c * s
    else:
        C[same_grade] = c * (s - s_class) / (classes_per_grade - 1)
        C[own_class] = c * s_class

    if restrict_by in ("grade", "class"):
        C[~same_grade] = C[~same_grade] * (1 - r)
    if restrict_by == "class":
        other_class_same_grade = same_grade & ~own_class
        C[other_class_same_grade] = C[other_class_same_grade] * (1 - r)
    return C, class_sizes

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

        self.steps_per_day = int(1.0 / params['time_step_days']) # steps per day
        self.dt = params['time_step_days'] # dt
        self.n_steps = 1 + int(
            params['sim_duration_days'] / self.dt)  # number of time steps
        self.vaccine_efficacy = params['vaccine_efficacy']


        # set seed for stochasticity
        self.RNG = np.random.Generator(np.random.MT19937(seed=params["simulation_seed"]))

        # contact matrix 
        classes = params['classes_per_grade']
        school = (params['contacts_per_day'], params['same_grade_share'], params['same_class_share'], params['grade_contact_falloff'])
        C_base, self.N = contact_matrix(params['grade_sizes'], classes, 'none', 0.0, *school)
        self.C, _ = contact_matrix(params['grade_sizes'], classes, params['restrict_by'], params['restriction'], *school)
        self.n_pop = len(self.N)

        # make sure there's one entry per grade
        assert len(params['I0']) == len(params['grade_sizes'])
        assert len(params['vax_prop']) == len(params['grade_sizes'])
        assert self.C.shape == (self.n_pop,self.n_pop)

        # disease parameters
        self.sigma = 1.0 / params["incubation_period"]
        self.gamma = 1.0 / params["infectious_period"]

        # calculate p: 
        # generation matrix with p = 1
        G_per_p = generation_matrix_per_p(self.C, self.N, params["infectious_period"])
        ro_G_per_p = np.max(np.abs(np.linalg.eigvals(G_per_p))) # take max eigenvalue

        self.p = calibrate_p(C_base, self.N, params['R0'], params["infectious_period"])
        assert 0 < self.p <= 1, f"p = {self.p:.3f} is not a valid probability; check R0 and contact matrix"

        # realized R0 for this scenario (equals params['R0'] only when p was calibrated on this matrix)
        self.R0 = self.p * ro_G_per_p
        self.vax_prop = np.repeat(params['vax_prop'], classes)
        self.I0 = np.zeros(self.n_pop)
        self.I0[::classes] = params['I0']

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
        self.I[0] = self.I0 # initial infected 
        self.V[0] = (self.vaccine_efficacy)*(N*self.vax_prop) # fully protected 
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

        self.I[0] = self.I0
        self.V[0] = (self.vaccine_efficacy)*(N*self.vax_prop)
        self.S[0] = np.maximum(N - self.I[0] - self.V[0], 0) 

        self.current_step = 0


# 3. run the simulator many times 

def run_scenario(params, n_reps=300):
    """Run n_reps stochastic replicates; return total infections per replicate, school-wide infectious curves, and the simulator."""
    sim = GroupedSEIR(params)
    infections = np.zeros(n_reps)
    curves = np.zeros((n_reps, sim.n_steps))
    for r in range(n_reps):
        sim.clear()
        sim.simulate()
        infections[r] = sim.S_to_E.sum()
        curves[r] = sim.I.sum(axis=1)
    return infections, curves, sim

def effective_R(sim):
    """Reproduction number at t=0 given vaccination (uses initial susceptibles)."""
    G_per_p_per_gamma = sim.C * (sim.S[0][:, None] / sim.N[None, :])
    return sim.p * sim.params['infectious_period'] * np.max(np.abs(np.linalg.eigvals(G_per_p_per_gamma)))
