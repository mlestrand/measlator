# imports 
import numpy as np
from typing import TypedDict


# 1. set parameters (p, gamma, etc.)

# setting up the types for all our parameters in a dictionary: 
class MeaslesParameters(TypedDict):
    R0: float
    incubation_period: float
    infectious_period: float
    vaccine_efficacy: float
    grades: list[str]
    class_size: int
    classes_per_grade: int
    restrict_by: str
    restriction: float
    contacts_per_day: float
    other_classes_share: float
    same_class_share: float
    grade_contact_falloff: float
    first_cases: int
    first_grade: str
    coverage: float
    sim_duration_days: int
    time_step_days: float
    simulation_seed: int
    n_reps: int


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
        params: MeaslesParameters instance with the school, contact, disease, and run settings
        """

        # define all variables:

        self.dt = params['time_step_days'] # dt
        self.n_steps = 1 + int(
            params['sim_duration_days'] / self.dt)  # number of time steps
        self.vaccine_efficacy = params['vaccine_efficacy']


        # set seed for stochasticity
        self.RNG = np.random.Generator(np.random.MT19937(seed=params["simulation_seed"]))

        # contact matrix 
        classes = params['classes_per_grade']
        grade_sizes = [params['class_size'] * classes] * len(params['grades'])
        same_grade_share = params['same_class_share'] + params['other_classes_share']
        school = (params['contacts_per_day'], same_grade_share, params['same_class_share'], params['grade_contact_falloff'])
        C_base, self.N = contact_matrix(grade_sizes, classes, 'none', 0.0, *school)
        self.C, _ = contact_matrix(grade_sizes, classes, params['restrict_by'], params['restriction'], *school)
        self.n_pop = len(self.N)

        # disease parameters
        self.sigma = 1.0 / params["incubation_period"]
        self.gamma = 1.0 / params["infectious_period"]

        # calculate p: 
        # generation matrix with p = 1
        G_per_p = generation_matrix_per_p(self.C, self.N, params["infectious_period"])
        ro_G_per_p = np.max(np.abs(np.linalg.eigvals(G_per_p))) # take max eigenvalue

        self.p = calibrate_p(C_base, self.N, params['R0'], params["infectious_period"])
        assert 0 < self.p <= 1, f"p = {self.p:.3f} is not a valid probability; check R0 and contact matrix"

        # effective reproduction number under the restriction, everyone susceptible (equals params['R0'] with no restriction)
        self.R_e = self.p * ro_G_per_p
        self.vax_prop = np.full(self.n_pop, params['coverage'])
        self.I0 = np.zeros(self.n_pop)
        self.I0[params['grades'].index(params['first_grade']) * classes] = params['first_cases']

        # time array
        self.t = np.linspace(0, params['sim_duration_days'], self.n_steps)

        # save a reference to the params dictionary to the simulator object
        self.params = params

        # starting compartments for each group
        self.V0 = (self.vaccine_efficacy)*(self.N*self.vax_prop) # fully protected
        self.S0 = np.maximum(self.N - self.I0 - self.V0, 0)


    def get_compartment_transition(self,
                                   rate,
                                   compartment_count: np.ndarray) -> np.ndarray:
        """
        For a given compartment and a given rate, this calculates the number
        of individuals transitioning out of the compartment, for every run and group at once.
        The calculation is stochastic.

        Parameters
        ----------
        rate : float or np.ndarray
            Force of infection for new infected, rate out of compartment
            otherwise.
        compartment_count : np.ndarray
            Number of individuals in compartment, shape (runs, groups).

        Returns
        -------
        Number of individuals leaving compartment, shape (runs, groups).

        """

        delta = self.RNG.poisson(rate * compartment_count)
        return np.minimum(delta, compartment_count) # could potentially change to binomial but this protects from over-drawing

    def simulate(self, n_reps: int):
        """
        Run n_reps stochastic replicates together, all runs advancing one time step at a time.

        Parameters
        ----------
        n_reps : int
            Number of runs.

        Returns
        -------
        infections : np.ndarray
            Total new infections in each run, shape (n_reps,).
        curves : np.ndarray
            Infectious students in each run at each time step, shape (n_reps, n_steps).
        """
        dt = self.dt
        S = np.tile(self.S0, (n_reps, 1))
        E = np.zeros((n_reps, self.n_pop))
        I = np.tile(self.I0, (n_reps, 1))

        infections = np.zeros(n_reps)
        curves = np.zeros((n_reps, self.n_steps))
        curves[:, 0] = I.sum(axis=1)

        for step in range(1, self.n_steps):
            prevalence = I / self.N     # infectious fraction in each group, one row per run
            lam = self.p * (prevalence @ self.C.T)   # per-day force of infection on each group, one row per run

            new_exposed = self.get_compartment_transition(lam * dt, S)
            new_infectious = self.get_compartment_transition(self.sigma * dt, E)
            new_recovered = self.get_compartment_transition(self.gamma * dt, I)

            S = S - new_exposed
            E = E + new_exposed - new_infectious
            I = I + new_infectious - new_recovered

            infections += new_exposed.sum(axis=1)
            curves[:, step] = I.sum(axis=1)

        return infections, curves


# 3. run the simulator many times 

def run_scenario(params, n_reps=300):
    """Run n_reps stochastic replicates; return infections, curves, and the simulator."""
    sim = GroupedSEIR(params)
    infections, curves = sim.simulate(n_reps)
    return infections, curves, sim

def R_e_vaccinated(sim):
    """Effective reproduction number at t=0 with vaccination and the restriction (uses initial susceptibles)."""
    G_per_p_per_gamma = sim.C * (sim.S0[:, None] / sim.N[None, :])
    return sim.p * sim.params['infectious_period'] * np.max(np.abs(np.linalg.eigvals(G_per_p_per_gamma)))

def outbreak_probability(infections, min_cases=3, index_cases=1):
    infections = np.asarray(infections)
    n = len(infections)
    k = int(np.sum(infections + index_cases >= min_cases))
    p_hat = k / n
    return p_hat
