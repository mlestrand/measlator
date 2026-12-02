import io
import numpy as np
import streamlit as st
from simulator import GroupedSEIR, R_e_vaccinated
from run_simulator import DEFAULTS, PRESETS, run_scenario
from plots import contact_heatmap, plot_infectious, plot_infections_boxplot

RESTRICT_LABELS = {"none": "None", "grade": "Between grades", "class": "Between classes"}


def apply_preset():
    """Fill every field with the defaults plus the chosen preset, then clear the preset choice."""
    name = st.session_state.preset
    if name is not None:
        st.session_state.update(DEFAULTS | PRESETS[name])
    st.session_state.preset = None


def show(fig):
    """Show a figure at a fixed height so both panels line up."""
    fig.set_size_inches(6.4, 5.0)
    fig.tight_layout()
    st.pyplot(fig)


st.set_page_config(page_title="Measlator", layout="wide", initial_sidebar_state=400)
st.markdown("<style>.block-container {padding: 2.5rem 2rem 1rem;}</style>", unsafe_allow_html=True)
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)
s = st.session_state
s.setdefault("scenarios", [])

with st.sidebar:
    st.title("Measlator")
    st.pills("Presets", list(PRESETS), key="preset", on_change=apply_preset)
    st.subheader("School")
    students_col, classes_col = st.columns(2)
    students_col.number_input("Class size", min_value=2, key="class_size")
    classes_col.number_input("Classes per grade", min_value=1, max_value=6, key="classes_per_grade")
    st.slider("Vaccination coverage", min_value=0.0, max_value=1.0, step=0.01, key="coverage")
    st.subheader("Restriction")
    st.radio("Restrict contact", list(RESTRICT_LABELS), format_func=RESTRICT_LABELS.get, key="restrict_by", horizontal=True, help="Between classes also restricts between grades.")
    st.slider("Restriction strength (r)", min_value=0.0, max_value=1.0, step=0.05, key="restriction", disabled=s.restrict_by == "none")
    with st.expander("Advanced"):
        st.markdown("**Contact**")
        st.number_input("Contacts per student per day", min_value=0.1, key="contacts_per_day")
        st.number_input("Contact weight for own class", min_value=0.0, max_value=1.0, step=0.01, key="same_class_share")
        st.number_input("Contact weight for other classes in grade", min_value=0.0, max_value=1.0, step=0.01, key="other_classes_share", help="For all other classes in the grade together.")
        st.number_input("Contact weight for grades 2+ apart", min_value=0.0, step=0.001, format="%.4f", key="grade_contact_falloff", help="Relative to adjacent grades.")
        st.markdown("**Disease**")
        st.number_input("$R_0$", min_value=0.1, key="R0")
        st.number_input("Latent period (days)", min_value=0.1, key="incubation_period")
        st.number_input("Infectious period (days)", min_value=0.1, key="infectious_period")
        st.number_input("Vaccine efficacy", min_value=0.0, max_value=1.0, step=0.001, format="%.3f", key="vaccine_efficacy")
        st.markdown("**Simulation**")
        st.number_input("Number of runs", min_value=1, max_value=500, key="n_reps")
        st.number_input("Days", min_value=1, max_value=1000, key="sim_duration_days")
        st.number_input("First cases", min_value=1, key="first_cases")
        st.selectbox("Grade of the first cases", s.grades, key="first_grade")
    name_col, add_col, run_col = st.columns([5, 3, 3])
    name_col.text_input("Scenario name", key="scenario_name", placeholder="Scenario name", label_visibility="collapsed")
    add_clicked = add_col.button("Add", width="stretch", help="Add these inputs as a scenario. Run then simulates every added scenario together.")
    run_clicked = run_col.button("Run", type="primary", width="stretch")

if s.same_class_share + s.other_classes_share > 1:
    st.error("The two contact weights inside a grade cannot add to more than 1.")
    st.stop()

params = {key: s[key] for key in DEFAULTS}
try:
    sim = GroupedSEIR(params)
except AssertionError:
    st.error("These inputs need a chance of infection per contact above 1: raise the contacts per day or lower $R_0$.")
    st.stop()

matrix_col, sim_col = st.columns(2, gap="large")

with matrix_col:
    st.subheader("Contact matrix", help="Contacts/day is the average per student. $R_e/R_0$ compares restriction with the baseline. $R_e$ (vaccinated) also includes vaccination.")
    st.caption(f"{s.class_size * s.classes_per_grade} students per grade | {sim.N.sum():.0f} students | {sim.n_pop} classes")
    st.markdown(
        f"Contacts/day **{sim.C.sum(axis=1).mean():.2f}** | "
        f"$R_e/R_0$ **{sim.R_e / params['R0']:.2f}** | $R_e$ (vaccinated) **{R_e_vaccinated(sim):.2f}**"
    )
    title = "No restriction" if s.restrict_by == "none" else f"Restrict contact {RESTRICT_LABELS[s.restrict_by].lower()}, r = {s.restriction:.2f}"
    fig = contact_heatmap(sim.C, s.grades, s.classes_per_grade, title)
    png = io.BytesIO()
    fig.savefig(png, format="png", dpi=150)
    st.image(png.getvalue(), width="stretch")
    st.download_button("Download PNG", png.getvalue(), file_name=f"contact_matrix_{s.restrict_by}_r{s.restriction:.2f}.png", mime="image/png")

with sim_col:
    st.subheader("Simulation")
    name = s.scenario_name or title
    if add_clicked:
        s.scenarios.append((name, params))
    if s.scenarios:
        names_col, clear_col = st.columns([5, 1])
        names_col.caption("Scenarios to run: " + ", ".join(label for label, _ in s.scenarios))
        if clear_col.button("Clear"):
            s.scenarios = []
            st.rerun()
    to_run = s.scenarios or [(name, params)]
    status = st.empty()
    if run_clicked:
        results = []
        with st.spinner("Running simulations..."):
            for number, (label, scenario) in enumerate(to_run, start=1):
                def update_progress(completed, total):
                    """Show the scenario and the number of completed runs."""
                    status.caption(f"{label} ({number} of {len(to_run)}): {completed} / {total} runs completed")

                infections, curves, run_sim = run_scenario(scenario, n_reps=scenario['n_reps'], on_run=update_progress)
                results.append((label, infections, curves.mean(axis=0), run_sim.t))
        status.empty()
        s.result = {"inputs": list(to_run), "results": results}
    if "result" not in s:
        st.markdown("Press **Run** to simulate these inputs, or **Add scenario** to compare several.")
    else:
        results = s.result["results"]
        st.markdown("  \n".join(f"{label}: mean infections **{infections.mean():.1f}** | median **{np.median(infections):.0f}** | runs **{len(infections)}**" for label, infections, _, _ in results))
        if s.result["inputs"] != to_run:
            st.warning("Inputs changed since this run. Press Run to update.")
        over_time, per_run = st.tabs(["Over time", "Per run"])
        steps = min(len(t) for _, _, _, t in results)
        with over_time:
            show(plot_infectious(results[0][3][:steps], [(label, mean_curve[:steps]) for label, _, mean_curve, _ in results], "Mean infectious students across the runs"))
        with per_run:
            show(plot_infections_boxplot([(label, infections) for label, infections, _, _ in results], title="Total infections per run"))
