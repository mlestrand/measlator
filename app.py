import io
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from simulator import GroupedSEIR, R_e_vaccinated
from run_simulator import DEFAULTS, PRESETS, run_scenario
from plots import contact_heatmap, plot_infectious, plot_infections_boxplot

RESTRICT_LABELS = {"none": "None", "grade": "Between grades", "class": "Between classes"}


def apply_preset():
    """Fill every field with the defaults plus the chosen preset."""
    name = st.session_state.preset
    if name is not None:
        st.session_state.update(DEFAULTS | PRESETS[name])
        st.session_state.scenario_name = name
    st.session_state.preset = None


def png_bytes(fig, height):
    """Render a figure as PNG bytes at a fixed height."""
    fig.set_size_inches(6.4, height)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    return buffer.getvalue()


def remove_scenario(number):
    """Remove one scenario from the list."""
    del st.session_state.scenarios[number]


def matrix_panel(scenario, key):
    """Show one scenario's stats, contact matrix, download button, and school line."""
    with st.container(horizontal=True, gap="xsmall"):
        for stat, tip in scenario["stats"]:
            st.markdown(stat, help=tip, width="content")
    st.image(scenario["png"], width="stretch")
    st.download_button("Download contact matrix PNG", scenario["png"], file_name=scenario["file"], mime="image/png", key=key)
    st.caption(scenario["school"])


def main():
    """Draw the page."""
    st.set_page_config(page_title="Measlator", layout="wide", initial_sidebar_state=400)
    st.markdown(
        "<style>.block-container {padding: 2.5rem 2rem 1rem;}"
        " [data-testid='stSidebarHeader'] {height: 1.5rem; padding-top: 0.5rem; padding-bottom: 0;}"
        " [data-testid='stSidebar'] h1 {font-size: 2.6rem; padding-top: 0;}</style>",
        unsafe_allow_html=True,
    )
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

    title = "No restriction" if s.restrict_by == "none" else f"Restrict contact {RESTRICT_LABELS[s.restrict_by].lower()}, r = {s.restriction:.2f}"
    current = {
        "name": s.scenario_name or title,
        "params": params,
        "school": f"{s.class_size * s.classes_per_grade} students per grade | {sim.N.sum():.0f} students | {sim.n_pop} classes",
        "stats": [
            (f"Contacts/day **{sim.C.sum(axis=1).mean():.2f}**", "Average contacts per student per day."),
            (f"$R_e/R_0$ **{sim.R_e / params['R0']:.2f}**", "Restriction alone, compared with no restriction."),
            (f"$R_e$ (vaccinated) **{R_e_vaccinated(sim):.2f}**", "Restriction and vaccination together."),
        ],
        "png": png_bytes(contact_heatmap(sim.C, s.grades, s.classes_per_grade, title), 6.0),
        "file": f"contact_matrix_{s.restrict_by}_r{s.restriction:.2f}.png",
    }
    if add_clicked:
        s.scenarios.append(current)
    to_run = s.scenarios or [current]

    with st.sidebar.container(gap=None):
        for number, scenario in enumerate(s.scenarios):
            scenario_col, remove_col = st.columns([8, 1], vertical_alignment="center")
            scenario_col.markdown(scenario["name"])
            remove_col.button(":material/close:", key=f"remove-{number}", on_click=remove_scenario, args=(number,), type="tertiary", help="Remove this scenario")

    with matrix_col:
        st.subheader("Contact matrix")
        if s.scenarios:
            tabs = st.tabs(["Current inputs"] + [scenario["name"] for scenario in s.scenarios])
            for number, (tab, scenario) in enumerate(zip(tabs, [current] + s.scenarios)):
                with tab:
                    matrix_panel(scenario, f"matrix-{number}")
        else:
            matrix_panel(current, "matrix-current")

    with sim_col:
        st.subheader("Simulation")
        inputs = [(scenario["name"], scenario["params"]) for scenario in to_run]
        status = st.empty()
        if run_clicked:
            with st.spinner("Running simulations..."):
                if len(inputs) == 1:
                    def update_progress(completed, total):
                        """Show the number of completed runs."""
                        status.caption(f"{completed} / {total} runs completed")

                    outputs = [run_scenario(inputs[0][1], n_reps=inputs[0][1]['n_reps'], on_run=update_progress)]
                else:
                    with ProcessPoolExecutor() as pool:
                        futures = [pool.submit(run_scenario, scenario, scenario['n_reps']) for _, scenario in inputs]
                        for completed, _ in enumerate(as_completed(futures), start=1):
                            status.caption(f"{completed} of {len(inputs)} scenarios completed")
                        outputs = [future.result() for future in futures]
            results = [(label, infections, curves.mean(axis=0), run_sim.t) for (label, _), (infections, curves, run_sim) in zip(inputs, outputs)]
            status.empty()
            s.result = {"inputs": inputs, "results": results, "run_id": datetime.now().strftime("%Y%m%d-%H%M%S")}
        if "result" not in s:
            st.markdown("Press **Run** to simulate these inputs, or **Add** to compare several scenarios.")
        else:
            results, run_id = s.result["results"], s.result["run_id"]
            if s.result["inputs"] != inputs:
                st.warning("Inputs changed since this run. Press Run to update.")
            steps = min(len(t) for _, _, _, t in results)
            over_time = png_bytes(plot_infectious(results[0][3][:steps], [(label, mean_curve[:steps]) for label, _, mean_curve, _ in results], "Mean infectious students across the runs"), 3.4)
            per_run = png_bytes(plot_infections_boxplot([(label, infections) for label, infections, _, _ in results], title="Total infections per run"), 3.4)
            st.image(over_time, width="stretch")
            st.image(per_run, width="stretch")
            over_col, per_col = st.columns(2)
            over_col.download_button("Download over time PNG", over_time, file_name=f"measlator_{run_id}_over_time.png", mime="image/png", width="stretch")
            per_col.download_button("Download per run PNG", per_run, file_name=f"measlator_{run_id}_per_run.png", mime="image/png", width="stretch")
            st.markdown("  \n".join(f"{label}: mean infections **{infections.mean():.1f}** | median **{np.median(infections):.0f}** | runs **{len(infections)}**" for label, infections, _, _ in results))


if __name__ == "__main__":
    main()
