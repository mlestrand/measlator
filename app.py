from copy import deepcopy
import io
import streamlit as st
from simulator import DEFAULT_MSP_PARAMS, GroupedSEIR, effective_R
from plots import contact_heatmap

RESTRICT_OPTIONS = {"None": "none", "Between grades": "grade", "Between classes": "class"}

st.set_page_config(page_title="Measlator")
st.markdown("<style>.block-container {padding-top: 2.5rem;}</style>", unsafe_allow_html=True)
st.markdown("### Measlator")

params = deepcopy(DEFAULT_MSP_PARAMS)
n_grades = len(params['grade_sizes'])

st.sidebar.header("School")
grade_size = st.sidebar.number_input("Students per grade", min_value=2, value=params['grade_sizes'][0])
classes_per_grade = st.sidebar.number_input("Classes per grade", min_value=1, value=params['classes_per_grade'])
coverage = st.sidebar.number_input("Vaccination coverage", min_value=0.0, max_value=1.0, value=params['vax_prop'][0], step=0.01)

st.sidebar.header("Intervention")
restrict = st.sidebar.radio("Restrict contact", list(RESTRICT_OPTIONS), help="Restricting between classes also restricts between grades.")
r = st.sidebar.slider("Restriction strength (r)", min_value=0.0, max_value=1.0, value=params['restriction'], step=0.05, disabled=restrict == "None")

with st.sidebar.expander("Advanced"):
    contacts_per_day = st.number_input("Contacts per student per day", min_value=0.1, value=float(params['contacts_per_day']))
    same_grade_share = st.number_input("Share of contacts in own grade", min_value=0.0, max_value=1.0, value=params['same_grade_share'], step=0.01)
    same_class_share = st.number_input("Share of contacts in own class", min_value=0.0, max_value=1.0, value=params['same_class_share'], step=0.01)
    grade_contact_falloff = st.number_input("Contact with a grade 2+ apart, relative to the next grade", min_value=0.0, value=params['grade_contact_falloff'], step=0.01)

if grade_size / classes_per_grade < 2:
    st.error("Each class needs at least 2 students: lower the classes per grade or raise the students per grade.")
    st.stop()
if same_class_share > same_grade_share:
    st.error("The share of contacts in the own class cannot be larger than the share in the own grade.")
    st.stop()

params['grade_sizes'] = [grade_size] * n_grades
params['classes_per_grade'] = classes_per_grade
params['vax_prop'] = [coverage] * n_grades
params['restrict_by'] = RESTRICT_OPTIONS[restrict]
params['restriction'] = r
params['contacts_per_day'] = contacts_per_day
params['same_grade_share'] = same_grade_share
params['same_class_share'] = same_class_share
params['grade_contact_falloff'] = grade_contact_falloff
sim = GroupedSEIR(params)

title = "No restriction" if restrict == "None" else f"Restrict contact {restrict.lower()}, r = {r:.2f}"
fig = contact_heatmap(sim.C, classes_per_grade, title)
png = io.BytesIO()
fig.savefig(png, format="png", dpi=150)

st.markdown("#### Contact matrix")

stats, download = st.columns([4, 1])
stats.markdown(
    f"Class size **{grade_size / classes_per_grade:.1f}** · Contacts/day **{sim.C.sum(axis=1).mean():.2f}** · "
    f"R / R0 **{sim.R0 / params['R0']:.2f}** · Effective R **{effective_R(sim):.2f}**",
    help="Contacts/day is the average per student. R / R0 is the reproduction number under the restriction divided by R0. Effective R is the reproduction number at the start, with vaccinated students removed from the susceptible pool.",
)
download.download_button("Download", png.getvalue(), file_name=f"contact_matrix_{params['restrict_by']}_r{r:.2f}.png", mime="image/png")
st.image(png.getvalue(), width=640)
