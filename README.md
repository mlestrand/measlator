# The Measlator

The Measlator is a simulator for the spread of measles within schools given various isolation techniques.

## Run

With uv:

```bash
uv run python run_simulator.py
uv run streamlit run app.py
```

Without uv:

```bash
python -m venv .venv
source .venv/bin/activate
pip install matplotlib numpy pandas streamlit
python run_simulator.py
streamlit run app.py
```

For windows without uv: 

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install matplotlib numpy pandas
python run_simulator.py
```
