A* Grid Examples and Experiments

This small project contains a Jupyter notebook and a headless script demonstrating A* search on random grids with different heuristics.

Files
- `1st.ipynb` - Jupyter notebook with a complete Grid + A* implementation, visualization, and an example experiment run. Run the first code cell to execute the experiment and see plots inline.
- `run_astar.py` - A headless Python script that runs the same experiment, saves the first-trial visualizations as PNGs, and writes a boxplot `metrics_boxplots.png`. It prints success rates to the console. Useful for automated or non-interactive runs.

Requirements
- Python 3.8+ (the notebook kernel reported Python 3.12 during verification)
- numpy
- matplotlib

Install dependencies (recommended in a virtual environment):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install --upgrade pip; pip install numpy matplotlib
```

How to run
- In a notebook environment (VS Code or Jupyter): open `1st.ipynb` and run the first code cell. It will perform the experiment and display the plots inline.

- From the command line (headless):

```powershell
python "c:\Users\niraj\OneDrive - National Institute of Technology\Desktop\Cs_Minor\run_astar.py"
```

This will create files in the same folder (for the first trial):
- `visual_Manhattan.png`
- `visual_Euclidean.png`
- `visual_Diagonal.png`
- `metrics_boxplots.png`

Notes & next steps
- If you want reproducible runs, I can add a `seed` parameter to `Grid` and the experiment.
- I can add pytest unit tests for deterministic scenarios (small grids where expected paths are known).
- I can update plotting calls to remove Matplotlib deprecation warnings (switch `labels=` to `tick_labels=` for boxplot on newer Matplotlib).

If you'd like any of the next steps implemented, tell me which one and I'll add it.