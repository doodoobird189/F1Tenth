# How to Fix Question Marks in References

## Problem
References showing as `??` in the PDF instead of proper numbers.

## Solution
LaTeX requires **multiple compilation passes** to resolve all references. Run these commands in order:

```bash
cd /home/ethan/F1Tenth/full_rl/report

# First pass - generates .aux files with labels
pdflatex stellenbosch_ee_report.tex

# Second pass - resolves most references
pdflatex stellenbosch_ee_report.tex

# Third pass - ensures all cross-references are correct
pdflatex stellenbosch_ee_report.tex

# If you have a bibliography, also run:
bibtex stellenbosch_ee_report
pdflatex stellenbosch_ee_report.tex
pdflatex stellenbosch_ee_report.tex
```

## Quick Script
Or use this one-liner:

```bash
cd /home/ethan/F1Tenth/full_rl/report && pdflatex stellenbosch_ee_report.tex && pdflatex stellenbosch_ee_report.tex && pdflatex stellenbosch_ee_report.tex
```

## Verified References in Your Report

All these references are **correctly defined** and should work after recompilation:

### Chapters
- `\ref{chap:methodology}` → Methodology chapter
- `\ref{chap:conclusion}` → Conclusion chapter  
- `\ref{chap:simtoreal}` → Sim-to-Real chapter (currently COMMENTED OUT in main file!)

### Sections
- `\ref{sec:training_results}` → Learning Progress section in Results
- `\ref{sec:drl_architecture}` → DRL Architecture section in Methodology
- `\ref{sec:ros_integration}` → ROS Integration section in Sim-to-Real

### Figures
- `\ref{fig:learning_curve}` → SAC vs TD3 learning curves
- `\ref{fig:reward_per_step}` → Reward per timestep plots
- `\ref{fig:actor_loss}` → Actor loss evolution
- `\ref{fig:critic_loss}` → Critic loss progression
- `\ref{fig:td_error}` → TD error evolution
- `\ref{fig:done_rate}` → Episode termination rates
- `\ref{fig:grad_norms}` → Gradient norms
- `\ref{fig:trajectories_brands}` → Brands Hatch trajectories
- `\ref{fig:trajectories_spielberg}` → Spielberg trajectories
- `\ref{fig:trajectories_nurburgring}` → Nürburgring trajectories
- `\ref{fig:speed_brands}` → Brands Hatch speed distributions
- `\ref{fig:speed_spielberg}` → Spielberg speed distributions
- `\ref{fig:speed_nurburgring}` → Nürburgring speed distributions
- `\ref{fig:steering_brands}` → Brands Hatch steering distributions
- `\ref{fig:steering_spielberg}` → Spielberg steering distributions
- `\ref{fig:steering_nurburgring}` → Nürburgring steering distributions
- `\ref{fig:message_sync}` → ROS message synchronization diagram
- `\ref{fig:control_flow}` → ROS control flow diagram

### Tables
- `\ref{tab:performance_summary}` → Performance comparison table

### Appendices
- `\ref{appen:project_schedule}` → Project timeline Gantt chart
- `\ref{appen:outcomes_compliance}` → Graduate attributes compliance
- `\ref{appen:training_maps}` → Training circuit maps
- `\ref{appen:hyperparameters}` → TD3 and SAC hyperparameters
- `\ref{appen:curriculum_details}` → Curriculum learning mathematics
- `\ref{appen:detailed_visualizations}` → Enlarged trajectory/speed/steering plots

## Important Note
Your `ros/simtoreal.tex` is currently **commented out** in `stellenbosch_ee_report.tex` (line 147):
```latex
%\input{ros/simtoreal}
```

If you want references to `\ref{chap:simtoreal}`, `\ref{fig:message_sync}`, or `\ref{fig:control_flow}` to work, uncomment this line by removing the `%`.

## If References Still Don't Work

1. **Delete auxiliary files** and recompile:
   ```bash
   cd /home/ethan/F1Tenth/full_rl/report
   rm *.aux *.toc *.lof *.lot *.out
   pdflatex stellenbosch_ee_report.tex
   pdflatex stellenbosch_ee_report.tex
   pdflatex stellenbosch_ee_report.tex
   ```

2. **Check for typos** in label names (case-sensitive!)

3. **Ensure all files are being included** in the main .tex file

