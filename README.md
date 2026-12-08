# Influence of Icelandic eruptions on European climate 

## Authors
* Sébastien Castineira Castro (Master student in Climate Science at University of Bern)
* Tobias Müllner (Master student in Atmospheric and Climate Science at ETH Zurich)
## Descriptions
In this project, we investigated the impact of Icelandic volcanic eruptions on the European climate.  
To this end, we performed composite analyses of surface temperature and sea-level pressure using the ModE-RA paleoreanalysis. The analyses were conducted over a period of one to six months following the eruption, and the anomalies were compared to a local 30-year pre-event climatology. These analyses were performed for two volcano types (explosive and effusive) and different eruption magnitudes (VEI ≥ 3 and VEI ≥ 4) to better understand their effects.   
The impact on temperature was assessed using an area-weighted mean (across Europe: 35–70° N, 10° W–40° E). Changes in sea-level pressure were assessed using the station-based NAO index (Azores – Iceland).     
To test for statistical significance, Monte Carlo simulations were performed using 2,000 random pseudo-composites. This was done to preserve the distribution of eruption start months.
## Purpose
This project was completed as part of the "Climatology III (Climate variability and change)" course at the University of Bern during the fall semester of 2026. The results were presented during a poster session. 
## Contents
This repository contains the data as well as the evaluation and analysis of our work.  
* The "Data" folder contains the volcanic eruptions catalogue we used for our analysis. 
* The "Outputs" folder contains the results, which can also be found on the poster. It also includes additional plots and evaluations that were generated. 
* The "Scripts" folder contains all the Python code used to evaluate and visualize the data.
## Reproducing the analysis
* **Data:** the underlying climate data (the ModE-RA paleo-reanalysis) is not included because the files are too large for GitHub. To download ModE-RA, see Valler et al. (2024): https://doi.org/10.1038/s41597-023-02733-8. The two NetCDF files needed are:
  - `ModE-RA_ensmean_temp2_abs_1420-2009.nc`
  - `ModE-RA_ensmean_slp_abs_1420-2009.nc`
  Place both files in the `data/` folder next to `icelandic_eruptions.csv`.
* **Running the scripts:** Open each script and edit the `os.chdir(...)` line at the top so it points to your local copy of the repository root. The scripts can be run independently, except the two supplementary analyses, which must be run in this order:
  1. `scripts/T2m_supplementary analyses.py`
  2. `scripts/SLP_ supplementary analyses.py`
## Contacts
* Sébastien Castineira Castro:  
  sebastien.castineiracastro@students.unibe.ch
* Tobias Müllner:  
  tobias.muellner@students.unibe.ch  
  tmuellner@student.ethz.ch
## License
<a href="https://example.com">Untitled</a> © 1999 by <a href="https://example.com">Jane Doe</a> is licensed under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a><img src="https://mirrors.creativecommons.org/presskit/icons/cc.svg" alt="" style="max-width: 1em;max-height:1em;margin-left: .2em;"><img src="https://mirrors.creativecommons.org/presskit/icons/by.svg" alt="" style="max-width: 1em;max-height:1em;margin-left: .2em;">

