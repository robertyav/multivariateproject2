# MATH 257 Project 2: Why use multivariate data analysis?
## Sea Surface Temperature Modeling with Gaussian Process Regression

Date of submission: 12/11/2026
### Data 
We use the AMSR2-REMSS-L3U-v8a dataset provided by Remote Sensing Systems for this project. The dataset is available on NASA’s Physical Oceanography Distributed Active Archive Center (PO.DAAC). Using an Earthdata login account, this dataset is under the default license for NASA-led mission data, Creative Commons Zero (CC0).

We use the data from 2022 and focus on the marine areas around Europe to build a Gaussian process model. Each observation contains measurements at a specific location. The location is defined by latitude and longitude, and each observation has its corresponding time. 

### External Resources

 The final report and code were written by Robert Yav, Christie Ngo, and Siling Guo, but the following resources were used for preliminary research:

* LLM-based chatbots (Claude, Copilot, ChatGPT)
* Applied Multivariate Statistical Analysis (Johnson and Wichern)
* Dr. Gao's lecture slides and associated code

### File Structure
**multivariateproject2.pdf:** is the final render of the project report

**multivariateproject2.qmd:** is the raw markdown and code of the project

**references.bib:** contains the references

**multivariateproject2/figures:** contain figure and cache files for the render to reduce load times.

### Data setup

`multivariateproject2.qmd` loads NetCDF files from the project's `data/` folder, so the project can be rendered from any checkout location. The required daily July 2022 AMSR2-REMSS files are not included in the Git repository; download the data from NASA PO.DAAC and place the `.nc` files in `data/` before rendering.
