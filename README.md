# MATH 257 Project 2: Why use multivariate data analysis?
## Sea Surface Temperature Modeling with Gaussian Process Regression

Date of submission: i just copied this from my project 1 description guys
### Data 
We use the AMSR2-REMSS-L3U-v8a dataset provided by Remote Sensing Systems for this project. The dataset is available on NASA’s Physical Oceanography Distributed Active Archive Center (PO.DAAC).
We use the data from 2022 and focus on the marine areas around Europe. Each observation contains measurements at a specific location. The location is defined by latitude and longitude, and each observation has its corresponding time. 



### External Resources

 The final report and code were written by Robert Yav, Christie Ngo, and Siling Guo, but the following resources were used for preliminary research:

* LLM-based chatbots (ex. claude.ai)
* Applied Multivariate Statistical Analysis (Johnson and Wichern)
* Dr. Gao's slide decks and associated code

### File Structure
**project1.pdf:** is the final render of the project report

**project1.qmd:** is the raw markdown and code of the project

**references.bib:** contains the references

**project1_cache/pdf, project1_files/figure-pdf:** contain figure and cache files for the render to reduce load times.

### Data setup

`multivariateproject2.qmd` loads NetCDF files from the project's `data/` folder, so the project can be rendered from any checkout location. The required daily July 2022 AMSR2-REMSS files are not included in the Git repository; download the data from NASA PO.DAAC and place the `.nc` files in `data/` before rendering.
