
# Fairness-Aware Censoring-Aware Temporal Contrastive Learning for Radiographic Knee Osteoarthritis Progression Prediction

## Table of Contents

- [Abstract](#abstract)
- [Highlights](#highlights)
- [Repository Structure](#repository-structure)
- [Pipeline](#pipeline)
- [Dataset](#dataset)
- [Publications](#publications)
- [Acknowledgments](#acknowledgments)
- [Citation](#citation)


### Abstract

<p align="justify">
This repository contains the implementation accompanying our study on Fairness-Aware Censoring-Aware Temporal Contrastive Learning (Fair-CA-TCL) for radiographic knee osteoarthritis (OA) progression prediction. The proposed framework integrates censoring-aware radiographic representation learning with fairness-aware survival optimization to address the challenges of right-censoring and demographic disparities in longitudinal disease prediction.
</p>

<p align="justify">
Using 5,043 baseline knee radiographs from 3,109 participants in the Osteoarthritis Initiative (OAI), including 495 observed progression events, we investigate the contribution of censoring-aware temporal supervision to individualized survival prediction. The framework incorporates observed progression times, valid event–censored relationships, and observed-data survival likelihood, followed by fairness-aware optimization using a censoring-adjusted subgroup risk-ranking objective.
</p>

<p align="justify">
Across three independent random seeds, Fair-CA-TCL achieved a Harrell's concordance index of 0.7300 and an inverse probability of censoring weighting (IPCW) concordance index of 0.7421. Relative to CA-TCL, Fair-CA-TCL yielded observed reductions of 29.9% in racial disparity and 4.8% in mean demographic disparity. Paired confidence intervals included zero, highlighting the importance of evaluating demographic disparities alongside predictive discrimination and prediction error.
</p>


### Highlights

- Censoring-aware temporal contrastive learning for radiographic knee OA progression prediction.
- Integration of observed progression times and valid event–censored relationships.
- Individualized survival prediction using radiographs and clinical metadata.
- Fairness-aware survival optimization using censoring-adjusted subgroup risk ranking.
- Demographic fairness assessment across sex, race, and age.
- Participant-level training, validation, and test splits.
- Evaluation across three independent random seeds.
- Survival discrimination, prediction error, and calibration analyses.
- Participant-level bootstrap confidence interval estimation.
- Sensitivity analysis of censoring estimation strategies.


### Repository Structure

<p align="justify">
This repository is organized into modular directories to facilitate reproducibility, readability, and future extension.
</p>

<p align="justify"><strong>Code:</strong> This directory contains Python scripts and configuration files for censoring-aware temporal contrastive learning, downstream survival prediction, fairness-aware optimization, model evaluation, and statistical analyses.</p>

<p align="justify"><strong>Dataset:</strong> This directory provides information about the Osteoarthritis Initiative (OAI) dataset, cohort definition, clinical variables, and data preparation. Raw radiographs and participant-level clinical data are not included due to data-sharing restrictions.</p>

<p align="justify"><strong>Figures:</strong> This directory contains visualizations associated with the proposed framework, demographic fairness assessment, ablation studies, across-seed stability, and survival calibration.</p>


### Pipeline

<p align="justify">
The proposed computational framework provides a pipeline for individualized knee osteoarthritis progression prediction from baseline plain radiographs and clinical metadata. The workflow begins with longitudinal cohort definition, region-of-interest (ROI) extraction, and standardized image preprocessing. Disease progression is defined as the first observed transition from a baseline Kellgren–Lawrence (KL) grade of 0 or 1 to a KL grade of 2 or higher, while knees without observed progression are treated as right-censored observations.
</p>

<p align="justify">
Censoring-Aware Temporal Contrastive Learning (CA-TCL) integrates instance-level contrastive learning, event–event temporal supervision, valid event–censored risk relationships, and observed-data survival likelihood. The learned radiographic representations are combined with baseline clinical variables, including age, sex, body mass index (BMI), and KL grade, for downstream Cox-based survival prediction.
</p>

<p align="justify">
Fairness-aware survival optimization is subsequently performed using a trainable linear residual adapter while keeping the original CA-TCL model frozen. The fairness objective incorporates inverse probability of censoring weighting (IPCW) for subgroup risk ranking across sex, race, and age, without enforcing equal underlying disease risk across demographic populations.
</p>

<p align="justify">
The framework is evaluated using Harrell's concordance index, IPCW concordance, integrated Brier score (IBS), and survival calibration. Additional analyses include demographic subgroup evaluation, paired bootstrap confidence intervals, ablation studies, across-seed stability, and sensitivity analysis of pooled and group-specific censoring estimation.
</p>

<p align="center">
<img src="Figures/Fair_CA_TCL_Pipeline.png" width="900" alt="Fair-CA-TCL computational framework"/>
</p>


### Dataset

<p align="justify">
This study utilizes longitudinal plain knee radiographs and clinical metadata obtained from the Osteoarthritis Initiative (OAI) database. The study cohort comprises 5,043 baseline knee radiographs from 3,109 participants, including 495 observed progression events. Participants are assigned to independent training, validation, and test sets to prevent participant-level data leakage.
</p>

<p align="justify">
The OAI dataset is available through the <a href="https://nda.nih.gov/oai/">National Institute of Mental Health Data Archive (NDA)</a>, subject to its data access requirements.
</p>


### Publications

- **Fairness-Aware Censoring-Aware Temporal Contrastive Learning for Radiographic Knee Osteoarthritis Progression Prediction**  
  *Manuscript prepared for [Medical Imaging with Deep Learning (MIDL) 2027](https://2027.midl.io/).*


### Acknowledgments

<p align="justify">
The authors acknowledge the <a href="https://nda.nih.gov/oai/">Osteoarthritis Initiative (OAI)</a> for providing the imaging and clinical data used in this study.
</p>


### Citation

<p align="justify">
If you use this repository, please cite the following manuscript:
</p>

Rezvani, F., Kayaalp, E., Frey, C., Chen, D., Visweswaran, S., Yates, A. J., Jr., Plate, J. F., and Tafti, A. P. "Fairness-Aware Censoring-Aware Temporal Contrastive Learning for Radiographic Knee Osteoarthritis Progression Prediction." Manuscript prepared for MIDL 2027.


<p align="center">
  <a href="https://pitthexai.github.io/index.html" target="_blank">
    <img src="Figures/Pitthexai_QR.jpg" alt="Pitt HexAI Research Laboratory" width="200"/>
  </a><br/>
  <b>Pitt Health + Explainable AI (Pitt HexAI) Research Laboratory</b>
</p>
