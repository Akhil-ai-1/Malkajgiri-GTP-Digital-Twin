# Malkajgiri Municipal Digital Twin
### An Integrated Digital Twin-Based Decision Support Framework for Sustainable Municipal Waste Management

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red)](https://streamlit.io/)
[![Research](https://img.shields.io/badge/Project-MBA%20Graduate%20Term%20Project-green)]()
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)]()

An integrated, simulation-supported municipal waste management control tower designed around the Medchal–Malkajgiri region of Telangana, India.

The project combines **digital twin concepts, supervised machine learning, explainable AI, multi-constraint route optimisation, operational scenario simulation, and circular-economy financial modelling** to explore how municipal sanitation and reverse-logistics operations can become more responsive, transparent, and resource-efficient.

---

## 1. Project Overview

Conventional municipal waste collection systems often depend on fixed collection schedules and relatively static routing decisions. These approaches can struggle when operations are affected by:

- Seasonal and festival-related waste generation.
- Monsoon-related road accessibility constraints.
- Overflowing collection points.
- Industrial and environmental hazards.
- Limited vehicle availability.
- Waste segregation and treatment-facility capacity constraints.

This project proposes a **Municipal Digital Twin Control Tower** that brings these operational considerations into a unified decision-support environment.

The prototype simulates municipal waste-generation conditions, classifies operational urgency, evaluates collection routes, enforces operational constraints, and assesses the financial implications of different recovery strategies.

The system is developed as an independent academic research prototype. Its datasets, network geometry, operational scenarios, and financial results are simulated or assumption-driven rather than evidence of an actual municipal deployment.

## 2. Research Objectives

The study investigates three central questions:

1. How can predictive, demand-responsive collection compare with conventional scheduled collection in simulated operating cost, distance, and service performance?
2. Under what operational and financial assumptions could decentralised organic waste and e-waste recovery become economically viable?
3. How can explainable decision-support models improve the transparency, traceability, and accountability of municipal dispatch decisions?

The research follows a simulation-supported, single-case embedded study framework, using Medchal–Malkajgiri as the geographical case context.

## 3. System Architecture

The proposed control tower follows a six-layer architecture:

1. **Data Acquisition Layer** – Simulated smart-bin telemetry, environmental indicators, and operational inputs.
2. **Data Processing Layer** – Data cleaning, missing-value handling, feature engineering, and preparation.
3. **Intelligence Layer** – Machine-learning-based urgency classification and explainability.
4. **Decision Layer** – Route selection, vehicle constraints, hazard avoidance, and destination capacity checks.
5. **Circular Recovery Layer** – Organic waste recovery, dry recyclable handling, and segregated e-waste pathways.
6. **Visualisation and Governance Layer** – Interactive operational dashboard, scenario outputs, and decision-support information.

The architecture separates the interactive Streamlit application from the reproducible research experiments and spatial network configuration.

## 4. Key Features

### Predictive Waste-Collection Intelligence
- Simulated smart-bin fill-level and environmental telemetry.
- Supervised classification of critical operational conditions.
- Comparison of multiple machine-learning algorithms.
- Sensor-dropout simulation and missing-value imputation.

### Explainable Artificial Intelligence
- Global feature attribution.
- Local prediction explanations.
- Tree-path attribution using Saabas decomposition.
- Interpretable dispatch-risk indicators.

### Multi-Constraint Route Optimisation
Three routing approaches are examined:

- **Model A:** Shortest-distance benchmark.
- **Model B:** Traffic-aware routing with hard feasibility constraints.
- **Model C:** Multi-constraint routing balancing travel time, corridor risk, and toxic-plume exposure.

Road accessibility, flooding, vehicle clearance, and hazard exclusions are considered in the simulated network.

### Operational Scenario Simulation

Four operational conditions are evaluated:

- Normal weekday operations.
- Monsoon disruption.
- Festival demand surge.
- Industrial toxic-leak scenario.

The study compares a conventional baseline, digital-twin equal-service dispatch, and predictive triage.

### Circular-Economy and Reverse-Logistics Modelling
- Organic waste recovery.
- Bio-CNG and aerobic composting pathway comparison.
- Dry recyclable recovery.
- Separate e-waste recovery modelling.
- Destination capacity enforcement.
- Source-segregation sensitivity analysis.

### Financial and Risk Analysis
- Five-year capital budgeting model.
- CAPEX and incremental OPEX estimation.
- Net Present Value (NPV).
- Internal Rate of Return (IRR).
- Payback period.
- Segregation sensitivity analysis.
- Failure Mode and Effects Analysis (FMEA).

## 5. Research Experiments

| Experiment | Research focus | Analytical approach |
|---|---|---|
| Experiment 1 | Predictive classification | Five-model ML benchmark, stratified 80:20 split and five-fold cross-validation |
| Experiment 2 | Explainable AI | Gradient Boosting tree-path feature attribution |
| Experiment 3 | Route optimisation | Three routing models evaluated against operational constraints |
| Experiment 4 | Operational resilience | Four scenario simulations and dispatch-policy comparisons |
| Financial Analysis | Circular recovery feasibility | Five-year financial appraisal and segregation sensitivity |

### Experiment 1 – Machine Learning Benchmark

Five classification approaches are compared:

- Logistic Regression
- Calibrated Linear Support Vector Machine
- Gradient Boosting
- Decision Tree (CART)
- Random Forest

Evaluation includes accuracy, precision, hazard recall, F1-score, ROC-AUC, and confusion matrices.

The dataset is synthetically generated. Consequently, the reported model performance represents the ability to reproduce the simulated classification logic, not independently validated real-world municipal prediction accuracy.

### Experiment 2 – Explainable AI

The explainability experiment uses the selected Gradient Boosting model and tree-path feature attribution to examine how individual features contribute to simulated dispatch predictions.

Attributions are interpreted as predictive associations within the generated dataset, not causal relationships.

### Experiment 3 – Route Optimisation

The routing experiment examines the trade-offs between shortest-distance routing, traffic-aware routing, and multi-constraint routing.

A key principle is that **route feasibility must be established before distance or travel-time efficiency is compared**.

### Experiment 4 – Scenario Resilience

The operational simulation compares collection strategies under different environmental and demand conditions, considering:

- Feasible collection trips.
- Collected tonnage.
- Service coverage.
- Round-trip distance and ETA.
- Fleet constraints.
- Facility capacity.
- Route feasibility.

## 6. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Interactive dashboard | Streamlit |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Explainability | Tree-path feature attribution |
| Visualisation | Plotly, Matplotlib |
| Network modelling | Graph-based routing and shortest-path algorithms |
| Financial analysis | Python and Excel |
| Research outputs | CSV, PNG, XLSX |

## 7. Repository Structure

The repository contains the application, research configuration, experimental outputs, and supporting visualisations.

```text
Malkajgiri-GTP-Digital-Twin/
│
├── app_gtp_upgraded.py
│
├── arch_six_layer_diagram.png
│
├── assumptions_register.csv
│
├── exp1_confusion_matrices.png
├── exp1_ml_benchmark_comparison.csv
├── exp1_roc_curves.png
│
├── exp2_global_feature_attribution.png
├── exp2_local_instance_explanations.png
├── exp2_shap_feature_importance.csv
├── exp2_shap_local_explanations.csv
├── exp2_tree_path_feature_importance.csv
├── exp2_tree_path_local_explanations.csv
│
├── exp3_routing_comparison.png
├── exp3_routing_feasible_summary.csv
├── exp3_routing_model_comparison.csv
│
├── exp4_operational_scenarios_comparison.csv
├── exp4_circular_segregation_sensitivity.csv
│
└── README.md
```

*Additional source files, configuration modules, charts, and research outputs may also be present in the repository.*

## 8. Running the Application

### Prerequisites

- Python 3.10 or later.
- pip package manager.
- Git.

### Step 1 – Clone the repository

```bash
git clone https://github.com/Akhil-ai-1/Malkajgiri-GTP-Digital-Twin.git
```

### Step 2 – Navigate to the project

```bash
cd Malkajgiri-GTP-Digital-Twin
```

### Step 3 – Install dependencies

If a `requirements.txt` file is available:

```bash
pip install -r requirements.txt
```

Otherwise, install the dependencies required by the application and its supporting modules.

### Step 4 – Launch the dashboard

```bash
streamlit run app_gtp_upgraded.py
```

The application should open in your default browser through the local Streamlit server.

## 9. Important Research Assumptions and Limitations

This project is a research prototype and should not be interpreted as a live municipal deployment.

The following limitations are important:

- **Synthetic telemetry:** The machine-learning models are trained on simulated operational data.
- **Schematic geography:** The spatial network uses schematic coordinates and Euclidean distances rather than verified municipal road-network distances.
- **Heuristic hazard modelling:** Toxic-plume exposure is approximated using a directional heuristic rather than a validated atmospheric dispersion model.
- **Modelled recovery destinations:** Facility capacities and locations are scenario inputs, not confirmation of operating municipal facilities.
- **Financial assumptions:** Fuel costs, processing yields, offtake prices, and recovery revenues require commercial validation.
- **Operational validation:** Real-world implementation requires municipal data, GIS integration, field calibration, and controlled pilot testing.

Biomedical waste, industrial hazardous waste, e-waste, and ordinary municipal solid waste require appropriate segregation and authorised handling. The prototype's capacity constraints should not be interpreted as regulatory approval of any shared treatment facility.

## 10. Potential Future Development

Potential extensions include:

- Integration with live IoT smart-bin sensors.
- GIS road-network and real-time traffic integration.
- Weather API integration.
- Live municipal fleet tracking.
- Predictive vehicle maintenance.
- Multi-period rolling-horizon optimisation.
- Citizen reporting and illegal-dumping alerts.
- Real operational data calibration.
- Integration with authorised recycling and recovery operators.

## 11. Academic Context

**Project:** Graduate Term Project (GTP)  
**Programme:** MBA – Logistics and Supply Chain Management  
**Institution:** Gati Shakti Vishwavidyalaya  
**Research Case:** Medchal–Malkajgiri, Telangana, India  
**Research Classification:** Simulation-Supported Single-Case Embedded Study

## 12. Author

**Karanam Akhil**  
MBA – Logistics and Supply Chain Management  
Gati Shakti Vishwavidyalaya

This project was independently developed as an academic research and technology-prototyping initiative exploring the intersection of municipal logistics, digital twins, artificial intelligence, and circular-economy systems.

---

*This repository is intended for academic research, experimentation, and demonstration. All simulated outputs and financial projections are subject to the assumptions and limitations documented in the research.*
