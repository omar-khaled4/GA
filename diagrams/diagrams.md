# Diagrams (Mermaid - GitHub renders these automatically)

## 1. GA flowchart
```mermaid
flowchart TD
    A(["Start"]) --> B["Load and validate dataset<br/>stratified train/test split"]
    B --> C["Create initial population<br/>(random binary chromosomes + all-ones)"]
    C --> D["Evaluate fitness of every chromosome<br/>Decision Tree + 5-fold CV on TRAIN only"]
    D --> J{"Last generation?"}
    J -- "No" --> E["Elitism: copy the best E chromosomes"]
    E --> F["Selection: tournament or roulette wheel"]
    F --> G["Crossover: single / two-point / uniform"]
    G --> H["Mutation: bit-flip<br/>(repair empty chromosome)"]
    H --> I{"New population full?"}
    I -- "No" --> F
    I -- "Yes" --> D
    J -- "Yes" --> K["Return the best chromosome"]
    K --> L["Evaluate ONCE on the TEST set<br/>accuracy, precision, recall, F1, k, reduction"]
    L --> M(["End"])
```

## 2. Block diagram
```mermaid
flowchart LR
    DS[("breast_cancer_dataset.csv")] --> PRE["source_code.py<br/>validate + stratified split"]
    PRE -->|"train"| GA
    subgraph GA["GA engine (ga.py)"]
        direction TB
        POP["Population<br/>genetic_selection.py"] --> FIT["Fitness<br/>fitness.py"]
        FIT --> ELI["Elitism"]
        ELI --> SEL["Selection<br/>ga_operators.py"]
        SEL --> CRS["Crossover<br/>ga_operators.py"]
        CRS --> MUT["Mutation<br/>mutation.py"]
        MUT --> POP
    end
    GA -->|"best feature subset"| EVAL["Final test evaluation<br/>(test set, once)"]
    PRE -->|"test"| EVAL
    BASE["Baseline: all 30 features<br/>baseline_dt.py"] --> OUT
    EVAL --> OUT["Outputs: CSV/JSON, plots, GUI"]
```

## 3. Use-case diagram (user's point of view)
```mermaid
flowchart LR
    U(("User"))
    U --> UC1(["Load and verify dataset"])
    U --> UC2(["Choose GA parameters<br/>selection, crossover, mutation, population, generations, runs, alpha, beta"])
    U --> UC3(["Run all-features baseline"])
    U --> UC4(["Run GA feature selection"])
    U --> UC5(["View accuracy, feature reduction<br/>and selected feature names"])
    U --> UC6(["View convergence and comparison charts"])
    UC4 -. "includes" .-> UC2
    UC5 -. "extends" .-> UC4
```
