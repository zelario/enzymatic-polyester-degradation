# Survival Kit
A structured, jargon-free reference covering the biology, chemistry, databases, representations, models, validation setup, and data science principles behind this project.

---

### 1. Polymer Chemistry and PETase Biology

**PET (Polyethylene Terephthalate) and Why It Is Hard to Degrade**
PET is a rigid, **aromatic polyester** made of repeating terephthalate (benzene ring) and ethylene glycol units linked by **ester bonds**. It is difficult for enzymes to break down because it is insoluble in water (enzymes must act on a solid surface), its chains pack tightly into crystalline regions, and its bulky aromatic rings create steric hindrance around the ester bonds.

**Aromatic vs. Aliphatic Polyesters vs. Polyurethanes (PUR)**
The chemistry of a plastic dictates which enzymes can attack it:

* **Aromatic / Semi-Aromatic Polyesters (PET, PBAT, PEF):** contain rigid aromatic or cyclic rings (terephthalate in PET/PBAT; furan ring in PEF) linked by ester bonds. They are often degraded by the same cutinase/PETase families via aromatic stacking interactions.
* **Aliphatic Polyesters (PLA, PBS):** flexible carbon chains with ester bonds but **no aromatic rings**. They do not require aromatic stacking and are frequently degraded by different proteases, lipases, or depolymerases.
* **Polyurethanes (PUR):** held together by **urethane (carbamate) bonds** rather than simple ester bonds, making them chemically distinct from PET.

This chemical hierarchy directly matches our ESM-2 SVM zero-shot transfer rates: **aromatic/semi-aromatic (36.4%) > aliphatic (18.6%) > PUR (0.0%)**.

**$\alpha/\beta$-Hydrolase Fold, Catalytic Triad (`Ser-His-Asp`), and `GxSxG` Motif**
Most PET-degrading enzymes belong to the **$\alpha/\beta$-hydrolase** superfamily. Their chemical "engine" is the **catalytic triad** (`Ser-His-Asp`), where the nucleophilic **Serine** breaks the ester bond while **Histidine** and **Aspartate** activate it. This catalytic Serine sits inside a conserved 5-residue motif called the **lipase box (`GxSxG`)**. Because ordinary `EC 3.1.1.*` esterases share this exact same fold, triad, and `GxSxG` motif, these alone cannot separate PETases from regular esterases.

**What Makes a PETase Special (Active-Site Cleft & $\pi$-$\pi$ Stacking)**
To hydrolyze bulky, solid PET rather than small soluble esters, PETases rely on specialized structural adaptations around the catalytic site:

* **A wider, more open active-site cleft** (e.g., substituting a bulky Phenylalanine with a smaller `Ser238` in *IsPETase*) to reduce steric clash with the rigid polymer chain.
* **Aromatic residues for $\pi$-$\pi$ stacking** (e.g., `Trp159` at position X1 of `GxSxG`, plus `Trp185` and `Tyr87`), which form hydrophobic/aromatic interactions that grip the benzene ring of PET.

**Disulfide Bonds (Cysteines) and Type I vs. Type II PETases**
Cysteine pairs form covalent **disulfide bonds** that stabilize the 3D protein structure. All canonical PETases share one conserved disulfide bond near the C-terminus, and they split into two classic types:

* **Type I PETases / Thermophilic Cutinases (e.g., *LCC*, *TfCut2*):** have **1 disulfide bond**. They are typically more thermostable and work best at high temperatures (~60–70 °C, near PET's glass transition temperature, where polymer chains become more flexible).
* **Type II PETases (e.g., *IsPETase*):** have a **2nd disulfide bond** right next to the active site (`Cys203–Cys239`) plus an extended loop. This extra bond stabilizes a wider, more flexible cleft, allowing activity at mild temperatures (30–40 °C), though with lower thermostability.

This is why our **cysteine features** (count, parity, spacing) have strong biological support.

**Signal Peptides (Secretion), Initial Methionine (`M`), and Physicochemical Properties**

* **Signal Peptide & Secretion:** Because solid plastic polymers are far too large to enter a microbial cell, PETases must be **secreted outside the cell**. They carry an N-terminal **signal peptide** (typically ~20–35 amino acids) that directs the enzyme out of the cell before being cleaved off.
* **Initial Methionine (`M`):** Corresponds only to the translation start codon (`AUG`) and is frequently cleaved *in vivo* or omitted in crystallized constructs. Stripping it uniformly removes a database artifact without losing catalytic signal.
* **GRAVY, pI, and Aromaticity:** **GRAVY** measures overall hydrophobicity (important for adhering to the hydrophobic plastic surface); **pI (isoelectric point)** reflects net surface charge at physiological pH (e.g., *IsPETase* has a high pI ~9.6 vs. *TfCut2* ~6.3); **aromaticity** tracks the fraction of `F, W, Y` residues involved in $\pi$-$\pi$ stacking.

---

### 2. Databases and Sequence Homology

**PAZy (Plastics-Active Enzymes Database)**
A specialized database dedicated exclusively to enzymes with laboratory-verified (*wet-lab*) activity on plastics. It is the source of our 317 positives (PETases) and the 91 enzymes acting on other plastics used in the *zero-shot* evaluation.

**UniProt and Swiss-Prot**
**UniProt** is the world's largest repository of protein sequences, split into two main divisions:

* **TrEMBL:** millions of proteins annotated automatically by computer algorithms (contains substantial noise and errors).
* **Swiss-Prot:** the "VIP" section, manually reviewed and validated by biologists based on published literature.

Using **UniProt Swiss-Prot** for our putative negative controls ensures that sequences, EC functions, and secretion annotations are reliable rather than automated noise.

**EC 3.1.1.\* and EC 3.1.1.101 (Enzyme Commission)**
An EC number is the chemical "postal code" of an enzyme, narrowing down its reaction step by step:

* **3:** Hydrolases (enzymes that cleave bonds using water).
* **3.1:** Hydrolases acting on ester bonds (esterases).
* **3.1.1:** Carboxylic ester hydrolases (lipases, cutinases, carboxylesterases, and PETases).
* **3.1.1.101:** The specific EC subclass officially assigned to PETases.

By selecting negative controls from `EC 3.1.1.*` (excluding `EC 3.1.1.101` and any homolog at `>= 70%` identity to PAZy), we force the model to distinguish PETases from their closest enzymatic relatives rather than from random proteins.

**Sequence Identity, Homology, and the *Twilight Zone* (~30%)**
**Sequence identity** is the percentage of exact amino acid matches between two aligned proteins. In structural biology (Rost, 1999), **~20–35% identity** is known as the ***twilight zone***: above 30–40%, two proteins almost always share the same 3D fold and often similar function; below 30%, sequence similarity becomes too weak to reliably infer structure or function by alignment alone. Evaluating at **30% identity** therefore tests true generalization to remote enzyme families — and explains why highly divergent archaeal/metagenomic PETases (such as `PET46`) are the hardest for models to catch.

**MMseqs2**
An ultra-fast tool for comparing and clustering protein sequences by amino acid sequence identity. We used it to group homologous enzymes into clusters at **70%, 50%, and 30%** identity.

---

### 3. Feature Representations and Compression

**Manual Biological Features (86 features)**
Handcrafted biochemical descriptors extracted directly from the primary sequence: sequence length (1), physicochemical properties (12), cysteine/disulfide patterns (7), `GxSxG` motif-window summaries (6), and separate N-terminal, core, and C-terminal regional amino acid composition (60). We pruned the original 142 features down to 86 by removing 20 redundant global AAC columns and 36 biologically unsupported reduced-alphabet dipeptides.

**ESM-2 (Evolutionary Scale Modeling)**
A Transformer (the same core architecture behind GPT) developed by Meta and pretrained on millions of natural protein sequences (UniRef50). It learns the "grammar" of evolution by predicting masked amino acids.

When given an enzyme, it outputs a 1,280-dimensional vector (an *embedding*) summarizing the sequence, evolutionary family, and implicit 3D structural cues. Using **"frozen"** embeddings means we did not retrain or fine-tune ESM-2; we used it strictly as a fixed feature extractor.

**PCA (Principal Component Analysis)**
A data compression technique that condenses correlated variables into a smaller set of uncorrelated components capturing the main variance. We compress the 86 manual features into **30 components** and the 1,280 ESM-2 dimensions into **50 components**, reducing noise and preventing overfitting on ~500 training enzymes per fold. PCA is always fitted strictly inside each training fold (*fold-safe*).

---

### 4. The 3 Machine Learning Models

All three models receive the exact same numerical inputs (either the 30 PCA components of manual features or the 50 PCA components of ESM-2 embeddings) and output a score/probability of being a PETase. The difference lies in how they draw the decision boundary between `0` and `1`.

**Logistic Regression**
A **linear** model. It assigns a fixed weight to each input variable, sums them up, and passes the result through a sigmoid curve to produce a probability between 0 and 1.

In practice, it separates positives and negatives with a single straight line (or hyperplane). Because it is simple, it resists overfitting on small datasets and allows direct inspection of feature weights (which is how we generated the Top 15 biological features plot). Its main limitation is that it cannot capture complex, non-linear relationships.

**Histogram Gradient Boosting (HGB)**
A model based on sequential **decision trees** (similar to XGBoost or LightGBM). Instead of building one massive tree, it builds dozens of small trees one after another, where each new tree tries to correct the errors made by the previous ones.

The word "Histogram" is a technical optimization: it groups continuous values into discrete bins so training runs much faster. It excels on large tabular datasets, but on smaller datasets like ours (634 enzymes) and dense spaces like embeddings, it tends to memorize noise unless heavily regularized.

**SVM with RBF Kernel (Support Vector Machine)**
An SVM finds the decision boundary that separates the two classes while maximizing the safety margin between the hardest boundary points (the *support vectors*).

The secret is the **RBF (Radial Basis Function) kernel**: instead of slicing the data with a flat plane, it measures similarity by distance ($K(x, x') = \exp(-\gamma \|x - x'\|^2)$), mathematically projecting the data into a higher-dimensional space where it can draw curved boundaries and "islands" around groups of PETases. That is why it performed so well with ESM-2 at 30% sequence identity: it isolates distinct PETase families without requiring all of them to sit on the same side of a straight line.

---

### 5. Validation Strategy, Metrics, and Generalization

**StratifiedGroupKFold**
Our 5-fold cross-validation scheme. It enforces two rules simultaneously:

* **Group:** all enzymes belonging to the same MMseqs2 cluster are strictly kept in the same fold (never split between training and test sets).
* **Stratified:** keeps the ratio of positives and negatives as balanced as possible across all folds.

**Evaluation Metrics (ROC-AUC, Precision, Recall, F1-Score, FPR)**

* **ROC-AUC** measures the model's **ranking** ability independently of any classification threshold. A score of `0.942` means that if you pick one PETase and one non-PETase at random, the model assigns a higher score to the PETase 94.2% of the time.
* **Precision** asks: *"When the model predicts PETase, how often is it right?"*
* **Recall** asks: *"Out of all true PETases, how many did the model find?"*
* **F1-Score** is the harmonic mean of Precision and Recall after applying a fixed decision threshold (`0` or `1`).
* **FPR (False Positive Rate)** asks: *"Out of all negative controls, how many were wrongly flagged as PETases?"*

At 30% identity, our ESM-2 SVM achieves very high Precision (~95%) and very low FPR (0–2% externally), while Recall sits around ~70%. In practice, the model is **conservative and trustworthy for screening**: when it flags a candidate, it is very likely PETase-like, though it can still miss rare, highly divergent families.

**Zero-Shot Generalization**
Testing a trained model directly on a new task or domain it was never trained on, with zero retraining. In `08_cross_polymer_zeroshot.ipynb`, we evaluated our PET-only models on 91 held-out PAZy enzymes active on other plastics to test whether the learned representations naturally reflect polymer chemistry.

---

### 6. Core Data Science Pitfalls (and How We Prevented Them)

**Overfitting**
Overfitting happens when a model memorizes the training data — including random noise, database quirks, or near-identical sequences — instead of learning true biological patterns. An overfitted model looks great on familiar data but collapses on genuinely new enzyme families.

We actively prevented overfitting at **seven** levels:
1. **Homology-reduced splitting (`MMseqs2` + `StratifiedGroupKFold`):** Evaluates at 70%, 50%, and 30% identity so the model cannot cheat by memorizing close homologs across folds.
2. **Dimensionality reduction (`PCA`):** Compresses 86 features → 30 and 1,280 ESM-2 dimensions → 50, avoiding the "too many variables, too few samples" trap (~500 training enzymes per fold).
3. **Feature pruning (142 → 86 features):** Removed redundant global AAC features and unsupported reduced-alphabet dipeptides to cut noise.
4. **Frozen embeddings (no fine-tuning):** Kept the 650M-parameter ESM-2 model frozen as a fixed feature extractor rather than fine-tuning millions of weights on 634 sequences.
5. **Fold-safe `Pipeline`:** Scaling (`StandardScaler`) and `PCA` are fitted strictly inside each training fold, never touching the held-out test fold.
6. **Fixed, regularized models:** Used regularized classifiers (L2 Logistic Regression, margin-regularized RBF SVM) with fixed hyperparameters — no repeated tuning on test folds.
7. **External stress testing:** Validated on 1,430 unseen Swiss-Prot enzymes (`< 30%` identity) and 91 non-PET PAZy enzymes to confirm generalization outside cross-validation.

**Data Leakage**
Occurs when information from the test set accidentally sneaks into training, artificially inflating performance metrics. We guarded against both main forms:

* **Homology leakage:** Putting highly similar enzymes in both train and test sets (prevented by keeping every `MMseqs2` cluster intact in one fold — including the 157-enzyme mega-cluster at 30%).
* **Preprocessing leakage:** Computing scaling statistics or PCA axes on the full dataset before splitting (prevented by wrapping preprocessing inside a scikit-learn `Pipeline` fitted strictly per fold).

**Confounding & Shortcut Learning**
When a model achieves high accuracy by exploiting an artificial database quirk instead of real biology. Early in the project, we caught three potential shortcuts between PAZy and UniProt: missing initial Methionine (`M`), different sequence length ranges, and secretion status. We eliminated them by stripping the initial `M` from all sequences, restricting lengths to `176–770 aa`, and stratifying negative controls by taxonomic domain, 50-aa length bin, and secretion.
