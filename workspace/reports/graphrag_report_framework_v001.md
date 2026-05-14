# GraphRAG Report Framework (v001)

> Source policy: This is a **structure-only framework** adapted from the paper's section flow.  
> No paper content is copied into this report body.

## 3. Methods

### 3.1 GraphRAG Workflow

#### 3.1.1 Source Document Preparation
- Data source scope:
- Input field policy (e.g., output-only / mixed):
- Cleaning and normalization:
- Split strategy:

#### 3.1.2 Text Unit Construction
- Chunking config (size / overlap / tokenizer):
- Number of text units generated:
- Token statistics:

#### 3.1.3 Entity and Relationship Extraction
- Entity schema (types used):
- Relationship schema (verbs / predicates):
- Extraction model and prompt notes:
- Quality control / filtering rules:

#### 3.1.4 Knowledge Graph Construction and Community Detection
- Graph build rules:
- Community detection settings:
- Hierarchy levels used (C0, C1, C2, C3):
- Root/sub-community mapping approach:

#### 3.1.5 Community Summarization
- Summary generation method:
- Summary fields captured:
- Consistency checks:

#### 3.1.6 Query Synthesis
- Query classes:
- Retrieval path by level:
- Final answer composition rule:

### 3.2 Global Sensemaking Question Generation
- Persona/task design:
- Question generation constraints:
- Number of questions and rationale:

### 3.3 Evaluation Criteria for Global Sensemaking
- Comprehensiveness:
- Diversity:
- Directness:
- Empowerment:

---

## 4. Analysis

### 4.1 Experimental Setup

#### 4.1.1 Dataset
- Dataset origin:
- Preprocessing decisions:
- Final corpus snapshot:

#### 4.1.2 Conditions
- C0:
- C3:
- TS:
- SS:
- (optional) C1/C2 diagnostic runs:

#### 4.1.3 Configuration
- Completion model:
- Embedding model:
- Runtime and budget constraints:
- Judge runs:

### 4.2 Experiment 1 Protocol (LLM-as-a-judge)
- Pairwise comparison design:
- Voting/aggregation rule:
- Logging format:

### 4.3 Experiment 2 Protocol (Claim-based)
- Claim extraction method:
- Claim clustering/diversity method:
- Alignment computation vs judge:

---

## 5. Results

### 5.1 Experiment 1 Results
- Pairwise score table:
- Win-rate summary:
- Example judgments:

### 5.2 Experiment 2 Results
- Claim count table:
- Diversity table:
- Alignment rate:

### 5.3 Cross-Condition Comparison
- 10K vs 50K:
- C0 vs C3:
- TS/SS gap analysis:

---

## 6. Discussion

### 6.1 Interpretation of Findings
- Why C0 performed better on global questions:
- Why C3 performed better on local-detail questions:
- Failure pattern interpretation:

### 6.2 Limitations of Current Pipeline
- Data field bias:
- Community depth imbalance:
- Judge variance / stochasticity:

### 6.3 Future Work
- Data mixture ablation (metadata + output):
- Edge confidence calibration:
- More questions / stronger judge protocol:

---

## 7. Conclusion
- One-paragraph project conclusion:
- Practical takeaway for deployment:
- Next immediate milestone:

---

## Appendix (Optional)
- A. Workflow trace with one real sample
- B. Root/sub-community visualization (C0~C3)
- C. Prompt snippets (generation/judge/claim)
- D. Reproducibility checklist
