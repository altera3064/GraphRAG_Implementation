# GraphRAG Experiment 1 & 2 Report

## Overview
This report reproduces the paper-style evaluation flow for the NBA GraphRAG project: question generation, answer generation across C0-C3/TS/SS, LLM-as-a-judge pairwise comparison, and claim-based evaluation.

## How to run
```powershell
cd "C:\Users\Doohee Cho\Desktop\github\graphrag"; .\.venv\Scripts\python.exe .\scripts\run_experiment_1_2_paper_style.py
```

### Data split
- Indexed corpus: `C:\Users\Doohee Cho\Desktop\github\graphrag\workspace\output\text_units.parquet`
- Held-out reference labels (kept outside the graph): `C:\Users\Doohee Cho\Desktop\github\graphrag\preprocessed_qfs\labels\train.jsonl`
- Questions generated: `2`
- Conditions evaluated: `C0, C3, TS, SS`

## Question generation
The benchmark questions are generated in the same spirit as the paper: each persona/task pair produces broad sensemaking questions that target corpus-level understanding rather than single-fact lookup.

### Sample generated questions

|id|user|task|question|
|---|---|---|---|
|q000|Sports Journalist|Identify the main storylines that connect the games in this corpus.|Based on the collective game data, what are the overarching competitive narratives and team-level trends that define the current landscape of the NBA across these specific franchises?|
|q001|Sports Journalist|Explain which teams and players most often shape the key narratives.|Based on the collective game data, which specific teams and player groupings emerge as the primary drivers of major narrative shifts, and how do their recurring performance patterns define the overall competitive landscape of this dataset?|

## Experiment 1 - LLM-as-a-judge
For each question, the answers from the six conditions are compared pairwise under the four paper criteria: comprehensiveness, diversity, directness, and empowerment. The judge returns winner/tie labels; repeated judgments are aggregated by majority vote.

### Average pairwise scores
### Pairwise score summary

|criterion|condition|avg_score|
|---|---|---|
|comprehensiveness|C0|66.67|
|comprehensiveness|C3|100|
|comprehensiveness|TS|16.67|
|comprehensiveness|SS|16.67|
|diversity|C0|66.67|
|diversity|C3|100|
|diversity|TS|0|
|diversity|SS|33.33|
|directness|C0|16.67|
|directness|C3|83.33|
|directness|TS|50|
|directness|SS|50|
|empowerment|C0|16.67|
|empowerment|C3|83.33|
|empowerment|TS|16.67|
|empowerment|SS|83.33|


## Experiment 2 - Claim-based evaluation
Each answer is decomposed into atomic factual claims. Comprehensiveness is measured as the claim count, and diversity is estimated by the number of complete-linkage clusters at ROUGE-L distance threshold 0.5.

### Claim-based metrics

|metric|C0|C3|TS|SS|
|---|---|---|---|---|
|comprehensiveness|38|40|22|18|
|diversity|26.5|27.5|17|13.5|


### Judge / claim alignment
- Alignment rate across comprehensiveness/diversity pairwise comparisons: **79.17%**

## Corpus snapshot
- Text units: 80
- Communities: 58
- Community levels: {0: 18, 1: 34, 2: 6}

## Held-out labels
The label file is retained as a held-out reference so the graph index is not contaminated by the gold summary.

## Notes
- The experiment pipeline follows the paper's structure but is adapted to the NBA corpus.
- Experiment 1 uses the paper's four criteria and pairwise judge format.
- Experiment 2 uses LLM-based claim extraction plus ROUGE-L clustering to estimate comprehensiveness and diversity.
- The script is configured to work with the current local OpenRouter proxy-based setup.

## Representative samples
### Sample answer: C0 for `q000`

**Question**: Based on the collective game data, what are the overarching competitive narratives and team-level trends that define the current landscape of the NBA across these specific franchises?

# NBA Competitive Landscape and Team Trends

The current NBA landscape is defined by a complex interplay of individual brilliance, significant physical health challenges, and high levels of competitive volatility. The following analysis outlines the overarching narratives shaping the league.

### Player Health and Availability
A dominant theme across nearly all analyzed franchises is the significant impact of player injuries and physical health on team availability and performance stability [Data: Reports (1, 2, 3, 4, 5, +more)]. The loss of key personnel can drastically alter a team's trajectory. Notable examples of players sidelined by injury include Jaylen Brown (hand injury), LeBron James and Anthony Davis (physical setbacks), Kevin Durant (MCL sprain), and Zion Williamson (fractured foot) [Data: Reports (4, 5, 11, 12, 16)]. 

Furthermore, recurring injury concerns for players such as Kristaps Porzingis, Bradley Beal, Kyle Kuzma, C Thomas Bryant, and Jamal Murray continue to be significant factors for their respective organizations [Data: Reports (0, 10)].

### Competitive Volatility and Postseason Positioning
The league is characterized by extreme competitive volatility, where teams frequently oscillate between historic milestones and difficult losing stretches [Data: Reports (1, 2, 4, 5, 12, 13, 15)]. For instance, the Boston Celtics achieved a historic 50-point victory but have recently lost five of their last seven games [Data: Reports (12)]. Similarly, the Golden State Warriors have experienced both a ten-game home winning streak and one of the worst losses in franchise history [Data: Reports (15)].

This volatility directly impacts postseason positioning. Many franchises are currently navigating critical battles for playoff qualification, while others may be forced to face the NBA Play-In Tournament to secure their standing [Data: Reports (1, 11, 13, 15)]. The Golden State Warriors, specifically, may be required to participate in the Play-In Tournament [Data: Reports (15)].

### Individual Performance and Organizational Dynamics
Individual player performance remains a primary driver of team success, with star players frequently delivering high-scoring, versatile statistical outputs [Data: Reports (1, 4, 5, 7, 12, 13, 14, 16)]. Recent standout performances include Jayson Tatum's 40-point game, LeBron James's 29-point, 12-rebound, and nine-assist game, and Damian Lillard's 44-point performance [Data: Reports (4, 12, 14)].

The professional landscape is also heavily shaped by player movement and organizational transitions, which serve as connective tissue between franchises [Data: Reports (1, 3, 4, 5, 13, 14)]. This is evidenced by the Toronto Raptors' roster changes involving Pascal Siakam and RJ Barrett, and the professional link between the Knicks and Mavericks via Jalen Brunson [Data: Reports (1, 4)]. Additionally, players like Caris LeVert, Kristaps Porzingis, and Russell Westbrook maintain professional ties to multiple organizations [Data: Reports (0, 10)].

### Team-Specific Performance Trends

*   **Contenders and Success Stories:** The Denver Nuggets maintain a high competitive standing as the reigning NBA champions, driven by two-time NBA MVP Nikola Jokic [Data: Reports (0)]. The Philadelphia 76ers are currently positioned as title contenders, supported by a six-game winning streak that included victories over the Washington Wizards, Brooklyn Nets, and Cleveland Cavaliers [Data: Reports (17)]. The Utah Jazz have also demonstrated significant success, securing a fifth seed in the Western Conference and earning victories against the Denver Nuggets, Los Angeles Lakers, Philadelphia 76ers, and Toronto Raptors [Data: Reports (17)]. The Indiana Pacers are characterized by strong leadership under head coach Rick Carlisle and a roster featuring Tyrese Haliburton and Myles Turner [Data: Reports (0)].
*   **Mixed Results and Struggles:** The Cleveland Cavaliers exhibit mixed trends, showing victories against the Chicago Bulls and Washington Wizards but suffering losses to the Philadelphia 76ers [Data: Reports (0)]. The Washington Wizards' performance is marked by a mix of results, including wins against the Detroit Pistons and losses to the Brooklyn Nets, Cleveland Cavaliers, and Memphis Grizzlies [Data: Reports (10)].
*   **Inter-team Dynamics:** Beyond the scoreboard, the community is occasionally shaped by inter-team tensions and physical altercations, such as criticisms directed at Rudy Gobert and a physical altercation between the Orlando Magic and Minnesota Timberwolves [Data: Reports (17)].

### Sample claims: C0 for `q000`

- Jaylen Brown has been sidelined by a hand injury.
- LeBron James has experienced physical setbacks.
- Anthony Davis has experienced physical setbacks.
- Kevin Durant has an MCL sprain.
- Zion Williamson has a fractured foot.
- Kristaps Porzingis has recurring injury concerns.
- Bradley Beal has recurring injury concerns.
- Kyle Kuzma has recurring injury concerns.
- C Thomas Bryant has recurring injury concerns.
- Jamal Murray has recurring injury concerns.
