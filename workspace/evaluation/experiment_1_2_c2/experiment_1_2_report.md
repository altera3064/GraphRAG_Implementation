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
- Conditions evaluated: `C0, C2, TS, SS`

## Question generation
The benchmark questions are generated in the same spirit as the paper: each persona/task pair produces broad sensemaking questions that target corpus-level understanding rather than single-fact lookup.

### Sample generated questions

|id|user|task|question|
|---|---|---|---|
|q000|Sports Journalist|Identify the main storylines that connect the games in this corpus.|Based on the collective game data, what are the overarching competitive narratives or shifts in momentum that define the performance trends across the various NBA communities represented in this corpus?|
|q001|Sports Journalist|Identify the main storylines that connect the games in this corpus.|Analyze the recurring patterns in team dynamics and player involvement throughout these games to identify the primary storylines that connect the different professional basketball communities mentioned.|

## Experiment 1 - LLM-as-a-judge
For each question, the answers from the six conditions are compared pairwise under the four paper criteria: comprehensiveness, diversity, directness, and empowerment. The judge returns winner/tie labels; repeated judgments are aggregated by majority vote.

### Average pairwise scores
### Pairwise score summary

|criterion|condition|avg_score|
|---|---|---|
|comprehensiveness|C0|66.67|
|comprehensiveness|C2|100|
|comprehensiveness|TS|16.67|
|comprehensiveness|SS|16.67|
|diversity|C0|66.67|
|diversity|C2|83.33|
|diversity|TS|33.33|
|diversity|SS|16.67|
|directness|C0|66.67|
|directness|C2|66.67|
|directness|TS|50|
|directness|SS|16.67|
|empowerment|C0|50|
|empowerment|C2|66.67|
|empowerment|TS|50|
|empowerment|SS|33.33|


## Experiment 2 - Claim-based evaluation
Each answer is decomposed into atomic factual claims. Comprehensiveness is measured as the claim count, and diversity is estimated by the number of complete-linkage clusters at ROUGE-L distance threshold 0.5.

### Claim-based metrics

|metric|C0|C2|TS|SS|
|---|---|---|---|---|
|comprehensiveness|47|58|16|23|
|diversity|26|28|12.5|18|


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

**Question**: Based on the collective game data, what are the overarching competitive narratives or shifts in momentum that define the performance trends across the various NBA communities represented in this corpus?

# NBA Competitive Narratives and Momentum Shifts

The current landscape of the NBA is defined by significant volatility, shifting player availability, and high-stakes pursuits for postseason positioning. The following analysis synthesizes the primary drivers of performance trends across the league.

### Competitive Volatility and Momentum Shifts
A recurring narrative across multiple communities is the presence of significant competitive volatility, where teams experience both historic milestones and sudden slumps. For instance, the Boston Celtics achieved a record-breaking 50-point victory over the Golden State Warriors but have recently lost five of their last seven games [Data: Reports (12)]. The Los Angeles Lakers are described as a powerhouse currently experiencing volatility with a 2-8 record [Data: Reports (4)], while the Houston Rockets have faced significant performance fluctuations, including a six-game losing streak [Data: Reports (2)].

In contrast to this volatility, some teams are demonstrating clear upward or stable trajectories:
* **The Utah Jazz** have experienced significant upward momentum, securing a playoff berth as the fifth seed in the Western Conference following victories against the Memphis Grizzlies, Denver Nuggets, Los Angeles Lakers, Philadelphia 76ers, and Toronto Raptors [Data: Reports (17)].
* **The Philadelphia 76ers** are positioned as strong title contenders, characterized by a six-game winning streak that included wins over the Washington Wizards, Brooklyn Nets, and Cleveland Cavaliers [Data: Reports (17, 0)].
* **The Denver Nuggets** maintain a high competitive standing as the reigning NBA champions, recently demonstrating dominance through performances by Nikola Jokic against the Indiana Pacers [Data: Reports (0)].
* **The Indiana Pacers** represent a community of competitive stability and historical milestones under head coach Rick Carlisle, though they face high-level competition from the Nuggets [Data: Reports (0)].

Conversely, other teams exhibit inconsistent or mixed trends. The Cleveland Cavaliers have shown mixed performance, securing victories over the Chicago Bulls and Washington Wizards but also suffering a loss to the Philadelphia 76ers [Data: Reports (0)]. The Washington Wizards' performance is characterized by inconsistent results, including wins against the Detroit Pistons but losses to the Brooklyn Nets, Cleveland Cavaliers, and Memphis Grizzlies [Data: Reports (10)].

### Impact of Player Availability and Superstar Performance
Player availability due to injuries and physical ailments serves as a defining factor in team dynamics and momentum shifts across almost all represented communities. Notable injury impacts include:
* **Boston Celtics:** Jaylen Brown, Payton Pritchard, and Derrick White [Data: Reports (12)].
* **Toronto Raptors:** OG Anunoby and Precious Achiuwa [Data: Reports (4)].
* **Brooklyn Nets:** Kevin Durant and Lamarcus Aldridge [Data: Reports (5)].
* **Chicago Bulls:** Zach Lavine and Patrick Williams [Data: Reports (13)].
* **Phoenix Suns:** Chris Paul and Cam Johnson [Data: Reports (16)].
* **Atlanta Hawks:** John Collins and De'Andre Hunter [Data: Reports (7)].
* **Portland Trail Blazers:** Damian Lillard and Anfernee Simons [Data: Reports (14)].

Complementing the impact of injuries is the central role of individual superstar performance, which remains a pillar of team identity and competitive output. Key players such as Stephen Curry for the Warriors [Data: Reports (15)], LeBron James and Anthony Davis for the Lakers [Data: Reports (4)], Jayson Tatum and Jaylen Brown for the Celtics [Data: Reports (12)], and Luka Doncic for the Mavericks [Data: Reports (1)] are highlighted as the primary drivers of their respective teams' performance and momentum.

### Organizational Shifts and Postseason Pursuits
The movement of high-profile players between organizations acts as a primary driver for community interconnectedness and organizational shifts. This is evidenced by the Toronto Raptors' roster changes involving Pascal Siakam [Data: Reports (4)], as well as the acquisition of RJ Barrett and Immanuel Quickley by the Raptors from the New York Knicks [Data: Reports (4)]. Other notable transitions include the connection between the Knicks and Mavericks via Jalen Brunson [Data: Reports (1)] and the move of Isaiah Hartenstein from the Rockets to the Clippers [Data: Reports (3)].

Finally, the pursuit of postseason positioning creates high-stakes narratives for teams navigating the middle of the standings. The Golden State Warriors are currently fighting for playoff positioning and may be required to participate in the NBA Play-In Tournament [Data: Reports (15)], while the New York Knicks are actively aiming to qualify for the playoffs [Data: Reports (1)].

### Sample claims: C0 for `q000`

- The Boston Celtics achieved a 50-point victory over the Golden State Warriors.
- The Boston Celtics have lost five of their last seven games.
- The Los Angeles Lakers have a 2-8 record.
- The Houston Rockets had a six-game losing streak.
- The Utah Jazz secured a playoff berth as the fifth seed in the Western Conference.
- The Utah Jazz defeated the Memphis Grizzlies.
- The Utah Jazz defeated the Denver Nuggets.
- The Utah Jazz defeated the Los Angeles Lakers.
- The Utah Jazz defeated the Philadelphia 76ers.
- The Utah Jazz defeated the Toronto Raptors.
