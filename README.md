# IPL cricket analysis for beginners

Extract the ZIP first. Keep both CSV files beside the notebook and script.

## Jupyter
Open IPL.ipynb. Run each cell in order with Shift + Enter. If a library is missing, run `%pip install pandas matplotlib scikit-learn` in a new cell and restart the kernel. Change the year in step 8 or the two teams in step 13 and rerun that cell.

## Windows command prompt
Type cmd in the extracted folder's address bar and press Enter.

```
python -m pip install -r requirements.txt
python ipl.py
```

Close each graph window to continue. The script also saves three PNG charts. See sample_output.txt for a complete run.

## Short report
The first innings averaged 159.3 runs in 2021 and 190.4 in 2025. In the same two seasons, the share of matches with at least one 200 rose from 6/60 (10%) to 33/71 (46%). A fixed score of 180 therefore deserves different context across seasons.
## Season records and cap winners

| Year | Champion | Games with 200+ | Orange Cap • runs | Purple Cap • wickets |
|---|---|---:|---|---|
|2020|MI|9|KL Rahul 670|Kagiso Rabada 30|
|2021|CSK|6|Ruturaj Gaikwad 635|Harshal Patel 32|
|2022|GT|13|Jos Buttler 863|Yuzvendra Chahal 27|
|2023|CSK|25|Shubman Gill 890|Mohammed Shami 28|
|2024|KKR|27|Virat Kohli 741|Harshal Patel 24|
|2025|RCB|33|Sai Sudharsan 759|Prasidh Krishna 25|

- **Batting.** Gill's 890 in 2023 was the highest individual season total. Kohli scored 741 in 2024 and 657 in 2025. Both finished in the 2025 top five. For fantasy shortlists, check current batting position and appearances before using season volume.
- **Bowling.** Patel won twice, with eight fewer wickets in 2024 than in 2021. In 2025 Gujarat supplied both cap winners. Wickets measure dismissals credited to the bowler. Compare economy and overs separately if delivery data becomes available.
- **Chasing.** Punjab and Mumbai each won five high chases. Punjab led by rate at 5/11 (45.5%) versus Mumbai's 5/15 (33.3%). Chennai went 0/6. These sample sizes make the rankings uncertain. Count a target of 200 when the first side makes 199. Exclude DLS and Super Over games here to isolate ordinary chases.
- **Super Overs.** Six tied games required seven Super Overs. Punjab beat Mumbai after two in 2020. Delhi won three of the six games. The overall team tables use the eventual winner.
- **Umpires.** Nitin Menon had 69 on-field appointments, falling from 14 in 2020 to eight in 2025. This measures assignment frequency. Fan preference and umpiring quality cannot be inferred.

## Data and cleaning

The two bundled CSVs contain historical facts transcribed from the match summaries, playoff scorecards and statistical tables on the following Wikipedia season pages, contributed by Wikipedia editors.

[2020](https://en.wikipedia.org/wiki/2020_Indian_Premier_League) · [2021](https://en.wikipedia.org/wiki/2021_Indian_Premier_League) · [2022](https://en.wikipedia.org/wiki/2022_Indian_Premier_League) · [2023](https://en.wikipedia.org/wiki/2023_Indian_Premier_League) · [2024](https://en.wikipedia.org/wiki/2024_Indian_Premier_League) · [2025](https://en.wikipedia.org/wiki/2025_Indian_Premier_League). Adapted tables under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

- matches.csv uses year and source order as the key. Order counts listed fixtures, including gaps for eight abandoned, void or no-result entries removed before export. It can differ from official match numbering. The last decided fixture is the final. Scores exclude Super Over runs. DLS flags rain-adjusted results. Short games remain in descriptive averages.
- Team codes are CSK Chennai Super Kings, DC Delhi Capitals, GT Gujarat Titans, KKR Kolkata Knight Riders, LSG Lucknow Super Giants, MI Mumbai Indians, PBKS Punjab Kings (including Kings XI Punjab), RCB Royal Challengers Bengaluru (including Bangalore), RR Rajasthan Royals and SRH Sunrisers Hyderabad. Umpire initials for KN Ananthapadmanabhan were standardized.
- leaders.csv contains 60 records, five per metric per year. A shared wicket total for Rashid Khan in 2023 was expanded to 27. Blank comparison cells mean outside the supplied table or absent. Never add these partial columns to estimate career totals.


The script removes repeated rows and skips matches without a winner. The three charts show total wins, average first innings scores and wins by year. The heatmap uses zero for absent teams too. In the chase table a mean of 0.455 means 45.5% wins.

## Simple match prediction

Each team gets two indicator columns, one for batting first and another for chasing. A 1 marks the team's role in that game. Logistic regression learns how these roles relate to a chasing win. The current game's scores and result are excluded from the inputs. Each test year uses only earlier years for training. Final predictions assume the finalists and batting order are already known.

In 2025 the model got 34 of 71 games right (47.9%). Always choosing the chasing team would have got 37 right. The model picked Punjab in the final, but RCB won. Step 13 retrains on all years and gives MI a 58.8% chance when chasing against CSK. This is a classroom example. It ignores player availability, form and venue. Test those factors on fresh matches before relying on forecasts.
