# IPL Cricket Analysis and Prediction

**Arul Sumith · B.Tech Information Technology · JP College of Engineering**

## Opening speech

> Good morning. I’m Arul Sumith. My project asks two questions. How has IPL scoring changed over time? And how well can we predict a winner using only the two teams and their batting order?
>
> I used Python to analyse 409 matches with a winner from 2020 to 2025. I found that in 2021, only 6 out of 60 games had a team score 200 or more. By 2025, that figure had risen to 33 out of 71.
>
> I also tested a Logistic Regression model. It predicted 34 of 71 matches correctly in 2025. Simply choosing the chasing team would have given 37 correct answers. I’ll show how I calculated these results and why the model needs more information.

## What to show during the review

1. Open **IPL.ipynb** and run the cells in order with **Shift + Enter**. Show the first five rows of each CSV.
2. At step 6, show the line graph. Explain that the average first innings score rose from about 159 in 2021 to 190 in 2025.
3. At step 8, change `year = 2025` to `year = 2023` and run that cell again. Point out Gill’s 890 runs and Shami’s 28 wickets.
4. At step 12, show the model’s prediction for the 2025 final. It picked Punjab Kings. Royal Challengers Bengaluru won.
5. At step 13, try CSK batting first and MI chasing. Then swap the teams and rerun the cell to show how batting order changes the inputs.

## Understanding the two files

| File | What one row represents | What I use it for |
|---|---|---|
| matches.csv | One decided game, including both scores, winner and umpires | Team records, charts and prediction |
| leaders.csv | One player’s season total for runs or wickets | Top-five comparisons and cap winners |

**தமிழில்** ஒரு போட்டியில் முதலில் பேட்டிங் செய்யும் அணி `first`. இலக்கைத் துரத்தும் அணி `chaser`. வென்ற அணி `winner`. ஒரு சீசனில் அதிக ரன்கள் எடுத்த ஐந்து வீரர்கள் மற்றும் அதிக விக்கெட்டுகள் எடுத்த ஐந்து பந்துவீச்சாளர்களின் விவரங்கள் மட்டுமே இரண்டாவது கோப்பில் உள்ளன.

## Code walkthrough in English and Tamil

The steps follow the notebook. Each example shows selected lines from the full program.

### 1. Load the libraries and the two CSV files

```python
matches = pd.read_csv("matches.csv")
```

I use Pandas to read tables, Matplotlib to draw charts and scikit-learn to train the model.

**தமிழில்** CSV கோப்பை அட்டவணையாகப் படிக்கிறேன். head() முதல் ஐந்து வரிகளைக் காட்டும்.

### 2. Clean the data

```python
matches = matches.dropna(subset=["winner"])
```

I remove games with no winner and repeated rows. Sorting by season and match order puts the final last.

**தமிழில்** வெற்றியாளர் விவரம் இல்லாத போட்டிகளையும் நகல் பதிவுகளையும் நீக்குகிறேன்.

### 3. Compare teams and find each year's champion

```python
wins = matches["winner"].value_counts()
champions = matches.groupby("year")["winner"].last()
```

I count wins for each team. The last winner in each sorted season is the champion.

**தமிழில்** மொத்த வெற்றிகளையும் கோப்பையை வென்ற அணியையும் தனித்தனியாகக் கணக்கிடுகிறேன்.

### 4. Find Super Over games

```python
tied = matches[matches["super_overs"] > 0]
```

Six games ended level. One needed two Super Overs, so the total was seven.

**தமிழில்** ஆறு போட்டிகள் சமனில் முடிந்தன. ஒரு போட்டியில் இரண்டு சூப்பர் ஓவர்கள் நடந்ததால் மொத்தம் ஏழு.

### 5. Count how often each umpire worked

```python
umpires = pd.concat([matches["umpire1"], matches["umpire2"]])
```

I combine both umpire columns and count appearances. Nitin Menon leads with 69 appointments. This measures frequency, not fan votes.

**தமிழில்** இரண்டு நடுவர்களின் பெயர்களையும் ஒரே பட்டியலில் சேர்த்து ஒவ்வொருவரும் எத்தனை போட்டிகளில் பணியாற்றினார்கள் என்று எண்ணுகிறேன்.

### 6. Count matches where either team reached 200

```python
high = matches[(matches["score1"] >= 200) | (matches["score2"] >= 200)]
```

The | symbol means OR. Either team can reach 200. Even if both do, I count the match once. There were 113 such games.

**தமிழில்** ஏதாவது ஓர் அணி 200 ரன்கள் எடுத்தாலும் அந்தப் போட்டியைச் சேர்க்கிறேன். இரு அணிகளும் எடுத்தாலும் ஒருமுறை மட்டுமே எண்ணுகிறேன்.

### 7. Compare teams chasing targets of 200 or more

```python
hard = normal[normal["score1"] >= 199].copy()
hard["won"] = hard["chaser"] == hard["winner"]
```

A score of 199 sets a target of 200. I exclude rain-adjusted DLS results and Super Over games. Punjab won 5 of 11 such chases.

**தமிழில்** முதல் அணி 199 ரன்கள் எடுத்தால் வெற்றி இலக்கு 200. அதனால்தான் இங்கே 199 முதல் கணக்கிடுகிறேன்.

### 8. Compare batters and bowlers

```python
year = 2025
batters = players[players["metric"] == "runs"]
bowlers = players[players["metric"] == "wickets"]
```

I separate runs and wickets and select a season. Missing players may be outside the top five.

**தமிழில்** ஆண்டை மாற்றினால் அந்த சீசனில் முன்னிலையில் உள்ள வீரர்களைப் பார்க்கலாம்.

### 9. Find the cap winners

```python
orange = batters.sort_values("total", ascending=False).drop_duplicates("year")
purple = bowlers.sort_values("total", ascending=False).drop_duplicates("year")
```

I sort totals from highest to lowest and keep the first row for each year. The same method finds both caps.

**தமிழில்** அதிக ரன்கள் எடுத்தவருக்கு ஆரஞ்சு கேப். அதிக விக்கெட்டுகள் எடுத்தவருக்கு பர்ப்பிள் கேப்.

### 10. Show wins by team and year as a heatmap

```python
table = pd.crosstab(matches["winner"], matches["year"])
plt.imshow(table, cmap="Blues", aspect="auto")
```

Each heatmap cell shows wins for one team in one season. A darker blue means more wins. Zero can also mean the team did not participate.

**தமிழில்** வரிசையில் அணி, நெடுவரிசையில் ஆண்டு. நிறம் அடர்த்தியாக இருந்தால் வெற்றிகள் அதிகம்.

### 11. Prepare the prediction inputs

```python
X = pd.get_dummies(matches[["first", "chaser"]], dtype=int)
y = (matches["winner"] == matches["chaser"]).astype(int)
```

X stores the two teams and their batting roles as zeros and ones. If CSK bats first and MI chases, first_CSK and chaser_MI are 1. The answer y is 1 if MI wins and 0 if CSK wins.

**தமிழில்** X என்பது மாடலுக்குக் கொடுக்கும் தகவல். y என்பது சரியான விடை. போட்டியின் ஸ்கோரை உள்ளீடாகக் கொடுக்கவில்லை.

### 12. Train on older seasons and test one year at a time

```python
train = matches["year"] < season
test = matches["year"] == season
model.fit(X[train], y[train])
accuracy = model.score(X[test], y[test])
```

For each year I train on earlier seasons, then test on that year. fit learns from past results. score returns the fraction of correct predictions.

**தமிழில்** 2025 போட்டிகளைக் கணிக்க 2020 முதல் 2024 வரை நடந்த போட்டிகளை வைத்து மாடலுக்குப் பயிற்சி கொடுக்கிறேன்.

### 13. Try your own match using all six seasons for training

```python
first = "CSK"
chaser = "MI"
chance = model.predict_proba(game)[0][1]
```

After testing, I train on all six seasons for a hypothetical game. The model gives MI a 58.8% chance while chasing against CSK. This is one estimate, separate from test accuracy.

**தமிழில்** 58.8% என்பது இந்தப் போட்டியில் MI வெல்லும் என மாடல் கணித்த வாய்ப்பு. 47.9% என்பது 2025 போட்டிகளில் சரியாகக் கணித்த சதவீதம்.


## Viva questions and short answers

**Why did you choose Logistic Regression?**  
There are two possible outcomes. The chasing team wins or loses. Logistic Regression estimates the probability of a win.

**How did you calculate accuracy?**  
I divided correct predictions by all tested matches. In 2025, 34 ÷ 71 × 100 gave 47.9%.

**Why did you test on later years?**  
It copies a real prediction situation. At the start of 2025, I could only learn from earlier results.

**Can the model predict the champion before the season begins?**  
No. It predicts an individual match once the two teams and batting order are known. For the final, it needs both finalists.

**What would you improve?**  
I would add venue, recent form and confirmed playing elevens, then test on a new season against the same simple comparison.

## Closing speech

> My main finding is that 200-run scores became more common in this sample. I also learned why a prediction model needs a fair comparison. In 2025, choosing the chasing team beat my model by three matches. My next step would be to test whether recent form and venue improve the results. Thank you.

---

## Supporting figures and project reference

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

## Prediction method

Each team gets two indicator columns, one for batting first and another for chasing. A 1 marks the team's role in that game. Logistic regression learns how these roles relate to a chasing win. The current game's scores and result are excluded from the inputs. Each test year uses only earlier years for training. Final predictions assume the finalists and batting order are already known.

In 2025 the model got 34 of 71 games right (47.9%). Always choosing the chasing team would have got 37 right. The model picked Punjab in the final, but RCB won. Step 13 retrains on all years and gives MI a 58.8% chance when chasing against CSK. This is a classroom example. It ignores player availability, form and venue. Test those factors on fresh matches before relying on forecasts.

## Setup and execution

## Jupyter
Open IPL.ipynb. Run each cell in order with Shift + Enter. If a library is missing, run `%pip install pandas matplotlib scikit-learn` in a new cell and restart the kernel. Change the year in step 8 or the two teams in step 13 and rerun that cell.

## Windows command prompt
Type cmd in the extracted folder's address bar and press Enter.

```
python -m pip install -r requirements.txt
python ipl.py
```

Close each graph window to continue. The script also saves three PNG charts. See sample_output.txt for a complete run.

