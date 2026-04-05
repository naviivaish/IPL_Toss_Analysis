import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

def load_data():
    df = pd.read_csv("matches.csv")

    df = df[['team1', 'team2', 'toss_winner', 'toss_decision', 'match_winner', 'venue']]

    df = df.dropna(subset=['match_winner', 'toss_winner'])

    for col in ['team1', 'team2', 'toss_winner', 'match_winner', 'toss_decision']:
        df[col] = df[col].astype(str).str.strip()

    # normalize toss decision
    df['toss_decision'] = df['toss_decision'].str.lower().str.strip()
    df['toss_decision'] = df['toss_decision'].replace({
        'batting': 'bat',
        'fielding': 'field',
        'bowl': 'field',
        'bowling': 'field'
    })

    return df


def prepare_model(df):
    data = df.copy()

    le_team = LabelEncoder()
    le_decision = LabelEncoder()
    le_winner = LabelEncoder()

    all_teams = pd.concat([
        data['team1'],
        data['team2'],
        data['toss_winner']
    ]).unique()

    le_team.fit(all_teams)

    data['team1'] = le_team.transform(data['team1'])
    data['team2'] = le_team.transform(data['team2'])
    data['toss_winner'] = le_team.transform(data['toss_winner'])

    le_decision.fit(['bat', 'field'])
    data['toss_decision'] = le_decision.transform(data['toss_decision'])

    le_winner.fit(data['match_winner'])
    data['match_winner'] = le_winner.transform(data['match_winner'])

    X = data[['team1', 'team2', 'toss_winner', 'toss_decision']]
    y = data['match_winner']

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    return model, le_team, le_decision, le_winner


def toss_stats(df):
    toss_win = (df['toss_winner'] == df['match_winner']).mean() * 100

    bat = df[df['toss_decision'] == 'bat']
    field = df[df['toss_decision'] == 'field']

    bat_win = (bat['toss_winner'] == bat['match_winner']).mean() * 100 if len(bat) > 0 else 0
    field_win = (field['toss_winner'] == field['match_winner']).mean() * 100 if len(field) > 0 else 0

    return round(toss_win, 2), round(bat_win, 2), round(field_win, 2)


def team_impact(df):
    result = {}

    for team in df['toss_winner'].unique():
        temp = df[df['toss_winner'] == team]
        win_rate = (temp['toss_winner'] == temp['match_winner']).mean() * 100
        result[team] = round(win_rate, 2)

    return pd.Series(result).sort_values(ascending=False)