import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from analysis import *

st.set_page_config(page_title="IPL Toss Analysis", layout="wide")
sns.set_style("whitegrid")

df = load_data()
model, le_team, le_decision, le_winner = prepare_model(df)

st.title("IPL Toss Impact & Match Prediction")

st.markdown("---")

# 🎯 TEAM + TOSS INPUT FIRST
teams = sorted(df['team1'].unique())

col1, col2 = st.columns(2)

with col1:
    team1 = st.selectbox("Team 1", teams)

with col2:
    team2 = st.selectbox("Team 2", teams)

col3, col4 = st.columns(2)

with col3:
    toss_winner = st.selectbox("Toss Winner", [team1, team2])

with col4:
    toss_decision = st.selectbox("Toss Decision", ["bat", "field"])

st.markdown("---")

# 🤖 🔥 PREDICTION MOVED TO TOP
st.subheader("Predict Match Winner")

if team1 == team2:
    st.warning("Please select two different teams")

else:
    if st.button("Predict"):

        input_data = [
            le_team.transform([team1])[0],
            le_team.transform([team2])[0],
            le_team.transform([toss_winner])[0],
            le_decision.transform([toss_decision])[0]
        ]

        probs = model.predict_proba([input_data])[0]
        classes = le_winner.inverse_transform(range(len(probs)))

        prob_dict = dict(zip(classes, probs))

        team_probs = {
            team1: prob_dict.get(team1, 0),
            team2: prob_dict.get(team2, 0)
        }

        winner = max(team_probs, key=team_probs.get)

        st.markdown(f"### Predicted Winner: {winner}")
        st.write(f"{team1}: {team_probs[team1]*100:.2f}%")
        st.write(f"{team2}: {team_probs[team2]*100:.2f}%")

st.markdown("---")

# 🔥 FILTER DATA FOR STATS
filtered_df = df[
    ((df['team1'] == team1) & (df['team2'] == team2)) |
    ((df['team1'] == team2) & (df['team2'] == team1))
]

if len(filtered_df) == 0:
    filtered_df = df

# 📊 KPIs
toss_win, bat_win, field_win = toss_stats(filtered_df)

c1, c2, c3 = st.columns(3)
c1.metric("Toss Advantage", f"{toss_win}%")
c2.metric("Bat First Win %", f"{bat_win}%")
c3.metric("Field First Win %", f"{field_win}%")

st.markdown("---")

# 📊 GRAPHS
col1, col2 = st.columns(2)

with col1:
    st.subheader("Toss Impact")
    plt.figure()
    sns.barplot(x=["Lost Toss", "Won Toss"], y=[100 - toss_win, toss_win])
    plt.ylabel("Win %")
    st.pyplot(plt)

with col2:
    st.subheader("Decision Impact")
    plt.figure()
    sns.barplot(x=["Bat", "Field"], y=[bat_win, field_win])
    plt.ylabel("Win %")
    st.pyplot(plt)

st.markdown("---")

# TEAM IMPACT
st.subheader("Team-wise Toss Impact")

team_data = team_impact(df)

plt.figure(figsize=(10, 4))
sns.barplot(x=team_data.index, y=team_data.values)
plt.xticks(rotation=45)
plt.ylabel("Win %")
st.pyplot(plt)

st.markdown("---")

st.caption("Model trained on historical IPL data. Predictions are approximate.")