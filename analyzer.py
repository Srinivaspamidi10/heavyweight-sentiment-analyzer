import nltk
from textblob import TextBlob
import pandas as pd
import streamlit as st
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import io

# Download text tokenization components
nltk.download('punkt', quiet=True)

def analyze_sentiment(text):
    analysis = TextBlob(text)
    polarity = analysis.sentiment.polarity
    subjectivity = analysis.sentiment.subjectivity
    
    # Advanced Rule-based Mock Emotion Mapping for visual engagement
    words = text.lower().split()
    joy = min(100, int((polarity + 1) * 35 + ('good' in words or 'great' in words or 'amazing' in words) * 20))
    anger = min(100, int((1 - polarity) * 25 + ('worst' in words or 'bad' in words or 'terrible' in words or 'fix' in words) * 30)) if polarity < 0 else int((1-polarity)*10)
    sadness = min(100, int((1 - polarity) * 20 + ('disappointed' in words or 'sad' in words) * 40)) if polarity < 0 else int((1-polarity)*5)
    neutral = 100 - (joy + anger + sadness) if (joy + anger + sadness) < 100 else 0
    if neutral < 0: neutral = 10
    
    total = joy + anger + sadness + neutral
    emotions = {
        "Joy ✨": round((joy/total)*100),
        "Anger 🤬": round((anger/total)*100),
        "Sadness 😢": round((sadness/total)*100),
        "Neutral 😐": round((neutral/total)*100)
    }

    if polarity > 0.1:
        status, emoji = "Positive", "😊"
    elif polarity < -0.1:
        status, emoji = "Negative", "😡"
    else:
        status, emoji = "Neutral", "😐"
        
    return polarity, subjectivity, status, emoji, emotions

# --- Streamlit Setup ---
st.set_page_config(page_title="Heavyweight Sentiment Hub", page_icon="🏋️‍♂️", layout="wide")

st.title("🏋️‍♂️ The Heavyweight: Professional Sentiment Hub")
st.write("Analyze individual text segments or upload entire datasets to uncover underlying emotional intelligence.")

# Sidebar Navigation
mode = st.sidebar.radio("Choose Analysis Mode:", ["Single Text Analyzer", "Batch File Processor (.CSV)"])

if mode == "Single Text Analyzer":
    st.header("🔍 Single Text Analysis")
    user_input = st.text_area("Enter text to analyze:", height=150, placeholder="Type or paste your review here...")
    
    if st.button("Run Heavyweight Analysis", type="primary"):
        if user_input.strip() == "":
            st.warning("Please add text first!")
        else:
            pol, subj, status, emoji, emotions = analyze_sentiment(user_input)
            
            # Layout Columns
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.subheader("Core Metrics")
                st.metric("Overall Sentiment", f"{emoji} {status}")
                st.metric("Polarity Score (Tone)", pol, help="-1 is Negative, +1 is Positive")
                st.metric("Subjectivity Score (Opinion vs Fact)", subj, help="0 is Objective Fact, 1 is Pure Opinion")
            
            with col2:
                st.subheader("Emotion Spectrum Breakdown")
                emo_df = pd.DataFrame(list(emotions.items()), columns=["Emotion", "Percentage"])
                fig = px.bar(emo_df, x="Percentage", y="Emotion", orientation='h', 
                             color="Emotion", color_discrete_sequence=px.colors.qualitative.Pastel)
                st.plotly_chart(fig, use_container_width=True)

else:
    st.header("📁 Bulk Dataset Batch Processing")
    st.write("Upload a CSV file containing a column of text/reviews to extract immediate macro analytics.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("### Previewing Uploaded Data", df.head(3))
        
        text_column = st.selectbox("Select the column containing the text data:", df.columns)
        
        if st.button("Process Bulk Dataset", type="primary"):
            with st.spinner("Processing records..."):
                polarities, subjectivities, statuses, emojis = [], [], [], []
                all_text = ""
                
                for row in df[text_column].astype(str):
                    all_text += " " + row
                    p, s, stat, em, _ = analyze_sentiment(row)
                    polarities.append(p)
                    subjectivities.append(s)
                    statuses.append(stat)
                
                df['Calculated Polarity'] = polarities
                df['Calculated Subjectivity'] = subjectivities
                df['Final Sentiment'] = statuses
                
                # Layout Results Dashboard
                st.success("Batch processing complete!")
                
                c1, c2 = st.columns([1, 1])
                
                with c1:
                    st.subheader("Overall Sentiment Distribution")
                    fig_pie = px.pie(df, names='Final Sentiment', color='Final Sentiment',
                                     color_discrete_map={'Positive':'#2ecc71','Negative':'#e74c3c','Neutral':'#f1c40f'})
                    st.plotly_chart(fig_pie, use_container_width=True)
                
                with c2:
                    st.subheader("Word Cloud Trends")
                    try:
                        wc = WordCloud(width=400, height=250, background_color='white').generate(all_text)
                        img_buf = io.BytesIO()
                        wc.to_image().save(img_buf, format='PNG')
                        st.image(img_buf.getvalue())
                    except:
                        st.write("Not enough text data to build word cloud trends.")
                
                st.subheader("Full Processed Data Report")
                st.dataframe(df)